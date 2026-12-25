# PR spec: Volvo V40 (C1) openpilot longitudinal + stop-and-go (`c1v40noaeb`)

Branch `mkd808/openpilot:c1v40noaeb`. Cleanup commits: `6cecc6f282` (byte-5 pre-fill removed), `1da84b82cb` (flags folded into
Alpha Longitudinal), `cdde4902aa` (firmware objects `DEV-1da84b82-Pf38f504f-DEBUG`, panda signature `082185c96abe5cc7`),
`d58f5f0cd0` + `5484c394a4` (Resume Assist with the E4 stop-and-go gates, Python only), `884a3da320` (C1 lateral kept legal for
`volvo_c1.h` on fast hand unwinds, the PSCM rack-refusal fault, the deepen 50 Hz bridge; Python only, §0.65), and §0.67:
`d3a9d86030` (V60/EUCD files and the Volvo FW query back to upstream 7.1.4), `ee67e5418e` (C1 200 s hold-cap tests, the
unused WIP DBC removed), `47df7e3810` (the device-local NVMe workaround removed), `540afaf4cc` (the ECM drop in OP's takeover
hold reads ACC off at once) and `45732dfa5f` (firmware objects **`DEV-540afaf4-Pf38f504f-DEBUG`, panda signature
`16da275f0fd53d18`**, built on the device), and §0.70: `49eeaf4269` (route a4 polish, Python only: a clean disengage out of the
stock hold on a shift out of D, the 200 s hold-timeout alert, the C1 engagement blend and Fix C; §2.5).
**Base: StarPilot `stable` 7.1.4 (`b30674c9d9`)**, merged as `7487342ab1` (from 7.1.2 `38d83cf8bb`). Rebuilt on the device: firmware
`14ac29f66c` (`DEV-7487342a-Pf38f504f-DEBUG`, signature `5e632bd2246765f3`; superseded by `45732dfa5f` above, the comma three
flashes `panda.bin.signed`) and pandad +
`libpanda`/`libcereal`/`libcommon` `3768333f5e` (pandad sha256 `b7052a89…`).
Running on the development car (2017 Volvo V40, C1 platform) since 2026-12-21. The engineering log is
`v40_c1v40_handoff.md` (§ numbers below refer to it).

**This is a community port. It is not certified to any standard.** The "alignment" section maps the design to the standards a
reviewer will ask about. It shows where the design follows them and where it does not.

---

## 1. What the user gets

| Setting | Default | What it does |
|---|---|---|
| **Alpha Longitudinal** (developer panel / vehicle page) | Off | On the V40, this one switch turns on the whole validated longitudinal set (§3). It also selects panda safety param **114** at car start. Its description and confirmation dialog spell out the AEB scope (`vehicle_settings.ALPHA_LONG_WARNING`). |
| **Auto Brake Hold (alpha)** (vehicle page, parked only) | Off | Standalone. In D, with ACC in standby and the foot on the brake for 0.4 s, OP presses Set once per stop so the car's own brake hold latches. The gas ends it (OP's own Cancel follows within 0.2 s), and so does a brake tap. It re-arms only above 1.5 km/h. The car's own hold limit (~4 min, 240–250 s) and the 200 s warning are in its description and confirmation (§2.5). The car declines some presses (route a4: 9 of 34 latched; also 3 of 6 of the driver's own standstill Sets). |
| Always On Lateral | (StarPilot) | AOL keeps working at params 18/50/114/178 (`aol_policy.h`, `test_aol.py`). The C1 steering underneath it is fixed in this PR (§2.4). |

Removed from the UI in this PR: 9 per-feature V40 rows (OP Braking, OP Braking for stops, OP stops and holds, Hands-off stop and
go, Green-light Resume, Pull-away, Stop-sign 2 s shadow, Commanded stop, Resume Assist) and the Byte-5 Pre-Fill test row.

## 2. Architecture

### 2.1 Buses and nodes
- **Bus 0 (powertrain):** ECM (0x145 ACC state: `a1` engaged, `b9` standstill hold, `fe` standby, `f9` lockout; 0x2C5),
  BCM/brake module (0x1B0 BrakeMessages: BrakeStatus, hold flag, BrakePress0), wheel speeds + brake light (0x0F5), pedals (0x55),
  speed (0x150), steering-wheel buttons (0x10). **CVM / City Safety (0x260) is a separate module on bus 0. Nothing here touches it.**
- **Bus 2 (forward camera, "FSM"):** ACC status 0x30, accel request + hydraulic brake flags A/B + stopping bit 0x160, ACC mode /
  traction / SpeedTarget 0x280, lead 0x270, 0x355.
- **Bus 1 (ESR radar, NOT on the comma harness):** the Delphi ESR tracks (0x500–0x535) run on a bus the panda neither reads nor
  forwards (`volvo_c1.h` touches only bus 0 + bus 2). The ECM/camera read lead range off it directly — OP cannot see or spoof it
  from a single panda (see §6).
- **Panda (harness relay, `opendbc/safety/modes/volvo_c1.h`):** forwards both ways. It replaces the camera's 0x160/0x280 with
  OP's only inside the numeric envelopes in §4, keeps the camera's masked copies, and relays 0x1B0 / buttons inside short windows.

### 2.2 Control layers (car side, `opendbc/car/volvo/carcontroller.py`)
1. **Drive/coast:** OP's 0x160 request on the camera's live frame (−0.56 … +2.0 m/s²).
2. **OP braking (brake-test permission):** brake mode + hydraulic flags, behind a lead and for stop signs / red lights (the
   planner's `stopBraking`/`stopDecel`). It can deepen the camera's own braking but never lessen it.
3. **Full stop + hold:** OP's stop-at-line sequence (stages 0–5) with the camera active on the approach (its AEB on), the early
   ECM Cancel after the hold latches, and a hold request of −1/−2 counts (the stock camera's shape, §0.31).
4. **Scoped takeover (param 114):** from OP's own solo stop below **25 km/h**, OP sends a camera-only Cancel. The camera goes to
   standby (**its AEB off**) and OP owns ACC through the stop, hold and launch, using the camera's captured clean active frames as
   templates. It ends with the camera's resync (Set) at **33.0 km/h**, or at the pedals, a camera alert, the ECM dropping ACC, or
   190 s.
   - F2 (§0.55): a solo stop needs no visible lead for 0.5 s, and the takeover waits while the camera tracks a target (0x30 `8f`).
   - Launch: 0x280 DRIVE + traction, the 0.3 s Resume marker, the ECM-`b9` ≥ 1 s gate (§0.46).
   - F3 (§0.55): the launch suppresses the stop-handoff "BRAKE!" stall alert (`/dev/shm/volvo_c1_launch`).
5. **Green-light Resume:** controlsd's green-light request becomes the takeover hold's 30-frame Resume burst. It is never used near
   a stop sign (`StopSignGuard`) or with a lead.
6. **Resume Assist (E4, traffic stop-and-go):** in a stock ACC hold behind a car, one 30-frame Resume burst when **that same car**
   pulls away. Every gate below must hold:

   | Gate | Rule |
   |---|---|
   | Baseline | the radar track that was the lead when the hold began, < 15 m, \|yRel\| < 1.0 m |
   | Departure | the same track still in view and leaving: gap +0.4 m, vLead > 1.0 m/s, for 0.2 s + 0.4 s grace |
   | Driver | face seen and not distracted |
   | Path | no planner stop, no model stop, no stop sign. Fail-closed: with no valid stop-sign vision in the last 2 s, it never fires. |
   | Camera (car side) | locked on a target (0x30 `8f` AND a 0x270 lead) on every frame of the hold. A dropout ends it for that hold, and a running burst stops the moment the lock goes. |
   | Takeover holds | never (its standby camera has no lock) |
   | Panda | its own Resume budget (0.4 s) |

### 2.3 Feature switches (this PR)
- `CarControllerParams.C1_ALPHA_LONG_CORE` holds the files of layers 2–5: `op_braking`, `op_stop_braking`, `op_deepen`,
  `op_fullstop`, `fullstop_hold`, `early_cancel`, `takeover`, `green_resume`. These features are **on whenever Alpha Longitudinal
  is on**. They are read through `volvo_c1_feature_on()` (values.py), `CarController._c1_on`, and `ResumeAssistFlag(alpha_long=…)`
  in selfdrived/controlsd.
- `interface.py` therefore always selects 114 = C1 (2) | LONG (16) | BRAKE_TEST (32) | TAKEOVER (64) with Alpha Longitudinal, and
  2 without it.
- **Resume Assist:** in the core (`C1_RESUME_ASSIST_FLAG`) with the E4 gates of §2.2 item 6. `RESUME_ASSIST_ENABLED` is its
  master switch. Before E4 it fired on cross traffic at red lights (9a/9b/9d; at 9d 244.64 the ECM accepted it).
- **Dormant dev hooks (code kept, no UI):** the 178 pull-away + its override spoof, the stop-sign 2 s shadow, the LKA double-tap
  commanded stop, C3, `no_clamp`, and the button brake test. Their flag files are inert unless created
  by hand. The pull-away can never be selected together with the core's takeover.
- Logging kept: `volvo_c1_flag_lag: flag at X km/h, BrakePress0 P after L s` on every OP stop (§6).

### 2.4 C1 lateral against the panda (§0.64/§0.65, `884a3da320`)
- **The bug (since the port, every C1 branch):** `volvo_c1_angle_cmd_checks` lets a command sit at most 455 counts (20°) from the
  measured angle; outside that it must step back toward the wheel by at least its *relaxed* rate (its table at speed + 1 m/s, minus
  a count: 1.93°/frame below 7 m/s). When the driver unwinds a turn faster than OP's own rate limit, OP's command falls outside
  the window and stepped back at OP's rate (1.55°/frame at 17 km/h), so **the panda blocked every FSM1 frame**. After 0.9–1.6 s
  without frames the PSCM dropped LKA and refused it for ~5 s, while OP still reported lateral active and showed no alert.
  This happened on 14 of 58 replayed routes (21 episodes, 1531 blocked frames). On route a3 it looked like "AOL pauses after the
  brake until I cycle the LKA switch". The brake only made AOL re-arm mid-turn, and the switch was a coincidence.
- **Fix A (`CarController._c1_converge`):** outside the window OP steps toward the wheel by the middle of the panda's
  [relaxed, normal] band, in CAN counts from its last command, with the panda's own table (`C1_PANDA_ANGLE_RATE_*`, checked
  against `volvo_c1.h` by `test_c1_steer.py`). Inside the window nothing changes. OP's `C1_ANGLE_DELTA_*` are kept: they are at
  or under the panda's rate at every speed (tested), and raising them to the panda's table would make normal steering
  1.5–4× faster between 25 and 60 km/h. That is a behaviour change this fix doesn't need.
- **Fix B (`helpers.C1RackMonitor` → `CarState.steerFaultTemporary`):** PSCM1 `LKAActive` bit 1 clear for more than 0.3 s of
  OP's steering frames counts as a refusal. OP's own zero-torque recovery frames (direction 0) neither count nor reset the timer.
  The fault is held 5.2 s (the PSCM's lockout is 4.9–5.4 s), then OP tries again. Under AOL this shows "Steering Assist
  Temporarily Unavailable" and keeps the latch (`volvo/aol.py temporary_restriction`). With openpilot engaged it is the stock
  `steerTempUnavailable` soft disable.

### 2.5 Route a4 polish (§0.69/§0.70, `49eeaf4269`, Python only)
- **Out of D with the stock standstill hold latched** (Auto Brake Hold or the driver's own Set at 0). The car drops ACC
  itself 0.08–0.48 s after D, but on route a4 the gear reached R first in 5 of 6 shifts (D–N–R takes 32–521 ms). openpilot, still
  engaged through pcmCruise, showed TAKE CONTROL IMMEDIATELY / Reverse Gear.
  - **G1, CarState:** `cruiseState.enabled` reads off from the first non-D TCM0 frame (only with the camera's ACC active, the
    brake module's hold, 0 km/h, TCM0 seen, never OP's takeover/C2 hold) until the camera drops ACC. The N frame is a plain
    `pcmDisable` (USER_DISABLE beats wrongGear's soft disable), and R finds openpilot off.
  - **G2, CarController `_c1_gear_exit`:** a stock Cancel at most 0.2 s, until the camera drops ACC, so the car lets go at once.
  - Reading ACC off while the ECM is still engaged is the safe direction: controlsMismatch is the opposite one.
- **Hold timeout (selfdrived, `volvo_brake_gap.HoldTimeoutAlert`):** "Brake Hold Ending Soon" from 200 s into any V40 standstill
  hold (`brakeHoldActive`), and "HOLD THE BRAKE NOW" (critical) from 235 s. On route a4 a hold let go by itself at 251.4 s with
  nobody on the pedal, and the car crept 0.13 m in D.
- **L1, engagement blend (`_c1_engage_blend`):** for 0.8 s after OP starts steering, the command goes in a straight line from
  the measured angle to the controller's. On route a4 at 1016.0 s the model's whole step went out at once; the PSCM's own torque
  ramp moved the wheel 0.28 s later (steady rack lag 250–300 ms), and the car swung 0.25 m past the lane centre. The blend
  only moves the command toward the measured angle, and the rate limit and Fix A apply after it.
- **L2, Fix C (`_c1_center_gate`):** after lateral drops with the brake pressed (AOL's brake pause, OP's brake disengage), it
  comes back only once the wheel is within 35°. On a4 the pauses began near straight and AOL re-engaged mid-turn at −134/−190/
  −308°. Until then OP sends direction 0, which Fix B doesn't count.

## 3. What is validated on the car

| Behaviour | Evidence |
|---|---|
| Takeover stop → hold → launch → resync at 33.0 km/h | routes 95/96/99/9f (F1–F5 PASS; launches 3/3 on 9f) |
| F3 launch alert suppression | 9f: 3/3 stop-sign launches, 0 false "BRAKE!" |
| OP braking + full stop + hold | routes 83–9f |
| 0 `f9` lockouts | every route since §0.40 |
| **F2 lead debounce in traffic** | **NOT YET exercised** (9f had no lead while engaged) |
| Resume Assist false fires, before E4 | 9a/9b (different track), 9d (same crossing car); fixed by E4 in replay |
| **Green-light Resume, 3 clean reds** | **0/3 on the car.** The 30-frame burst is unit-tested only (§0.52 C). It was already on the device before this PR. |
| **Auto Brake Hold** | **Not yet driven** (§0.48 F step 1). Off by default. |
| **Resume Assist (E4)** | **Replay only, not yet driven with E4** (see the summary below). |
| **C1 lateral never blocked by the panda (Fix A)** | **Replay only.** The logged drives open loop through the real `volvo_c1.h` (libsafety), 58 routes 5d–a3: the old controller reproduces the logged blocks exactly (a3: 80 + 77 at 372.15–373.73 / 430.81–432.33 s), 1531 in all; the new one blocks **0** (0 steering frames also with the panda seeing the wheel 25 ms ahead of OP). **Not yet driven:** a closed-loop hand unwind can still upset the PSCM some other way (driver torque against the command), which needs a lot test. |
| **Rack-refusal fault (Fix B)** | **Replay only.** One fault per real PSCM lockout (17 in the fleet), none anywhere else (a3 311.6 s: OP's own recovery with the rack fine, no fault). |
| **23-route health sweep, 8d–a3 (140 min, §0.66)** | 0 control-process tracebacks, 0 panda faults / heartbeat losses / rx-check failures, `aolSafetyWire` 10.0 Hz on every route (0 windows < 9.5 Hz), 0 ECM `f9` lockouts, 0 `canError`/`relayMalfunction`/`steerUnavailable`/`accFaulted`. Every mid-drive alert and every refused frame is classified in §0.66. The open V40 hold-end mismatch is fixed in §0.67 (next row); the upstream AOL timing item stays (§6). |
| **ECM drop in OP's takeover hold → plain pcmDisable (§0.67, `540afaf4cc`)** | **Replay only.** The real CarState on the logged CAN of all 7 such drops in 8d–a3 (8f, 92, 93, 94, 99, 9d, 9e): ACC reads off in the drop's own CAN batch (+0 ms), 39–91 ms before the first native refusal reaches selfdrived. The 4 that showed TAKE CONTROL / Controls Mismatch (8f, 92, 94, 9d) had ACC reading on for ~1.04–1.10 s; the 3 clean ones already read off before the refusal. In the other 27 takeover windows the ECM never read not-engaged. selfdrived itself is not replayed (it can't import on the Mac), so this is a timing argument; it needs one OP stop ended by the brake on the car. |
| **Route a4 polish (§0.70, `49eeaf4269`)** | **Replay only.** Route a4 through the real CarState/CarController/`volvo_c1.h` (`r70/rp70.py`): all 6 latched D→R shifts read ACC off on the first N frame and at every R frame, the route is otherwise unchanged (R shifts in standby, hold exits in D, the 251 s timeout); the timeout alert at +200/+235 s; 11 596 steering frames, 0 blocked; Fix C holds the 3 mid-turn resumes 5.1–6.4 s and lets the straight ones through. The blend is open loop (the car's response needs a drive). `test_c1_r70.py` 22 tests, each fix with a test that fails without it. |
| **Upstream V60 / SPA ports intact (§0.67)** | The V60/EUCD files are byte-identical to `b30674c9d9`, and `brand_query_only` and upstream's guard test are back. Volvo opendbc suites: 51 failures/errors → **2** (`test_tx_hook_on_wrong_safety_mode` ×2, which also fail on pure 7.1.4). |

## 4. Safety invariants enforced by the panda (`volvo_c1.h`, unchanged from `d07c581bf7`)

Every OP frame is checked in the firmware, whatever the Python side does.

**Paired safety (StarPilot 7.1.4).** Upstream now builds every H7 image (and an opt-in `panda_paired*` F4 image, used on a comma
three only with `/data/starpilot-c3-paired`) with two copies of the safety engine. Every rx/tx/forward/tick is run on both and
compared, and any mismatch latches `redundancy_fault` (controls off until power cycle). The development car (comma three, internal
`dos` F4) runs the classic single engine. `volvo_c1.h` is compatible with the paired build: it never calls `can_send` and reads
time only through `microsecond_timer_get()` (sampled once per event for both copies). A replay of logged V40 CAN (routes 97–9f:
~17.7 M rx, ~600 k OP tx, VOLVO/114 as logged) through the paired H7 engine gave 0 mismatches.

**Dual-bus rule.** OP may replace only the request / flags / stopping bit (0x160) and the mode / traction (0x280). The masked
copies and hydraulic flags otherwise come from the camera. **While the camera itself brakes (0x160 flags, 0x280 brake mode), only
its own frame goes out, unchanged.** The camera's frames are held back only while OP may send its own (OP frame gap ≤ 50 ms, camera
frames ≤ 100 ms old).

**Envelopes:**

| Limit | Value |
|---|---|
| Request (C1_LONG) | −7 … +25 counts (−0.56 … +2.0 m/s²) |
| Drive traction | ≤ 186 |
| Brake permission | brake mode + both flags only with request ≤ 0, down to −28 counts; never while the camera brakes |
| Hold request | −2 … 0 counts, flag B only |
| 0x280 SpeedTarget (byte 5) | never under the current speed − 17 km/h (the pre-fill exception is removed) |

**Controls:**
- Controls drop on the gas, the brake, the brake light (500 ms hold, ≤ 100 ms stale), a camera collision alert (3 s), the ECM-led
  exit, or OP's frames stopping.
- Resume: at most 0.4 s per allowance (Resume budget).
- Auto Set: at most 0.3 s, re-armed above 1.5 km/h.

**Takeover (param 64 bit):**
- Arms only below 27 km/h and within 1.5 s of OP's camera-only Cancel.
- Uses the captured active templates only, refused 200 s after the camera's last clean active frame.
- Ends by 190 s or 45 km/h without a resync. A resync is accepted only above 29 km/h.
- The ECM-led exit is open up to 15 km/h.

**Relays:** 0x1B0 within 300 ms of OP's last braking 0x160 (25 ms pause per frame); buttons within 50 ms.

**Tests:**
- `opendbc/safety/tests/test_volvo_c1*.py` plus closed-loop car tests that run every frame through libsafety.
- 1432 passed. 44 failures + 7 errors are pre-existing (EUCD/V60/CMA/discovery) and identical before and after this PR.
- `test_c1_core.py` pins production: no flag files → exactly the core armed, param 114, and a solo stop takes over.

## 5. Standards alignment (not certification)

| Standard | Where the design aligns | Gaps a reviewer should know |
|---|---|---|
| **ISO 26262** (functional safety) | Safety mechanism split as in openpilot: the panda (C, deterministic, own limits) independently bounds every actuator frame; driver override on gas/brake; fail-silent on stale frames; hazards tracked per route in the handoff. | No item definition, HARA, ASIL assignment, safety case or tool qualification. AEB is deliberately off in the takeover scope (§5.1). |
| **MISRA C:2012** | `volvo_c1.h` follows opendbc's conventions (fixed-width types, no dynamic memory, static state). | **opendbc's `tests/misra/test_misra.sh` (cppcheck + misra addon) was NOT run for this PR** (cppcheck unavailable on the build machine). It must pass before any upstream submission. |
| **ISO 15622** (ACC) / **ISO 22179** (full-speed-range ACC) | Driver override by brake/gas; set speed owned by the car's ACC (pcmCruise); observed OP decel peaks −2.05 … −2.69 m/s² (9f); hold relies on the car's own brake hold (240 s factory limit); resync hands ACC back to the camera. | Stopping for stop signs / red lights is outside both standards (vision-only, no infrastructure). Below 25 km/h in OP's own solo stop the camera's AEB is off. The brake module's onset lag (§6) means OP cannot place the stop point precisely. |
| **ISO 11270** (LKA) | The panda's angle limits and relay tolerance (`volvo_c1.h`) are unchanged; OP's commands now stay inside them on fast hand unwinds (§2.4), and a PSCM refusal is shown to the driver instead of a silent drift. | Lateral performance is not re-validated on the car; the fix is replay-verified only. |
| **NHTSA / SAE J3016 Level 2** | Driver monitoring stays active; every feature is supervised, with visible alerts ("Hold the Brake", "TAKE CONTROL / ACC cancelled by the camera", "Press Gas"); the driver can override at all times. | The seatbelt is handled by the car (the ECM ends ACC on unbuckle, route 99). openpilot does not read the V40 seatbelt; this is pre-existing and intentionally untouched. |

**Resume Assist E4 replay summary** (`rp_e4.py`: the real shadow + the camera lock from logged bus-2 CAN, 61 routes 5d–9f):

| Case | Result |
|---|---|
| 9a / 9b / 9d | **0 Resumes** |
| Real queue departures, 70 592.09 / 71 770.12 | **sent** 0.41 / 0.40 s after the lead moved (the driver pressed at 1.12 / 0.70 s) |
| 83 / 8e | the BCM hold was already off, so nothing to press |

### 5.1 The AEB scope, stated plainly
With Alpha Longitudinal on, in **openpilot's own stop with no car ahead below 25 km/h**, the forward camera (which hosts the stock
ACC collision warning and AEB) is put in standby until ACC re-engages above ~33 km/h. City Safety (CVM) stays on. The radar does
not see crossing traffic. The driver is told this in the Alpha Longitudinal description and confirmation. The firmware bounds
when this can happen (§4).

## 6. Inherited C1 hardware limitations (not fixable in software, as far as tested)

- **Brake-module bite lag.** After OP's hydraulic flag, the brake module accepts the request at once (BrakeStatus 5 in
  0.01–0.03 s), then waits for pressure:
  - OP: **0.97–3.77 s** over 19 OP-alone onsets (§0.59); **0.97–3.67 s** over the 9 stops used in §0.58's simulation.
  - Stock camera: **0.31–0.50 s**.
- **Levers already tested without effect on the lag:**

  | Lever | Section | Result |
  |---|---|---|
  | Raising 0x280 byte 5 | §0.54 | no change |
  | Counting byte 5 down like the camera | §0.60, route 9f | ON 2.14 / 0.97 s vs OFF 1.82 s; one ON stop had byte 5 at 2 km/h for 1.8 s and still the longest lag |
  | Request size / ramp, 0x280 mode, flag B order, the FSM3 target, 0x30 tracking | §0.59 | no change |
  | Moving the onset closer to the line | §0.56 | don't ship: 8/9 replayed stops end past the line |
  | Two-stage engine-brake hold → late clamp | §0.58 | don't build: still a 12.4 m spread |
  | StarPilot's Stop Distance Adjustment | §0.57 | no-op on C1 |

- **Consequence for stop position.** Once pressure starts, the module ramps on its own: onset → standstill was nearly constant at
  **23.5–27.7 m** on all four measured stops. So stop error ≈ flag position + lag × speed, and ±1 s at 9 m/s is ±9 m.
- **Measured stop positions** (route 9f, calibration-free odometry, anchored on the stop the driver rated "perfect", §0.60 C2):

  | Stop | Short of the "perfect" position |
  |---|---|
  | S1 | 0 |
  | S2 | ~7.5 m |
  | S3 | ~8.7 m |
  | 9e at the same sign as S2 | ~10 m |

  The driver's wide-camera estimates (S2 ~3 m, S3 ≥ 4 m) rank them the same, at about half the size.
- **Other C1 behaviour OP has to live with:**
  - The camera ignores OP's Cancel while moving at speed. The takeover arms only in the low-speed scope.
  - The ECM drops ACC if OP takes over while the camera tracks a target (route 7c/9d/9e family). F2 gates this.
  - **The ECM reads lead presence directly off the ESR radar (bus 1), which the comma harness does not reach (§2.1).** So a
    **solo no-lead takeover** (camera standby, `0x30 = 8a`, no target) cannot be kept alive from bus 0/2: the ECM drops ACC
    cleanly at **~16–20 km/h** (route a5 441.30 / 499.10: `0x145` byte 7 `ff → fe`), which B2 turns into a plain `pcmDisable`
    (0 Controls Mismatch), and OP hands back to the driver. A **lead-following stop** (a real car ahead, any approach speed) is
    held by the ECM/camera off its own radar all the way to **0.0 km/h** (route a5 red light: `b7 = ff` through 16 → 0, 43.8 s
    hold). The only software lever would be injecting a fake ESR track on bus 1 — a second-panda bus-1 spoof, out of scope for
    this PR (§0.72; refuted that a bus-0 `0x270` spoof could substitute — the ECM held to 0 with idle `0x270`).
  - The camera stock-cancels its own no-target holds (§0.43 B). The camera-cancel alert covers it.
  - Engine-only decel tops out at −0.35 … −0.57 m/s².
  - Rare single-frame `commIssue` blips after ~27 ms carState gaps (9a, 9f). They never disengaged OP while engaged.
  - **The PSCM's LKA lockout.** After it drops LKA (no FSM1 frames for ~1 s, §0.64) it refuses every new request for
    4.9–5.4 s. Cycling the dash LKA switch does not clear it (a3: refused 70 ms after switch-on). OP can only wait it out
    (Fix B). Fix A removes the cause seen on 14 routes.
  - **StarPilot AOL source freshness.** A selfdrived-only publish more than 30 ms late is a critical `controlsMismatch` (a3
    388.62 s, 9c 305.5 s); steering is back within ~26 ms. This is upstream AOL timing, not V40 code (§0.64 §2).

## 7. Before upstream submission

1. Run `opendbc/safety/tests/misra/test_misra.sh` and fix any findings in `volvo_c1.h`.
1a. Ignition-on check on the 7.1.4 base (volvo/114, controlsd/selfdrived/card/aolSafetyWire running, 0 CAN gaps > 25 ms):
    PASS on route a3 (§0.64).
1b. Lot test of §2.4: AOL on, 90°+ hand turns unwound fast at 15–25 km/h ×3. Expect 0 FSM1 `safetyTxBlocked` increments, no
    PSCM drop, and the temporary-unavailable alert if one happens anyway.
2. Validate on the car: F2 behind a turning lead in traffic, green-light Resume ×3, Resume Assist (E4) in queues (and 0 fires
   at red lights with crossing traffic), and Auto Brake Hold on a closed lot.
3. Decide whether the dormant dev hooks (§2.3) are deleted or kept behind a developer-only build flag.
4. Split the PR: panda safety mode, car port, then UI. Keep `PR_SPEC.md` out of the upstream diff.
5. **Found by the §0.66 sweep: done in §0.67.** V60/EUCD files and `brand_query_only` restored to upstream (`d3a9d86030`;
   firmware rebuilt, `45732dfa5f`). The 2 C1 hold-cap tests are at 200 s and the unused `WIPvolvo_v40_2017.dbc` is gone
   (`ee67e5418e`). The NVMe workaround is out of the branch (`47df7e3810`; `process.py` = upstream, no vehicle-page row). The
   ECM drop in OP's takeover hold reads ACC off at once (`540afaf4cc`, replay above). **Still to do on the car:** one OP stop
   ended by the brake (expect a plain disengage, no TAKE CONTROL / Controls Mismatch).
