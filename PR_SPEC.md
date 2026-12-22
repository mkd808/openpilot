# PR spec: Volvo V40 (C1) openpilot longitudinal + stop-and-go (`c1v40noaeb`)

Branch `mkd808/openpilot:c1v40noaeb`. Cleanup commits: `6cecc6f282` (byte-5 pre-fill removed), `1da84b82cb` (flags folded into
Alpha Longitudinal), `cdde4902aa` (firmware objects `DEV-1da84b82-Pf38f504f-DEBUG`, panda signature `082185c96abe5cc7`),
`d58f5f0cd0` + `5484c394a4` (Resume Assist with the E4 stop-and-go gates, Python only).
**Base: StarPilot `stable` 7.1.4 (`b30674c9d9`)**, merged as `7487342ab1` (from 7.1.2 `38d83cf8bb`). Rebuilt on the device: firmware
`14ac29f66c` (`DEV-7487342a-Pf38f504f-DEBUG`; the comma three flashes `panda.bin.signed`, signature `5e632bd2246765f3`) and pandad +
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
| **Auto Brake Hold (alpha)** (vehicle page, parked only) | Off | Standalone. In D, with ACC in standby and the foot on the brake for 0.4 s, OP presses Set once per stop so the car's own brake hold latches. The gas ends it (OP's own Cancel follows within 0.2 s), and so does a brake tap. It re-arms only above 1.5 km/h. |
| **Record drives to NVMe** (vehicle page) | — | Unrelated storage switch, unchanged. |
| Always On Lateral | (StarPilot) | Unchanged. AOL keeps working at params 18/50/114/178 (`aol_policy.h`, `test_aol.py`). |

Removed from the UI in this PR: 9 per-feature V40 rows (OP Braking, OP Braking for stops, OP stops and holds, Hands-off stop and
go, Green-light Resume, Pull-away, Stop-sign 2 s shadow, Commanded stop, Resume Assist) and the Byte-5 Pre-Fill test row.

## 2. Architecture

### 2.1 Buses and nodes
- **Bus 0 (powertrain):** ECM (0x145 ACC state: `a1` engaged, `b9` standstill hold, `fe` standby, `f9` lockout; 0x2C5),
  BCM/brake module (0x1B0 BrakeMessages: BrakeStatus, hold flag, BrakePress0), wheel speeds + brake light (0x0F5), pedals (0x55),
  speed (0x150), steering-wheel buttons (0x10). **CVM / City Safety (0x260) is a separate module on bus 0. Nothing here touches it.**
- **Bus 2 (forward camera, "FSM"):** ACC status 0x30, accel request + hydraulic brake flags A/B + stopping bit 0x160, ACC mode /
  traction / SpeedTarget 0x280, lead 0x270, 0x355.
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
| **ISO 11270** (LKA) | Lateral control is unchanged by this PR (angle limits and relay tolerance in `volvo_c1.h`, AOL policy). | Not re-validated here. |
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
  - The camera stock-cancels its own no-target holds (§0.43 B). The camera-cancel alert covers it.
  - Engine-only decel tops out at −0.35 … −0.57 m/s².
  - Rare single-frame `commIssue` blips after ~27 ms carState gaps (9a, 9f). They never disengaged OP while engaged.

## 7. Before upstream submission

1. Run `opendbc/safety/tests/misra/test_misra.sh` and fix any findings in `volvo_c1.h`.
1a. Ignition-on check on the 7.1.4 base (volvo/114, controlsd/selfdrived/card/aolSafetyWire running, 0 CAN gaps > 25 ms).
2. Validate on the car: F2 behind a turning lead in traffic, green-light Resume ×3, Resume Assist (E4) in queues (and 0 fires
   at red lights with crossing traffic), and Auto Brake Hold on a closed lot.
3. Decide whether the dormant dev hooks (§2.3) are deleted or kept behind a developer-only build flag.
4. Split the PR: panda safety mode, car port, then UI. Keep `PR_SPEC.md` out of the upstream diff.
