# StarPilot
# StarPilot
## Volvo V40 (`c12v40712`) — OpenPilot Longitudinal & Stop-and-Go Progress

**Overall Progress: `96%` Ready**

`[████████████████████████████████████████████████░░] 96%`

* **Branch:** `c12v40712` (`aff046cffd`): `c1v40` (`908a2b9827`) rebased on **StarPilot 7.1.2** (`38d83cf8bb`). `c1v40` on StarPilot 7.1.0 stays the rollback
* **Panda Firmware:** `DEV-f306bb13-Pf38f504f-DEBUG`, rebuilt on the device for `f306bb1317` with `pandad`, the `car.capnp` C++ bindings and the static libs (`aff046cffd`). Signature matches on the bench; the ignition-on checks (`param 178`, AOL wire, no `controlsMismatch`) are still to run at the first car start
* **Safety Mode & Param:** `VOLVO` / `178` (`C1 + LONG + BRAKE_TEST + PULLAWAY`) with Always-On-Lateral (`alternativeExperience: 32`)
* **ACC Health:** One ignition-cycle lockout since the Early ECM Cancel (Route `7c`: the ECM ignored the Cancel with a radar lead at the stop) → **"TAP THE BRAKE NOW"** alert added; none in Route `7f` (Cancel dropped ACC in `0.37 s`) or Route `81` (21 stock holds, every `Set` → `ff`/`b9`); none in Routes `83`/`84`

### Milestone Roadmap

| Stage | Status | Milestone | Key Engineering Unlock |
| :--- | :---: | :--- | :--- |
| **1. Full Stop & AEB Hold** | ✅ **CLEARED** | Stop smoothly to `0 km/h` with City Safety ON | 5-signal CAN masking stack (`0x30`, `0x160`, `0x280`, `0x270`, `0x355`) |
| **2. ECM Lockout Trap** | ✅ **CLEARED** | Eliminate ignition-cycle ACC faults | `+0.3 s` Early ECM Cancel beats the ECM's `2.6 s` `b9` lockout timer |
| **3. StarPilot 7.1.0 Port (`c1v40`)** | ✅ **CLEARED** | Rebased onto `c1v40` & daily drivable | Unified V40 UI registry + ARM-built Panda firmware, `pandad`, and `aol.py` (`param 178`) |
| **3b. StarPilot 7.1.2 Rebase (`c12v40712`)** | 🎯 **IN PROGRESS** | Same V40 behaviour on 7.1.2 | 60 commits on `38d83cf8bb`; allowlist guards (`safety.h` 0/2/8/18/50/114/178, AOL 2/8/18/50/178) + mutation-checked tests; no new V40 test failures. Firmware/`pandad` flashed with a matching signature; the first car start and drive must match the **`c1v40` baseline: 8 lights / 0 FP** |
| **4. P1/P2 Release & Ramp Timing** | ✅ **CLEARED** | Release `BrakeHold` & step acceleration cleanly | **20/20 releases (`18–40 ms`)** + TX-timed ramp jitter fix + immediate `+5 -> +12` launch ramp |
| **5. Camera Override Bridge (`0x28C`)** | ✅ **CLEARED** | Bypass `0.53 m` watchdog & hand over at `~4.1 km/h` | **5/5 hands-off passes in Route `7b`** + Routes `7c`/`7f` passes via Bus 2 `0x28C` b1 bit 6 mask; upgraded to **`2.4 s / 2.5 s` cap**, **`120 s` red-light window**, and **`0.0 km/h` lead-flicker guard** (`e8e9354725`). **Route `81`: 13/15 hands-off passes**; the 2 misses were a parked car ahead in the kerb lane keeping the camera's target (`0x30` `8f`) set, so the spoof never started and the camera cancelled (`0x08`) at `0.51`/`0.54 m` → the window now ends at **`0.40 m`** if `8f` hasn't cleared (`0d3ab37739`, not driven yet) |
| **6. Stop-Sign Stop & Hand-Back** | 🎯 **IN PROGRESS** | Stop at the line, hand back cleanly | Commit latch: no more fade-out at `5–7 km/h`, brake flags stay on (`≤ −0.08`), onset capped at `−1.0` (`d568a1d1c4`). Onset now waits for the required decel (`stopDecel ≥ 1.3`, `264f7af443`): **Route `83`: stop #1 `~1.7 m` short of the line** (was `20–37 m` in Routes `7c`/`7f`/`82`), stop #2 still `~15 m` short (hard brake build, downhill). Stop #3 (same sign as #1) lost its stop signal mid-stop at `21.4 km/h`, `~4 m` from the line: the model's horizon jumped `54 → 73–85 m`, StarPilot's `light_cleared` ended the stop (confirmed by replaying Enhanced Stop on the log) → **mid-stop latch** keeps braking through a signal dropout below `30 km/h` (`908a2b9827`, not driven yet). Both OP hand-backs showed "Controls Mismatch" (also in Route `82`) |
| **7. Driver Cues** | ✅ **CLEARED** (Routes `81`/`83`) | Tell the driver what the car needs | **"Hold the Brake"** silent on **21/21 stock holds** and **shown at both of OP's own stops** (Route `83`; at stop #1 the car rolled `~0.7 m` on the hand-back until the driver braked); **"Press Gas to Move"** **3/3** correct, gone `0.01 s` / `7 ms` after the gas; **"TAP THE BRAKE NOW"** never needed (`f49cfb0171`) |
| **8. Green-Light Shadow** | 🎯 **IN PROGRESS** | Autonomous green-light go | **`faceDetected ∧ ¬isDistracted` shadow logger**: **8 / ~20** lights logged (Routes `7f` + `83` + `84`: 5 front of queue, 3 queued, 4 turns), **0 false positives** (the `c1v40` baseline for `c12v40712`). **First live `planner_would_go` ahead of the driver (Route `83`, front of queue):** `+0.39 s` after green with nothing blocking, **`0.51 s` before the driver's `Resume`** (model `+0.97 s`). Route `84`: `0.20 s` ahead of `Resume` at one light, a tie at the other. Queued holds correctly blocked by the lead |
| **9. Stop-Sign 2 s Shadow** | 🎯 **IN PROGRESS** (logs only) | Auto-`Resume` 2 s after a stop-sign hold | **3 / ~20** real stop signs (Routes `7f`, `81`), 0 false positives on the gates, but **Route `81` 216.9 s: a crossing ute visible on the wide camera was missed by radar until `0.7 s` before it crossed** (`yvRel = 0` on every track, narrow field of view). **Stays shadow-only** until there's a wide-camera cross-traffic check |

### Current Daily-Driver Toggle Setup (`c12v40712` @ `aff046cffd`)

| Toggle | Current State | Purpose |
| :--- | :---: | :--- |
| **Alpha Longitudinal** | **ON** | Enables openpilot longitudinal control (`param 178`). |
| **Resume Assist** | **ON** | Auto-resumes behind departing lead cars (yields automatically while no-lead pull-away is armed). |
| **Pull-away with no car ahead** | **ON** (`15 km/h` / `28c`) | Holds `PREP` up to **`120 s`** (ignoring `0.0 km/h` lead flicker), releases `BrakeHold` on `Resume`, and bridges `0 → ~4.1 km/h` via Bus 2 `0x28C` mask (`≤ 2.4 s` / `≤ 5.5 km/h`) until stock ACC takes over. Ends the window at `0.40 m` if the camera's target (`8f`) never clears. |
| **Stop-sign 2 s auto-resume (shadow, logs only)** | **ON** | Logs when it *would* `Resume` 2 s after a stop-sign hold; sends nothing. |
| **OP Braking** | **ON** | Smooth deceleration behind radar leads above 20 km/h. |
| **OP Braking for stops** | **ON** | Slows for stop signs and red lights via StarPilot's planner. |
| **OP stops and holds at a stop** | **ON** | Unified stop-and-go stack: `< 15 km/h` committed stop-distance latch, cross-traffic closer-target braking, AEB-active hold, and coupled Early ECM Cancel (`+0.3 s`) with the **"TAP THE BRAKE NOW"** backup and the **"Hold the Brake"** cue at OP's standstill. Keeps braking through a stop-signal dropout below `30 km/h` (≤ `6 s`). |
| **NVMe** | **OFF** *(optional)* | Logs routes to internal storage when disabled to reduce heat and power draw. |

### Final Steps (`96% → 100%`)

- [x] **`120 s` Red-Light Window:** long reds stay armed (Route `7c` `51.8 s`, Route `7f` `32.9 s` / `46 s`) and `Resume` pulls away.
- [x] **No Stop-Sign Fade-Out:** the commit latch keeps braking to `0 km/h` (Routes `7c`/`7f`).
- [x] **Drive the Route `7f` fixes in stock holds (Route `81`):** no "Hold the Brake" in 21 stock holds; "Press Gas to Move" 2/2 and gone on the gas.
- [x] **"Hold the Brake" after OP's own stop:** shown at both OP standstills in Route `83`.
- [ ] **First `c12v40712` car start (parked, ignition on):** `pandaStates` safety `volvo` / `178` (never `noOutput`); `aolSafetyWire` publishing; no `commIssue` / `controlsMismatch`.
- [ ] **Drive the `8f` abort (`0d3ab37739`):** behind a parked car, expect `spoof never started: camera target at 0.40 m` with **no `0x08` afterwards** (only ~`0.12 m` margin; lower to `0.30 m` if it still fires).
- [x] **Start stop braking later (`264f7af443`):** Route `83` stop #1 `~1.7 m` short of the line (was `20–37 m`).
- [ ] **Drive the mid-stop latch (`908a2b9827`):** at the Route `83` stop-sign, look for `stop latched` in the carlog; hard brake builds still stop `~15 m` short; Controls Mismatch at OP hand-backs.
- [ ] **Camera keeps its brake flag all hold (`n = 4` with Route `83`'s late red):** no pull-away window, so `Resume` can't release — it only lets go when the camera clears its own stop bit; find the trigger (the driver gets "Press Gas to Move" meanwhile).
- [ ] **Collect ~20 Real Stop Signs in the 2 s Shadow (`volvo_stop_sign_2s`):** `3 / ~20` so far; review every `would_go` on the **wide camera**; needs a cross-traffic check radar can't give.
- [ ] **Collect ~20 Real Traffic Lights in Shadow Mode (`volvo_pullaway_shadow`):** `8 / ~20` so far, 0 false positives, live planner detections ahead of the driver in Routes `83`/`84`; review `planner_would_go` against `qcamera` green.
- [ ] **Flip Green-Light Actuation ON (`100%` Hands-Free Stop & Go):** automatic `Resume` on verified green lights.




---


[![Ask DeepWiki](https://img.shields.io/badge/Ask-DeepWiki-blue?logo=readthedocs&logoColor=white)](https://deepwiki.com/StarPilotHQ/StarPilot)
[![Discord](https://img.shields.io/discord/1387432184121393333?label=Discord)](https://firestar.link/discord)
[![Last Updated](https://img.shields.io/github/last-commit/StarPilotHQ/StarPilot)](https://github.com/StarPilotHQ/StarPilot)
[![Wiki](https://img.shields.io/badge/Wiki-StarPilot-blue?logo=wiki)](https://wiki.firestar.link)
[![App Store](https://img.shields.io/badge/App_Store-black?logo=apple&logoColor=white)](https://firestar.link/ios)
[![Google Play](https://img.shields.io/badge/Google_Play-green?logo=googleplay&logoColor=white)](https://firestar.link/android)

StarPilot is an open source driver assistance system for comma 3, 3X, and 4. This branch is where you can try StarPilot 7.0.

## What's on testing

* **Lane Centering 2.0** can keep the car centered when only one lane line is visible in certain scenarios. When lane markings are unreliable, it falls back to the driving model's path.
* **Enhanced Stops** improves stops at stop signs and traffic lights. Vision Stop Sign Detection uses the road camera to recognize stop signs.
* **Custom Controllers** improve turning behavior on supported vehicles. The Firestar Lateral Method adapts steering to your car, and StarPilot's longitudinal planner manages acceleration and braking on supported radar and vision-only configurations.
* **Custom Models** let you choose from community fine tunes in Galaxy's Model Manager.
* **On-Device UI Replay** lets you review a recorded drive with the driving interface overlaid on the footage.

## StarPort and companion apps

**StarPort** puts the driving display on a compatible Android Auto head unit, with navigation, music controls, and model connection status. Use Mapbox or Google Maps for route guidance, and play audio through compatible car speakers with Spotify Connect or phone audio.

**Galaxy** lets you change settings, download models, update StarPilot, run diagnostics, and manage dashcam footage from your phone. The native apps connect over Wi-Fi, Firestar Link (HTTPS), or Bluetooth. [Download for iOS](https://firestar.link/ios) · [Download for Android](https://firestar.link/android)

## Getting started

Find supported hardware, installation steps, and settings in the [StarPilot wiki](https://wiki.firestar.link). Ask questions in the [community Discord](https://firestar.link/discord) or [open a driving support ticket](https://firestar.link/logs).

## More driving and device features

* Always On Lateral keeps steering assistance available independently of adaptive cruise on supported vehicles.
* Speed Limit Controller uses dashboard, map, or vision data. Curve Speed Controller learns from how you take curves.
* Driving Profiles and Traffic Mode, adjustable alert volume, and vehicle-specific tuning.
* Bluetooth keyboards, controllers, and steering wheel remotes.
* Sentry Mode records motion while parked. V-ASM uses the driver-facing camera to detect vehicles alongside the car.

## GM-only Features

* Increased LKAS fault resiliency
* ASCM_INT and SASCM support
* Custom lateral torque controller, with special tuning for Bolts
* 50% extra torque on 2017 Chevy Bolt
* Improved lateral and longitudinal tuning
* Dashboard cruise control display speed spoofing for vehicles with pedal interceptor
* Extra steering wheel button functionality for vehicles with pedal interceptor
* Optional toggle to boot comma when remote starting your vehicle

## Development

Dependencies are included as ordinary source folders. No recursive submodule checkout is needed. [upstream-sync.json](upstream-sync.json) records the openpilot baseline and the source revisions used for vendored dependencies.

The familiar development entry points are retained:

| Command | Purpose |
| --- | --- |
| `./build` | Build the device software using the matching AGNOS environment |
| `./build --panda` | Build the supported Panda firmware targets |
| `./c3` | Open the comma 3 interface on a development host |
| `./c4` | Open the comma four interface on a development host |
| `./onroad` | Open the onroad development view |
| `./dev` | Use the isolated host development environment |
| `./test` | Run local pre-push regression checks without changing device artifacts |

See the [build guide](docs/how-to/laptop-device-build.md) for setup, prerequisites, and target-specific behavior. The [UI guide](openpilot/starpilot/ui/README.md) describes desktop previews and their limits.

## Testing and vehicle support

StarPilot retains upstream vehicle and Panda safety interfaces and adds regression coverage for its custom behavior. The [safety workflow](.github/workflows/safety.yaml) and feature tests cover distinct parts of the system. A passing interface test, model comparison, or bench run does not establish driving support for every configuration.

Support depends on the vehicle configuration and enabled feature. An existing vehicle identifier or settings page does not by itself establish driving support. Model Laboratory currently exposes management controls, but paired driving inference remains unavailable pending integration and Chestnut validation.

## Integrations and credits

StarPilot builds on [comma.ai's openpilot](https://comma.ai/openpilot), which provides automated lane centering, adaptive cruise control, lane change assist, and driver monitoring.

* **JetLink** is an experimental integration with Zeph Leggett / ZoomPilot's host software. Run a larger driving model on a compatible USB-connected laptop, phone, tablet, or Jetson. See the [JetLink setup and hardware guide](openpilot/starpilot/models/JETLINK.md).
* **Chestnut eGPU** is supported on comma 3, 3X, and 4. The 3 and 3X may need additional GPS setup. The model switcher also supports comma's tinygrad driving models.
* Additional vehicle and hardware integrations include the comma pedal interceptor, Toyota SDSU, ZSS and CAN filter configurations, pre-AP Tesla, Ford, and Polestar 2.

Ford-specific lateral-control and vehicle-support work includes substantial adaptations from
[BluePilot](https://github.com/BluePilotDev/bluepilot/tree/bp-7.0), principally developed by
[Alan Polk](https://github.com/alan-polk) with additional BluePilot contributors. StarPilot's
implementation has since diverged, but that does not erase its lineage. See [CREDITS.md](CREDITS.md)
for the code-level provenance and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for applicable
upstream notices and terms. BluePilot and its contributors do not maintain or endorse StarPilot;
please direct support requests for this adaptation to the StarPilot project.

Hyundai, Kia, and Genesis angle steering and related vehicle support include substantial adaptations
from [sunnypilot](https://github.com/sunnypilot/sunnypilot/tree/hkg-angle-steering-2025) and its
[opendbc angle-steering branch](https://github.com/sunnypilot/opendbc/tree/hkg-angle-steering-2025).
StarPilot's implementation has diverged significantly; the upstream contributors do not maintain
this adaptation. Detailed code lineage is recorded in [CREDITS.md](CREDITS.md).

## Third-Party Notices

* Portions of this software include modified versions of the Material Design Icons provided by Google under the Apache License 2.0. A copy of the license is included in the `LICENSE-MDI` file.
* Ford support includes software adapted from BluePilot's `bp-7.0` branch. The source repository contains both a standard MIT notice and a separate custom SUNNYPILOT LLC notice; StarPilot preserves both in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
* Hyundai, Kia, and Genesis support includes software adapted directly from sunnypilot's HKG angle-steering branch and sunnypilot/opendbc. StarPilot preserves the applicable notices in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

> This project uses software from Haibin Wen and SUNNYPILOT LLC and is licensed under a custom license requiring permission for use.
