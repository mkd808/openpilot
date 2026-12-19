# StarPilot
## Volvo V40 (`c1v40noaeb` / `c12v40712`) — OpenPilot Longitudinal & Full Hands-Off Stop-and-Go

**Overall Progress: `98%` Ready (`F1–F5` Full Loop Verified on Car · Ready for Green-Light Live Test)**

`[█████████████████████████████████████████████████░] 98%`

* **Active Development Branch (`param 114` Hands-Off Stop & Go):** `c1v40noaeb` (`121300dc83`): scoped `≤ 25 km/h` (`< 27 km/h`) dual-bus (`Bus 0` + `Bus 2`) takeover stop-and-go on **StarPilot 7.1.2**, preserving factory `FSM` radar+camera AEB (`4–80 km/h`) above `27 km/h` and behind tracked leads, with independent windshield laser **CVM City Safety (`0x260`, `4–50 km/h`)** untouched at all speeds.
* **Daily Fallback Branch (`param 178` Full-Time FSM AEB):** `c12v40712` (`bf044be5cf`): StarPilot 7.1.2 rebase with full-time active `FSM` (`4–80 km/h` AEB at all speeds), `0x28C` `0.30 m` `8f` abort, `9 m` start-braking onset margin, and visible-lead radar filter (`DEV-393f54b4` / `bf044be5cf`).
* **Panda Firmware (`c1v40noaeb`):** `DEV-c1b3a4b8-Pf38f504f-DEBUG` (signature `a6fd4843021dd869` verified on device). Enforces `0x160` `50 Hz` cadence (every 5th copy masked), `0x355` `CB`/`CF` + `55/AA` handshake, `0x270` cancel bit masking, `0x145` b7 (`ff → fe`) standby masking in `volvo_c1_tko_arming()`, `0.3 s` `0x160` `0x20` launch Resume marker, and `185 s` car / `190 s` Panda bounded hand-back inside the `200 s` template & `240 s` BCM hold limits.
* **Safety Modes & Params:** `VOLVO` / `114` (`C1 + LONG + BRAKE_TEST + TAKEOVER`, scoped `≤ 25 km/h`) or `VOLVO` / `178` (`C1 + LONG + BRAKE_TEST + PULLAWAY`) with Always-On-Lateral (`alternativeExperience: 32`).
* **Process & ACC Health:** `0` `carState` gaps `> 30 ms` (`max 26.8 ms` across `12.8 min` in `Route 99`), `0` mid-drive `commIssue` alerts, `aolSafetyWire` `10.00 Hz`, and zero `f9` ignition-cycle lockouts in normal operation across `Routes 84–99`.

### Milestone Roadmap

| Stage | Status | Milestone | Key Engineering Unlock |
| :--- | :---: | :--- | :--- |
| **1. Full Stop & City Safety** | ✅ **CLEARED** | Stop smoothly to `0 km/h` with City Safety ON | 5-signal CAN masking stack (`0x30`, `0x160`, `0x280`, `0x270`, `0x355`) + untouched `CVM` (`0x260`, `4–50 km/h`) |
| **2. ECM Lockout Trap** | ✅ **CLEARED** | Eliminate ignition-cycle ACC faults | `+0.30 s` Early ECM Cancel (`param 178`) / active `b9` hold arbitration (`param 114`) |
| **3. StarPilot 7.1.2 Rebase (`c12v40712`)** | ✅ **CLEARED** | V40 daily baseline running on StarPilot 7.1.2 | Rebased onto `7.1.2`; `0x28C` `0.30 m` `8f` abort + `120 s` red-light window + `0.0 km/h` lead-flicker guard (`bf044be5cf`) |
| **4. Solo Stop Onset & Mid-Stop Latch** | ✅ **CLEARED** | Start braking reliably & survive horizon dropouts | `stopDecel ≥ 1.30 m/s²` using **`9 m` start-braking margin** (`6 m` target margin once braking), `-c1_want` wind-up gate, and visible-lead radar filter (`e1d1fd5785`) |
| **5. `≤ 25 km/h` Clean Camera Standby (`F1`)** | ✅ **CLEARED** | Drop `FSM` to standby without fault pulses | `0.3 s` camera Cancel + `Bus 2` `0x145 b7` (`ff→fe`) + continuous `0x1B0` masking drops `FSM` into clean `8a` standby in **`~30 ms`** with zero `0x270` cancel pulse (`Routes 92`, `95`, `99`) |
| **6. Indefinite Hands-Off `0.0 km/h` Hold (`F2`)** | ✅ **CLEARED** | Hold standstill without foot brake or `Set` | Replays captured active `0x30` (`00/5c` stateless split, bit 4 clear) + `0x160` (`-1` count `3f/bf`, live measured accel) + `0x355 cf` in `b9` → **`40.1 s` OP takeover hold** (`Route 92`) & **`226.9 s` flat stock hold** (`Route 99`) verified |
| **7. Standstill Launch & `33.0 km/h` Resync (`F3–F5`)** | ✅ **CLEARED** | Release hold, accelerate & re-arm `FSM AEB` | **Routes `95` & `99` verified:** Steering `Resume` unlocks `b9 → a1` in **`61 ms`**, fires `0.30–0.32 s` `0x160` `0x20` marker + `0x280` `DRIVE` mode (`37→93` traction, **`3/4` clean uphill `+1.1°..+2.2°` launches**, `1.39–1.75 s` to `5 km/h`), and **`c2_set` at `33.0 km/h` wakes `FSM` back into `8e/8f` ACC in `~0.14 s` (`2/2` first try)** while OP stays engaged |
| **8. `100 Hz` Loop Health & Safety Cues (`121300dc83`)** | ✅ **CLEARED** | Zero `commIssue` stalls & loud camera-drop alert | Kept `params_thread` on `core 4` (`0` gaps `> 30 ms` in `Route 99`), `41%` faster 4-signal radar parser, `b9 ≥ 1.0 s` automated launch gate, and loud **`"TAKE CONTROL"`** alert on rolling `0x30 b3 0x10` camera cancels (`121300dc83`) |
| **9. Green-Light Auto-Launch (`param 114`)** | 🎯 **READY TO TEST** | Hands-free launch on green at solo red lights | Toggle unlocked under `param 114` (`121300dc83`); ready for controlled front-of-queue red-light verification (`3` clean tries before heavy traffic) |
| **10. Stop-Sign 2 s Shadow** | ⚪ **OPTIONAL** (logs only, parked) | Auto-`Resume` 2 s after a stop-sign hold | Not on the `100%` path. Stopping at stop signs is OP's own stop + takeover hold (`Route 99` L2/L3, driver `Resume`); the shadow only ever asked whether OP could **drive off** alone and is inert at `114` (arms on the `178` pull-away's `prep`: `0` log lines in `Route 99`). `3` real stop signs logged, `0` false positives; any stop-sign auto-go still needs wide-camera cross-traffic detection (`Route 81` `216.9 s` crossing ute). `StopSignGuard` keeps green-light `Resume` off near stop signs |

### Always-On Safety Invariants

* **CVM City Safety (`0x260`, `4–50 km/h`):** Separate windshield laser AEB module on `Bus 0` — never sent, masked, or spoofed by openpilot (`100%` active across all speeds and takeover states).
* **Seatbelt (`0x3C8`):** Factory safety path untouched (`Route 99`, `771.85 s`: unlatching belt in `D` turned ECM ACC off `+1.36 s` later, released hold to driver, and disengaged OP cleanly).
* **Pedals, Brake Light (`0x0F5`) & EPAS:** Factory driver overrides untouched; driver brake or gas always ends openpilot immediately.

### Toggle Setup (`c1v40noaeb` @ `121300dc83`)

| Toggle | Test (`param 114`) | Daily Fallback (`param 178`) | Purpose |
| :--- | :---: | :---: | :--- |
| **Alpha Longitudinal** | **ON** | **ON** | Enables openpilot longitudinal control. |
| **Hands-off stop and go (AEB off at stops)** | **ON** (`114`) | **OFF** | Scoped `≤ 25 km/h` solo stop takeover (`8a` standby in `30 ms`, flat `0.0 km/h` hold up to `185 s`, `Resume` launch, `33.0 km/h` `c2_set` camera resync). Requires ignition cycle when toggled. |
| **Pull-away with no car ahead** | **OFF** | **ON** (`178`) | Mutually exclusive with Takeover; uses `0x28C` byte 1 bit 6 bridge (`≤ 2.4 s` / `0.30 m` `8f` abort) while keeping `FSM` active full-time. Requires ignition cycle when toggled. |
| **Commanded stop (double-tap LKA)** | **ON** | **ON** | Double-tapping LKA (`≤ 1.5 s`) at `≥ 30.0 km/h` with no lead commands a solo stop to `0.0 km/h`. |
| **Resume Assist** | **ON** | **ON** | Auto-resumes behind departing lead cars (`8.7 s` hold → auto-launch verified in `Route 8e`). |
| **Green-light Resume (alpha)** | **ON** *(test next)* | **OFF** / **ON** | Unlocked for both `114` and `178` (`121300dc83`); launches automatically after `b9 ≥ 1.0 s` when `planner_would_go` detects green (`faceDetected ∧ ¬isDistracted`). |
| **Stop-sign 2 s auto-resume (logs only)** | *Optional* (inert) | *Optional* | Shadow telemetry only (`volvo_stop_sign_2s`); sends no actuation and logs nothing at `114`. Not needed for any remaining step; slated for removal in the toggle cleanup. |
| **OP Braking / Stops / Holds** | **ON** | **ON** | Smooth radar braking, `stopDecel ≥ 1.30` (`9 m` onset margin), and standstill hold stack. |

### Final Steps (`98% → 100%`)

- [x] **Clean `≤ 25 km/h` Camera Standby (`F1`):** `~30 ms` transition to `8a` with zero `0x270` cancel pulse (`Routes 92`, `95`, `99`).
- [x] **Indefinite Hands-Off `0.0 km/h` Hold (`F2`):** `40.1 s` OP hold (`Route 92`) & `226.9 s` flat stock hold (`Route 99`).
- [x] **Uphill `Resume` Launch & `33.0 km/h` Resync (`F3–F5`):** `61 ms` `b9 → a1`, `DRIVE` mode `0x280`, `3/4` clean uphill `+2°` launches, `~0.14 s` camera resync to `8e/8f` at `33.0 km/h` (`2/2`), and `50 ms` re-`Set` with zero `f9` lockout (`Routes 95`, `99`).
- [x] **Zero `commIssue` Stalls & Rolling Camera-Cancel Alert (`121300dc83`):** `0` `carState` gaps `> 30 ms` in `Route 99` (`553be4db18`), `b9 ≥ 1.0 s` automated launch gate, loud `"TAKE CONTROL"` alert on `0x30 b3 0x10`, and `"Green-light Resume (alpha)"` unlocked under `param 114`.
- [ ] **Green-Light Auto-Launch Live Verification (`114`):** Enable `"Green-light Resume (alpha)"` while parked, verify `3` clean front-of-queue red-light stops → `b9 ≥ 1.0 s` holds → automated `0x10` `Resume` launches → `33.0 km/h` camera resyncs, plus `1` extended takeover hold to the `185 s` hand-back bound (`F7`).
- [ ] **Final Toggle Cleanup:** Retire temporary alpha/test toggles (`§0.45 E`, incl. the optional `volvo_stop_sign_2s` shadow) once green-light auto-launch passes, and preserve `c12v40712` (`bf044be5cf`) as the `param 178` fallback.
- *Optional, not required for `100%`:* stop-sign auto-go (`volvo_stop_sign_2s`, `~20` signs) — only with wide-camera cross-traffic detection; until then the driver presses `Resume` at stop signs.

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
