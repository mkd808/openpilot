"""Parked preference for the Volvo V40 commanded stop: a double-tap of the dash LKA switch makes OP brake to a stop and
HOLD, independent of the planner's stop detection.

A deterministic way to get OP's solo stop anywhere quiet (a street, a lot) without a stop sign or a red light. With this on,
double-tapping the LKA button (two quick presses, which leaves the switch where it was) while OP long is active at 30-45 km/h,
feet off and no car ahead, makes OP brake smoothly to a standstill and hold the car with OP's own stop: the full-stop stages
and the C3 logic, and at param 114 the takeover as for any OP stop. Driver-commanded, so no phantom braking; gas, brake, a
lead or another double-tap ends it. Every ignored double-tap is logged (volvo_c1_cmdstop). Read at ~1 Hz
(CarControllerParams.C1_OP_CMD_STOP_FLAG), so it takes effect without a restart, at either param (114 or 178).

Retired in 27eec3b1b2 (its file deleted at every car start), back for handoff 0.36 after route 91's double-taps did nothing.
On by default: the rollout creates the file, and the row's default is On."""

import os

from opendbc.car.volvo.values import CAR, CarControllerParams, VolvoSafetyFlags
from openpilot.starpilot.ui.feature_settings_state import FeatureRow
from openpilot.starpilot.vehicle_selection import read_selection

KEY = 'VolvoC1CmdStop'
LABEL = 'Commanded stop — LKA double-tap (test)'
DESCRIPTION = ("Double-tap the dash LKA button at 30-45 km/h with no car ahead and feet off, and OP brakes to a stop and " +
               "HOLDS, without a stop sign or a red light. Works with hands-off stop and go on or off. Gas, brake, a car " +
               "ahead or another double-tap ends it. Always be ready to brake.")
FLAG = CarControllerParams.C1_OP_CMD_STOP_FLAG


def enabled(path: str = FLAG) -> bool:
  try:
    return os.path.isfile(path)
  except OSError:
    return False


def capability(owner):
  cp = owner.vehicle_params()
  if cp is None or cp.brand != 'volvo' or cp.carFingerprint != CAR.VOLVO_V40 or not cp.openpilotLongitudinalControl:
    return None
  if not any(cfg.safetyParam & VolvoSafetyFlags.C1_BRAKE_TEST for cfg in cp.safetyConfigs):
    return None
  selection = read_selection(owner.params)
  return (str(cp.carFingerprint), str(cp.brand), selection.raw) if selection.readable and selection.valid else None


def row(owner, parked: bool, cap) -> FeatureRow:
  on = enabled()
  # Off is always allowed; On only while parked
  allowed = on or (parked and owner.authority('parked_preferences'))
  return FeatureRow(KEY, LABEL, 'On' if on else 'Off', b'1' if on else b'0', ('Off', 'On'), available=allowed,
                    default_value='On', capability=cap,
                    reason=DESCRIPTION if allowed else 'Can be turned on only while parked')


def apply(owner, request, path: str = FLAG) -> bool:
  if not request.confirmation or request.value not in ('Off', 'On') or request.dependencies:
    return False
  turning_on = request.value == 'On'
  if (request.capability is None or request.capability != capability(owner) or
      request.vehicle_fingerprint != owner.vehicle_fingerprint() or
      request.expected not in (None, b'0', b'1') or (request.expected is not None and request.expected != (b'1' if enabled(path) else b'0'))):
    return False
  if turning_on and not owner.authority('parked_preferences'):
    return False
  try:
    if turning_on:
      with open(path, 'a'):
        pass
    else:
      try:
        os.remove(path)
      except FileNotFoundError:
        pass
  except OSError:
    return False
  return enabled(path) == turning_on
