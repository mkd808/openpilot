"""Parked preference for Volvo V40 commanded stop (v40aeb0): a double-tap of the dash LKA switch makes OP brake to a
stop and HOLD, independent of the planner's stop detection.

A deterministic way to test the standstill latch. With this on, double-tapping the LKA button (two quick flicks, which
leaves the switch where it was) while OP long is active at 30-45 km/h, feet off and no car ahead, makes OP brake
smoothly to a standstill and hold the car hands-free with the C3 double logic - without needing the model to see a stop
sign. It's driver-commanded, so no phantom braking; gas, brake, a lead or another double-tap ends it, and City Safety
(CVM) stays on as a backstop. Lateral is unaffected: engaged ACC keeps steering even with LKA toggled. Read at ~1 Hz
(CarControllerParams.C1_OP_CMD_STOP_FLAG), takes effect without a restart. Test in a quiet spot, foot ready."""

import os

from opendbc.car.volvo.values import CAR, CarControllerParams, VolvoSafetyFlags
from openpilot.starpilot.ui.feature_settings_state import FeatureRow
from openpilot.starpilot.vehicle_selection import read_selection

KEY = 'VolvoC1CmdStop'
LABEL = 'Commanded stop — LKA double-tap (test)'
DESCRIPTION = ("Test (v40aeb0). Double-tap the dash LKA button at 30-45 km/h with no car ahead and OP brakes to a stop " +
               "and HOLDS hands-free, independent of the planner - a deterministic latch test. City Safety stays on. " +
               "Gas, brake or a lead ends it. Lateral keeps steering while engaged. Always be ready to brake.")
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
                    default_value='Off', capability=cap,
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
