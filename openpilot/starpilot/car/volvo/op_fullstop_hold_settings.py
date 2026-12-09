"""Parked preference for Volvo V40 AEB-on hold (v40aeb0): OP stops and HOLDS at a bare stop, camera (AEB) active on the approach.

Unlike the whole-drive takeover (AEB off the entire drive), this enables the standstill hold with the stock ACC camera
left in its normal state - so FSM collision warning / automatic brake stays ON through the whole approach, and only the
~90 ms camera self-fault at the standstill is bridged (volvo_c1.h fs_standstill_hold keeps OP asserting ACCStatusActive
so the brake module never sees ACC drop and keeps the latch). City Safety lives in the CVM (a separate module) and is
unaffected by the FSM state. Read at ~1 Hz (CarControllerParams.C1_OP_FULLSTOP_HOLD_FLAG), takes effect without a
restart. Needs OP full stop. Test in a quiet spot with no car ahead, foot ready; disengage with the brake or gas."""

import os

from opendbc.car.volvo.values import CAR, CarControllerParams, VolvoSafetyFlags
from openpilot.starpilot.ui.feature_settings_state import FeatureRow
from openpilot.starpilot.vehicle_selection import read_selection

KEY = 'VolvoC1FullStopHold'
LABEL = 'OP full stop HOLD — AEB on (test)'
DESCRIPTION = ("Test (v40aeb0). At a stop with no car ahead OP stops and HOLDS the car hands-free, keeping the stock ACC " +
               "camera (collision warning / auto-brake) ON the whole approach - only the standstill is bridged. City " +
               "Safety stays on. Press the gas to go. Needs OP full stop. Always be ready to brake.")
FLAG = CarControllerParams.C1_OP_FULLSTOP_HOLD_FLAG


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
