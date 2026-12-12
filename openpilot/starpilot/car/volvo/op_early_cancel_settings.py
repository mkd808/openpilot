"""Parked preference for Volvo V40 early ECM hand-back (v40aeb0): 0.3 s after the brake hold latches in OP's own stop, OP
presses the stock Cancel until the ECM drops ACC.

Routes 64-68: in every hold the ECM either drops ACC before the camera's own cancel ~1.2 s after the latch (Set works
afterwards) or, still engaged, enters its b9 state at ~2.6 s and refuses the next Set until an ignition cycle. In the two
holds that worked the driver had lightly touched the brake (the brake light), which made the ECM drop ~0.55 s later. This
does the same with a Cancel press, hands-free. It is skipped for a stop where the brake light is already on, so one drive
can compare a light touch with the hands-free Cancel. Hands-free, the brake module lets go ~40 ms after the ECM drops
ACC and the car creeps (route 69: TAKE CONTROL ~1 s after the latch) - keep a foot on the brake. Read at ~1 Hz
(CarControllerParams.C1_OP_EARLY_CANCEL_FLAG), takes effect without a restart."""

import os

from opendbc.car.volvo.values import CAR, CarControllerParams, VolvoSafetyFlags
from openpilot.starpilot.ui.feature_settings_state import FeatureRow
from openpilot.starpilot.vehicle_selection import read_selection

KEY = 'VolvoC1EarlyCancel'
LABEL = 'Early ECM Cancel after the hold (test)'
DESCRIPTION = ("Test (v40aeb0). 0.3 s after OP's own stop latches the brake hold, OP presses Cancel so the ECM hands ACC " +
               "back before the camera times out - the aim is Set working again without an ignition cycle. Skipped if " +
               "your brake light is already on. The brake hold lets go right after: keep your foot on the brake.")
FLAG = CarControllerParams.C1_OP_EARLY_CANCEL_FLAG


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
