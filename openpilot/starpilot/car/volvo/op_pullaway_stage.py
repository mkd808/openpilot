"""Shared row/apply logic for the pull-away stage toggles (op_pullaway_p2_settings, op_pullaway_p3_settings): a parked-only
flag file each, read by the car controller every ~1 s and latched when a window opens, so a stage can be changed while parked
during the drive. P3 wins over P2; either wins over the stage file (CarControllerParams.C1_OP_PULLAWAY_P2_FLAG)."""

import os

from openpilot.starpilot.car.volvo import op_pullaway_settings
from openpilot.starpilot.ui.feature_settings_state import FeatureRow

capability = op_pullaway_settings.capability


def enabled(path: str) -> bool:
  try:
    return os.path.isfile(path)
  except OSError:
    return False


def row(owner, parked: bool, cap, *, key: str, label: str, description: str, on: bool) -> FeatureRow:
  # Off is always allowed; On only while parked
  allowed = on or (parked and owner.authority('parked_preferences'))
  reason = (f"{description} Pull-away test: {'On' if op_pullaway_settings.enabled() else 'Off'}." if allowed else
            'Can be turned on only while parked')
  return FeatureRow(key, label, 'On' if on else 'Off', b'1' if on else b'0', ('Off', 'On'), available=allowed,
                    default_value='Off', capability=cap, reason=reason)


def apply(owner, request, path: str) -> bool:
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
