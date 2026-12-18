"""Parked preference for the Volvo V40 pull-away (v40_pullaway_spec.md, routes 79/7a): from a stock ACC hold with no car
ahead your Resume releases the brake hold; OP then pulls away while it shows the camera the ECM's driver override, until the
camera clears its own stopping bit at ~4.2 km/h and drives on to the set speed itself.

Read at car start (interface.py sets the panda's C1_PULLAWAY flag), so it takes effect next drive. The stage is fixed
(CarControllerParams.C1_PA_STAGE); the old bench stage file and P2/P3 toggles are retired (C1_RETIRED_FLAGS)."""

import os

from opendbc.car.volvo.values import CAR, CarControllerParams, VolvoSafetyFlags
from openpilot.starpilot.ui.feature_settings_state import FeatureRow
from openpilot.starpilot.vehicle_selection import read_selection

KEY = 'VolvoC1PullAway'
LABEL = 'Pull-away with no car ahead'
DESCRIPTION = ("In a stock ACC hold with no car ahead, press Resume and the car pulls away: OP releases the brake hold and "
               "eases off, and at about 4 km/h stock ACC takes over and accelerates to your set speed. With a car ahead "
               "stock ACC does it as before. Takes effect next drive. Always be ready to brake.")
FLAG = CarControllerParams.C1_OP_PULLAWAY_FLAG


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


def _takeover_on() -> bool:
  # the hands-off takeover (takeover_settings, param 114) excludes the pull-away (volvo_c1.h never runs both)
  return enabled(CarControllerParams.C1_OP_TAKEOVER_FLAG)


def row(owner, parked: bool, cap) -> FeatureRow:
  on = enabled()
  # Off is always allowed; On only while parked and with the takeover off
  allowed = on or (parked and owner.authority('parked_preferences') and not _takeover_on())
  reason = (DESCRIPTION if allowed else 'Turn Hands-off stop and go off first' if _takeover_on() else
            'Can be turned on only while parked')
  return FeatureRow(KEY, LABEL, 'On' if on else 'Off', b'1' if on else b'0', ('Off', 'On'), available=allowed,
                    default_value='Off', capability=cap, reason=reason)


def apply(owner, request, path: str = FLAG) -> bool:
  if not request.confirmation or request.value not in ('Off', 'On') or request.dependencies:
    return False
  turning_on = request.value == 'On'
  if (request.capability is None or request.capability != capability(owner) or
      request.vehicle_fingerprint != owner.vehicle_fingerprint() or
      request.expected not in (None, b'0', b'1') or (request.expected is not None and request.expected != (b'1' if enabled(path) else b'0'))):
    return False
  if turning_on and (not owner.authority('parked_preferences') or _takeover_on()):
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
