"""Parked preference for the Volvo V40 hands-off stop-and-go takeover (branch c1v40noaeb, param 114): at OP's own stop
approach below 25 km/h OP cancels the forward camera's ACC (so its FSM auto-brake is OFF from there), stops and holds the car
itself, drives off on Resume Assist's or the green light's request, and re-engages the camera above ~33 km/h. City Safety
(the CVM, 4-50 km/h) is a separate module and stays on.

Read at car start (interface.py sets the panda's C1_TAKEOVER flag), so it takes effect next drive. Never together with the
pull-away (param 178): each refuses to turn on while the other is on, and interface.py lets the takeover win."""

import os

from opendbc.car.volvo.values import CAR, CarControllerParams, VolvoSafetyFlags
from openpilot.starpilot.car.volvo import op_pullaway_settings
from openpilot.starpilot.ui.feature_settings_state import FeatureRow
from openpilot.starpilot.vehicle_selection import read_selection

KEY = 'VolvoC1Takeover'
LABEL = 'Hands-off stop and go (AEB off at stops)'
DESCRIPTION = ("At stops with no car ahead OP stops and holds the car itself and drives off when the car ahead leaves or " +
               "the light turns green. Below 25 km/h approaching OP's stop the camera's automatic braking is OFF until " +
               "ACC re-engages above about 33 km/h; City Safety stays on. Off while Pull-away is on. Takes effect next " +
               "drive. Always be ready to brake.")
FLAG = CarControllerParams.C1_OP_TAKEOVER_FLAG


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
  # Off is always allowed; On only while parked and with the pull-away off
  allowed = on or (parked and owner.authority('parked_preferences') and not op_pullaway_settings.enabled())
  reason = (DESCRIPTION if allowed else 'Turn Pull-away off first' if op_pullaway_settings.enabled() else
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
  if turning_on and (not owner.authority('parked_preferences') or op_pullaway_settings.enabled()):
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
