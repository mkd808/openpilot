"""Parked preference for Volvo V40 takeover PoC: the camera held in standby the whole drive (AEB OFF).

leomonde's V60 method (the user accepted the trade; stock AEB still works when OP is off, like OP long on Honda/Acura).
The camera faults on a standstill it didn't command while ACC is active, so OP keeps the camera in standby for the whole
drive and owns ACC. City Safety / AEB lives in that camera, so it is OFF whenever OP long is engaged. Read at car start
(interface.py sets the panda param), so it takes effect on the next drive; CarControllerParams.C1_OP_TAKEOVER_FLAG.
Proof of concept: test in an empty car park first, foot ready; disengage with the brake or gas."""

import os

from opendbc.car.volvo.values import CAR, CarControllerParams, VolvoSafetyFlags
from openpilot.starpilot.ui.feature_settings_state import FeatureRow
from openpilot.starpilot.vehicle_selection import read_selection

KEY = 'VolvoC1Takeover'
LABEL = 'ACC takeover at stops — AEB off <25 (PoC)'
DESCRIPTION = ("PoC (eucd_p3). Approaching a stop below 25 km/h, OP takes stock ACC into standby to stop and hold the " +
               "car; it re-engages above 25. City Safety / AEB is off only during that low-speed stop (on at normal " +
               "speeds, and whenever OP is off). Press the gas to go. Takes effect next drive. Always be ready to brake.")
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
