"""Parked preference for Volvo V40 stage B: OP brakes harder than stock ACC (test).

While stock ACC (the camera) brakes, OP may deepen its request, never lessen it (volvo_c1.h; routes 0000003e/37: the
camera's gentle braking for a stopped car locked OP's firmer braking out). Backed by the flag file the car controller
checks about once a second (CarControllerParams.C1_OP_DEEPEN_FLAG), so it
takes effect without a restart. Shown only when the car runs with the C1_BRAKE_TEST safety flag (alpha longitudinal on
a branch whose panda allows OP's own braking). Turning it on needs the car parked; turning it off works any time."""

import os

from opendbc.car.volvo.values import CAR, CarControllerParams, VolvoSafetyFlags
from openpilot.starpilot.ui.feature_settings_state import FeatureRow
from openpilot.starpilot.vehicle_selection import read_selection

KEY = 'VolvoC1OpDeepen'
LABEL = 'OP brakes harder than ACC (test)'
DESCRIPTION = ("Test. While stock ACC brakes for a car ahead, a stopped car or a stop, OP may brake harder than ACC when " +
               "it needs to (up to about -2 m/s^2), never softer. Needs OP Braking or OP Braking for stops. " +
               "Always be ready to brake.")
FLAG = CarControllerParams.C1_OP_DEEPEN_FLAG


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
