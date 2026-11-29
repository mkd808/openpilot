"""Parked preference for the Volvo V40 brake test (brake-test branch only).

Backed by the flag file the car controller checks about once a second (CarControllerParams.C1_BRAKE_TEST_FLAG), so it
takes effect without a restart. Shown only when the car runs with the C1_BRAKE_TEST safety flag, i.e. on the brake-test
branch with alpha longitudinal. Turning it on needs the car parked; turning it off works any time."""

import os

from opendbc.car.volvo.values import CAR, CarControllerParams, VolvoSafetyFlags
from openpilot.starpilot.ui.feature_settings_state import FeatureRow
from openpilot.starpilot.vehicle_selection import read_selection

KEY = 'VolvoC1BrakeTest'
LABEL = 'Brake Test (LKA button)'
DESCRIPTION = ("Test only. With OP long active above 30 km/h and no lead, flipping the LKA button makes OP brake at " +
               "the chosen depth for up to 4 s or 15/20/25 km/h (-1.0/-1.5/-2.0). May switch stock ACC off until the " +
               "next ignition cycle.")
FLAG = CarControllerParams.C1_BRAKE_TEST_FLAG
# option -> flag file text (the depth the car controller reads, see CarControllerParams.C1_BRAKE_TEST_DEPTHS)
DEPTHS = {'-1.0': '1.0', '-1.5': '1.5', '-2.0': '2.0'}
OPTIONS = ('Off', *DEPTHS)


def selected(path: str = FLAG) -> str:
  """The option the flag file stands for; an empty file is the original -1.0 test, unreadable text is Off."""
  try:
    with open(path) as f:
      text = f.read().strip() or '1.0'
  except OSError:
    return 'Off'
  return next((option for option, depth in DEPTHS.items() if depth == text), 'Off')


def enabled(path: str = FLAG) -> bool:
  return selected(path) != 'Off'


def capability(owner):
  cp = owner.vehicle_params()
  if cp is None or cp.brand != 'volvo' or cp.carFingerprint != CAR.VOLVO_V40 or not cp.openpilotLongitudinalControl:
    return None
  if not any(cfg.safetyParam & VolvoSafetyFlags.C1_BRAKE_TEST for cfg in cp.safetyConfigs):
    return None
  selection = read_selection(owner.params)
  return (str(cp.carFingerprint), str(cp.brand), selection.raw) if selection.readable and selection.valid else None


def row(owner, parked: bool, cap) -> FeatureRow:
  value = selected()
  # Off is always allowed; a depth only while parked
  allowed = value != 'Off' or (parked and owner.authority('parked_preferences'))
  return FeatureRow(KEY, LABEL, value, value.encode(), OPTIONS, available=allowed,
                    default_value='Off', capability=cap,
                    reason=DESCRIPTION if allowed else 'Can be turned on only while parked')


def apply(owner, request, path: str = FLAG) -> bool:
  if not request.confirmation or request.value not in OPTIONS or request.dependencies:
    return False
  turning_on = request.value != 'Off'
  if (request.capability is None or request.capability != capability(owner) or
      request.vehicle_fingerprint != owner.vehicle_fingerprint() or
      (request.expected is not None and request.expected != selected(path).encode())):
    return False
  if turning_on and not owner.authority('parked_preferences'):
    return False
  try:
    if turning_on:
      with open(path, 'w') as f:
        f.write(DEPTHS[request.value])
    else:
      try:
        os.remove(path)
      except FileNotFoundError:
        pass
  except OSError:
    return False
  return selected(path) == request.value
