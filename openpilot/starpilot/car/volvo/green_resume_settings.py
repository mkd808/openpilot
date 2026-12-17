"""Parked preference for the Volvo V40 green-light virtual Resume (OFF by default): in a stock hold with the pull-away window
in PREP, once openpilot's planner has released its stop for 0.25 s with no lead at all and nothing blocking (the pull-away
shadow's planner_would_go), controlsd asks for Resume Assist's Resume burst and the car side sends it in PREP only.

Its own flag file (CarControllerParams.C1_GREEN_RESUME_FLAG), separate from Resume Assist's. A sub-toggle of the pull-away
(PREP is its window): On needs the pull-away on and the car parked. Off always."""

import os

from opendbc.car.volvo.values import CarControllerParams
from openpilot.starpilot.car.volvo import op_pullaway_settings
from openpilot.starpilot.ui.feature_settings_state import FeatureRow

KEY = 'VolvoC1GreenResume'
LABEL = 'Green-light Resume (alpha)'
DESCRIPTION = ("In a stock ACC hold with no car ahead, when openpilot sees the light turn green it presses Resume for you and " +
               "the pull-away moves the car. Never at stop signs. Keep watching the road and be ready to brake. " +
               "Needs 'Pull-away with no car ahead' on.")
FLAG = CarControllerParams.C1_GREEN_RESUME_FLAG


def enabled(path: str = FLAG) -> bool:
  try:
    return os.path.isfile(path)
  except OSError:
    return False


def capability(owner):
  return op_pullaway_settings.capability(owner)


def row(owner, parked: bool, cap) -> FeatureRow:
  on = enabled()
  pullaway = op_pullaway_settings.enabled()
  allowed = on or (parked and pullaway and owner.authority('parked_preferences'))
  reason = (DESCRIPTION if allowed else "Turn on 'Pull-away with no car ahead' first" if not pullaway else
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
  if turning_on and (not owner.authority('parked_preferences') or not op_pullaway_settings.enabled()):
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
