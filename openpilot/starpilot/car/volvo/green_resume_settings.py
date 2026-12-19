"""Parked preference for the Volvo V40 green-light virtual Resume (OFF by default): once openpilot's planner has released its
stop for 0.25 s with no lead at all and nothing blocking (the pull-away shadow's planner_would_go), controlsd asks for a Resume.
With the pull-away (178) the car side sends it in the window's PREP only; with hands-off stop and go (114) in OP's own hold,
once the ECM has held 1 s (CarControllerParams.C1_TKO_ECM_HOLD_MIN_FRAMES), and the takeover's launch moves the car.

Its own flag file (CarControllerParams.C1_GREEN_RESUME_FLAG), separate from Resume Assist's. A sub-toggle of either mode:
On needs the pull-away or hands-off stop and go on, and the car parked (handoff 0.46). Off always."""

import os

from opendbc.car.volvo.values import CarControllerParams
from openpilot.starpilot.car.volvo import op_pullaway_settings, takeover_settings
from openpilot.starpilot.ui.feature_settings_state import FeatureRow

KEY = 'VolvoC1GreenResume'
LABEL = 'Green-light Resume (alpha)'
DESCRIPTION = ("Stopped with no car ahead, when openpilot sees the light turn green it presses Resume for you and the car " +
               "pulls away. Never at stop signs. Keep watching the road and be ready to brake. " +
               "Needs 'Hands-off stop and go' or 'Pull-away with no car ahead' on.")
FLAG = CarControllerParams.C1_GREEN_RESUME_FLAG
NEEDS = "Turn on 'Hands-off stop and go' or 'Pull-away with no car ahead' first"


def enabled(path: str = FLAG) -> bool:
  try:
    return os.path.isfile(path)
  except OSError:
    return False


def mode_on() -> bool:
  """A mode the green light's Resume works in: the takeover (114) or the pull-away (178)."""
  return takeover_settings.enabled() or op_pullaway_settings.enabled()


def capability(owner):
  return op_pullaway_settings.capability(owner)


def row(owner, parked: bool, cap) -> FeatureRow:
  on = enabled()
  mode = mode_on()
  allowed = on or (parked and mode and owner.authority('parked_preferences'))
  reason = DESCRIPTION if allowed else NEEDS if not mode else 'Can be turned on only while parked'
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
  if turning_on and (not owner.authority('parked_preferences') or not mode_on()):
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
