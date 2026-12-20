"""Parked preference for the Volvo V40 Auto Brake Hold (OFF by default): stopped in D with ACC on (standby) and the foot on the
brake, OP presses Set for the driver once per stop so the car's own brake hold latches, as the driver's own Set at 0 km/h with
the brake on does. Leaving the hold is the car's: the gas, or a tap of the brake. It comes back only after the car has moved
above 1.5 km/h, so tapping the brake out of it never latches it again at the same stop (handoff 0.48).

Its own flag file (CarControllerParams.C1_AUTO_HOLD_FLAG). volvo_c1.h allows the Set only with the brake test permission, so
On needs hands-off stop and go (114) or the pull-away (178) on, and the car parked. Off always."""

import os

from opendbc.car.volvo.values import CarControllerParams
from openpilot.starpilot.car.volvo import op_pullaway_settings, takeover_settings
from openpilot.starpilot.ui.feature_settings_state import FeatureRow

KEY = 'VolvoC1AutoHold'
LABEL = 'Auto Brake Hold (alpha)'
DESCRIPTION = ("Stop in D with ACC on and keep your foot on the brake: openpilot presses Set for you and the car's brake hold " +
               "holds you. Press the gas, or tap the brake, to leave it; it comes back at the next stop. " +
               "Needs 'Hands-off stop and go' or 'Pull-away with no car ahead' on.")
FLAG = CarControllerParams.C1_AUTO_HOLD_FLAG
NEEDS = "Turn on 'Hands-off stop and go' or 'Pull-away with no car ahead' first"


def enabled(path: str = FLAG) -> bool:
  try:
    return os.path.isfile(path)
  except OSError:
    return False


def mode_on() -> bool:
  """A mode with the panda's brake test permission: the takeover (114) or the pull-away (178)."""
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
