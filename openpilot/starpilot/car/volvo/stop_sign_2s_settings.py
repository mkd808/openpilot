"""Parked preference for the Volvo V40 stop-sign 2 s auto-resume, SHADOW ONLY (controls/lib/volvo_stop_sign_shadow.py): at a
stop sign, once the stock hold has latched and the pull-away window has armed, controlsd logs whether a Resume would go 2 s
later and what would block it (cross traffic, a camera target, the camera's brake flag, the driver). Nothing is sent: the
actuation is a separate flag (CarControllerParams.C1_SS2S_ACTUATE_FLAG) after ~20 stop signs pass the video review.

A sub-toggle of the pull-away (it only ever arms on its window): On needs the pull-away on and the car parked. Off always."""

import os

from opendbc.car.volvo.values import CarControllerParams
from openpilot.starpilot.car.volvo import op_pullaway_settings
from openpilot.starpilot.ui.feature_settings_state import FeatureRow

KEY = 'VolvoC1StopSign2sShadow'
LABEL = 'Stop-sign 2 s auto-resume (shadow, logs only)'
DESCRIPTION = ("At a stop sign, after the hold latches, logs whether the car would pull away on its own 2 s later and what " +
               "would stop it (cross traffic, the camera, your feet or attention). Logs only: nothing is sent to the car. " +
               "Needs 'Pull-away with no car ahead' on.")
FLAG = CarControllerParams.C1_SS2S_FLAG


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
