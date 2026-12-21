"""Parked preference for the Volvo V40 byte 5 pre-fill test (handoff 0.59): in OP's own stop the car side counts 0x280 byte 5
down to 2 km/h over the ~1 s before its hydraulic brake flag, as the stock camera does, to see whether the brake module then
builds pressure as fast as for the camera (0.3-0.5 s instead of OP's 1-3.8 s). Every OP stop logs the flag -> BrakePress0 lag
either way (carlog volvo_c1_prefill_b5 lag), so the closed-lot A/B is this switch.

Its flag file (CarControllerParams.C1_PREFILL_B5_FLAG) is read by the car side once a second: it takes effect within ~1 s,
no reboot. volvo_c1.h's allowance for it is always in the firmware; the file only makes OP use it. On only while parked,
Off always."""

import os

from opendbc.car.volvo.values import CarControllerParams
from openpilot.starpilot.car.volvo import op_stop_braking_settings
from openpilot.starpilot.ui.feature_settings_state import FeatureRow

KEY = 'VolvoC1PrefillB5'
LABEL = 'Byte-5 Pre-Fill (test)'
DESCRIPTION = ("Closed-lot test: in openpilot's own stops the brake request is primed the way the stock camera does it, " +
               "to make the brakes bite sooner. Each stop logs how long the brakes took either way. Takes effect within " +
               "a second, no reboot. Turn it off at once if braking feels harsh or unexpected.")
FLAG = CarControllerParams.C1_PREFILL_B5_FLAG


def enabled(path: str = FLAG) -> bool:
  try:
    return os.path.isfile(path)
  except OSError:
    return False


def capability(owner):
  return op_stop_braking_settings.capability(owner)


def row(owner, parked: bool, cap) -> FeatureRow:
  on = enabled()
  # Off is always allowed; On only while parked
  allowed = on or (parked and owner.authority('parked_preferences'))
  reason = DESCRIPTION if allowed else 'Can be turned on only while parked'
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
