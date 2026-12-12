"""Parked preference for Volvo V40 ACC takeover (v40aeb0 latch test): the camera held in standby the whole drive (AEB OFF).

The hard wall at a no-lead stop is that a camera-active full stop latches but the camera then faults, while takeover
(camera in standby) avoids the fault but has not latched. This toggle runs the takeover so the branch's latchtest
instrumentation can record whether the brake module reaches BrakeStatus 5 and whether BrakeHold latches. OP keeps the
camera in standby for the WHOLE drive and owns ACC; City Safety / AEB lives in that camera, so it is OFF the entire
drive while this is on. Read at car start (interface.py sets the panda param), so it takes effect next drive;
CarControllerParams.C1_OP_TAKEOVER_FLAG. Test only in a quiet spot with no car ahead, foot ready; disengage with the
brake or gas."""

import os

from opendbc.car.volvo.values import CAR, CarControllerParams, VolvoSafetyFlags
from openpilot.starpilot.ui.feature_settings_state import FeatureRow
from openpilot.starpilot.vehicle_selection import read_selection

KEY = 'VolvoC1Takeover'
LABEL = 'ACC takeover — AEB OFF (test)'
DESCRIPTION = ("Test (v40aeb0). OP holds stock ACC's camera in standby for the WHOLE drive and owns ACC, so it can try " +
               "to stop and hold at a stop with no car ahead. City Safety / Automatic Emergency Braking is OFF the " +
               "entire drive while this is on. Press the gas to go. Takes effect next drive. Test only in a quiet spot, " +
               "foot ready to brake.")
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


def pullaway_enabled() -> bool:
  # the pull-away test (op_pullaway_settings) excludes the takeover: the panda refuses both together
  from openpilot.starpilot.car.volvo import op_pullaway_settings  # it imports this module
  return op_pullaway_settings.enabled()


def row(owner, parked: bool, cap) -> FeatureRow:
  on = enabled()
  pullaway = pullaway_enabled()
  # Off is always allowed; On only while parked and without the pull-away test
  allowed = on or (parked and owner.authority('parked_preferences') and not pullaway)
  return FeatureRow(KEY, LABEL, 'On' if on else 'Off', b'1' if on else b'0', ('Off', 'On'), available=allowed,
                    default_value='Off', capability=cap,
                    reason=DESCRIPTION if allowed else 'Turn off the pull-away test first' if pullaway else
                    'Can be turned on only while parked')


def apply(owner, request, path: str = FLAG) -> bool:
  if not request.confirmation or request.value not in ('Off', 'On') or request.dependencies:
    return False
  turning_on = request.value == 'On'
  if (request.capability is None or request.capability != capability(owner) or
      request.vehicle_fingerprint != owner.vehicle_fingerprint() or
      request.expected not in (None, b'0', b'1') or (request.expected is not None and request.expected != (b'1' if enabled(path) else b'0'))):
    return False
  if turning_on and (not owner.authority('parked_preferences') or pullaway_enabled()):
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
