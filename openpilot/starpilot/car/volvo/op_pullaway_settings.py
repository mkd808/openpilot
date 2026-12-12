"""Parked preference for the Volvo V40 pull-away test (v40_pullaway_spec.md): from a stock ACC hold with no car ahead, OP
clears the camera's stopping bit so the driver's Resume releases the brake hold, then (from bench stage P2) ramps a small
drive request up to the stage's speed cap.

Read at car start (interface.py sets the panda's C1_PULLAWAY flag), so it takes effect next drive. Never together with the
takeover (the panda refuses both). The bench stage is the speed cap in CarControllerParams.C1_OP_PULLAWAY_STAGE_FLAG (0 = P1,
release only; 5 = P2; 15 = P3; 32 = P4). Turning this on always resets it to P1. The P2/P3 stage toggles
(op_pullaway_p2_settings, op_pullaway_p3_settings) win over the file."""

import os

from opendbc.car.volvo.values import CAR, CarControllerParams, VolvoSafetyFlags
from openpilot.starpilot.car.volvo import op_takeover_settings
from openpilot.starpilot.ui.feature_settings_state import FeatureRow
from openpilot.starpilot.vehicle_selection import read_selection

KEY = 'VolvoC1PullAway'
LABEL = 'Pull-away from a hold (test)'
DESCRIPTION = ("Test. In a stock ACC hold with no car ahead, OP lets your Resume press release the brake hold. Stage P1 (the "
               "default) only releases it: brake as soon as the car creeps. Later stages let OP accelerate gently up to the "
               "stage's speed. Takes effect next drive. Quiet spot only, foot over the brake.")
FLAG = CarControllerParams.C1_OP_PULLAWAY_FLAG
STAGE = CarControllerParams.C1_OP_PULLAWAY_STAGE_FLAG
assert STAGE == FLAG + '_kph'  # apply() writes the stage next to the flag it is given
STAGE_NAMES = {0: 'P1: release only', 5: 'P2: up to 5 km/h', 15: 'P3: up to 15 km/h', 32: 'P4: up to 32 km/h'}


def enabled(path: str = FLAG) -> bool:
  try:
    return os.path.isfile(path)
  except OSError:
    return False


def stage(path: str = STAGE) -> int:
  """The bench stage's speed cap, as the controller reads it: missing or unknown is P1 (0)."""
  try:
    with open(path) as f:
      text = f.read().strip()
  except OSError:
    return 0
  value = int(text) if text.isdigit() else 0
  return value if value in CarControllerParams.C1_PA_STAGES else 0


def effective_stage(path: str = STAGE, p2: str = CarControllerParams.C1_OP_PULLAWAY_P2_FLAG,
                    p3: str = CarControllerParams.C1_OP_PULLAWAY_P3_FLAG) -> int:
  """The stage the controller uses: the P3 toggle, else the P2 toggle, else the stage file (CarController._c1_pullaway_flag)."""
  return 15 if enabled(p3) else 5 if enabled(p2) else stage(path)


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
  takeover = op_takeover_settings.enabled()
  # Off is always allowed; On only while parked and without the takeover
  allowed = on or (parked and owner.authority('parked_preferences') and not takeover)
  reason = (f"{DESCRIPTION} Stage: {STAGE_NAMES[effective_stage()]}." if allowed else
            'Turn off the ACC takeover first' if takeover else 'Can be turned on only while parked')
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
  if turning_on and (not owner.authority('parked_preferences') or op_takeover_settings.enabled()):
    return False
  try:
    if turning_on:
      with open(path + '_kph', 'w') as f:
        f.write('0')  # every test series starts at P1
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
