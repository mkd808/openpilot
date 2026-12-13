"""Parked preference for Volvo V40 OP stops: one switch for what were four test toggles, so they are only ever on or off
together.

- OP full stop (CarControllerParams.C1_OP_FULLSTOP_FLAG): at a stop with no car ahead OP stops the car at the line and the
  brake module holds it, instead of handing over at walking pace.
- OP full stop HOLD (C1_OP_FULLSTOP_HOLD_FLAG): the camera (collision warning / auto-brake) stays active on the approach,
  only its standstill self-fault is bridged.
- Early ECM Cancel (C1_OP_EARLY_CANCEL_FLAG): 0.3 s after the hold latches OP presses Cancel so Set works again without an
  ignition cycle. Never off while the HOLD is on: the car controller arms it with the HOLD's file too.
- OP brakes harder than ACC (C1_OP_DEEPEN_FLAG): while the camera brakes, OP may deepen its request, never lessen it.

The car controller reads the files about once a second, so it takes effect without a restart. Needs OP Braking for stops
(op_stop_braking_settings) for the stops themselves. On reads as all four files present; a partial set from the old toggles
reads as Off, and either change writes all four."""

import os

from opendbc.car.volvo.values import CAR, CarControllerParams, VolvoSafetyFlags
from openpilot.starpilot.ui.feature_settings_state import FeatureRow
from openpilot.starpilot.vehicle_selection import read_selection

KEY = 'VolvoC1OpStops'
LABEL = 'OP stops and holds at a stop'
DESCRIPTION = ("At a stop with no car ahead OP stops the car at the line and holds it, with stock ACC's collision warning "
               "and City Safety on. Right after the hold OP presses Cancel so ACC can be set again; the hold then lets go, "
               "so keep your foot on the brake. While stock ACC brakes, OP may also brake harder, never softer. Needs OP "
               "Braking for stops. Always be ready to brake.")
FLAGS = (CarControllerParams.C1_OP_FULLSTOP_FLAG, CarControllerParams.C1_OP_FULLSTOP_HOLD_FLAG,
         CarControllerParams.C1_OP_EARLY_CANCEL_FLAG, CarControllerParams.C1_OP_DEEPEN_FLAG)


def present(paths=FLAGS) -> int:
  n = 0
  for path in paths:
    try:
      n += os.path.isfile(path)
    except OSError:
      pass
  return n


def enabled(paths=FLAGS) -> bool:
  return present(paths) == len(paths)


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
  partial = 0 < present() < len(FLAGS)
  reason = (DESCRIPTION + (" Partly on from the old test switches: turn it On or Off to set all of it." if partial else "")
            if allowed else 'Can be turned on only while parked')
  return FeatureRow(KEY, LABEL, 'On' if on else 'Off', b'1' if on else b'0', ('Off', 'On'), available=allowed,
                    default_value='Off', capability=cap, reason=reason)


def apply(owner, request, paths=FLAGS) -> bool:
  if not request.confirmation or request.value not in ('Off', 'On') or request.dependencies:
    return False
  turning_on = request.value == 'On'
  if (request.capability is None or request.capability != capability(owner) or
      request.vehicle_fingerprint != owner.vehicle_fingerprint() or
      request.expected not in (None, b'0', b'1') or (request.expected is not None and request.expected != (b'1' if enabled(paths) else b'0'))):
    return False
  if turning_on and not owner.authority('parked_preferences'):
    return False
  # the HOLD's file goes last on and first off, so it is never there without the early Cancel's
  order = sorted(paths, key=lambda p: p == CarControllerParams.C1_OP_FULLSTOP_HOLD_FLAG, reverse=not turning_on)
  try:
    for path in order:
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
  return present(paths) == (len(paths) if turning_on else 0)
