"""Volvo V40 "Signal Setback (m)" slider on the vehicle settings page: how far before a mapped traffic-light node OP aims to
stop (volvo_stop_braking.signal_stop_decel). A live tuning slider for the testing branch, 0.0 m - 10.0 m in 0.5 m steps,
default 6.0 m.

It is NOT an On/Off preference, so it is registered as a SLIDER (not in vehicle_settings.KEYS / VEHICLE_BOOL_KEYS): a numeric
FeatureRow stepped like the Stop Distance Adjustment slider, applied straight through without a per-step confirmation dialog.

Its value lives in a plain-text float on the device (SETBACK_PATH, shared with volvo_stop_braking), NOT a C++-registered Params
key, so the slider needs no on-car binary rebuild. The controls side reads the same file and clamps it to [0.0, 10.0], falling
back to 6.0 m when unset, so leaving the slider alone keeps the validated default behavior."""

import math

from opendbc.car.volvo.values import CAR
from openpilot.starpilot.ui.feature_settings_state import FeatureRow
from openpilot.starpilot.vehicle_selection import read_selection

KEY = 'VolvoC1SignalSetback'
LABEL = 'Signal Setback (m)'
DESCRIPTION = "Stop distance before mapped traffic-light node (default 6.0 m)"
STEP_M = 0.5
# Source of truth for the path / bounds / default is volvo_stop_braking (controls side); imported lazily so the UI module
# does not pull selfdrive.controls (numpy) at import time.
CONFIRMS = False  # a slider, applied without a confirmation dialog


def _spec():
  from openpilot.selfdrive.controls.lib.volvo_stop_braking import (SETBACK_PATH, SETBACK_MIN_M, SETBACK_MAX_M,
                                                                   SIGNAL_SETBACK_M, clamp_setback)
  return SETBACK_PATH, SETBACK_MIN_M, SETBACK_MAX_M, SIGNAL_SETBACK_M, clamp_setback


def read_raw(path: str) -> bytes | None:
  """The slider file's raw bytes (for optimistic-concurrency expected), or None when unset / unreadable."""
  try:
    with open(path, 'rb') as f:
      return f.read()
  except OSError:
    return None


def display_value(path: str, default: float, clamp) -> str:
  """The current setback as a one-decimal string ("6.0"), defaulting cleanly when unset / malformed."""
  raw = read_raw(path)
  if raw is None:
    return f"{default:.1f}"
  try:
    return f"{clamp(float(raw.decode().strip())):.1f}"
  except (ValueError, TypeError, UnicodeDecodeError):
    return f"{default:.1f}"


def capability(owner):
  """The V40 with Alpha Longitudinal (which is what runs the signal stop the setback tunes)."""
  cp = owner.vehicle_params()
  if cp is None or cp.brand != 'volvo' or cp.carFingerprint != CAR.VOLVO_V40 or not cp.openpilotLongitudinalControl:
    return None
  selection = read_selection(owner.params)
  return (str(cp.carFingerprint), str(cp.brand), selection.raw) if selection.readable and selection.valid else None


def row(owner, parked: bool, cap) -> FeatureRow:
  path, low, high, default, clamp = _spec()
  allowed = owner.authority('parked_preferences')  # car-agnostic "parked + settings" gate ('vehicle' is Toyota-only)
  return FeatureRow(KEY, LABEL, display_value(path, default, clamp), read_raw(path),
                    step=STEP_M, minimum=low, maximum=high, unit='m',
                    available=allowed, default_value=f"{default:.1f}", capability=cap,
                    vehicle_fingerprint=owner.vehicle_fingerprint(),
                    reason=DESCRIPTION if allowed else 'Can be changed only while parked')


def apply(owner, request, path: str | None = None) -> bool:
  if request.key != KEY or request.dependencies:
    return False
  spec_path, low, high, _default, _clamp = _spec()
  path = spec_path if path is None else path
  if (request.capability is None or request.capability != capability(owner) or
      request.vehicle_fingerprint != owner.vehicle_fingerprint() or not owner.authority('parked_preferences')):
    return False
  if request.expected != read_raw(path):
    return False
  try:
    number = float(request.value)
  except (TypeError, ValueError):
    return False
  if not math.isfinite(number) or not low <= number <= high:
    return False
  if abs(round(number / STEP_M) * STEP_M - number) > 1e-6:  # on a 0.5 m step
    return False
  encoded = f"{number:.1f}".encode()
  try:
    with open(path, 'wb') as f:
      f.write(encoded)
  except OSError:
    return False
  return read_raw(path) == encoded
