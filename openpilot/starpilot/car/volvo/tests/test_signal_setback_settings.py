"""The Volvo V40 "Signal Setback (m)" slider: its numeric row, its file-backed apply with clamping and step alignment, and
its registration as a slider (routed through the owner's apply dispatch, but kept out of the confirmation-dialog key set)."""
from dataclasses import dataclass

import pytest

from opendbc.car.volvo.interface import CarInterface
from opendbc.car.volvo.values import CAR
from openpilot.selfdrive.controls.lib.volvo_stop_braking import clamp_setback, SETBACK_MIN_M, SETBACK_MAX_M
from openpilot.starpilot.car.volvo import signal_setback_settings as ss, vehicle_settings
from openpilot.starpilot.ui.vehicle_bool import VEHICLE_BOOL_KEYS


def v40_params(alpha: bool):
  cp = CarInterface.get_non_essential_params(CAR.VOLVO_V40)
  return CarInterface._get_params(cp, CAR.VOLVO_V40, {0: {}, 1: {}, 2: {}}, [], alpha, False, False)


class Owner:
  def __init__(self, cp, parked=True):
    self.cp, self.parked = cp, parked
    self.params = None

  def vehicle_params(self):
    return self.cp

  def vehicle_fingerprint(self):
    return str(self.cp.carFingerprint)

  def authority(self, name):
    # the V40 is editable under the car-agnostic parked gate; 'vehicle' is Toyota-only (always False here), as on-car
    return name == 'parked_preferences' and self.parked


@dataclass
class Request:
  value: str
  capability: object
  vehicle_fingerprint: str
  expected: bytes | None = None
  confirmation: bool = False
  dependencies: tuple = ()
  key: str = ss.KEY


@pytest.fixture(autouse=True)
def tmp_setback(monkeypatch, tmp_path):
  path = str(tmp_path / 'volvo_c1_setback_m')
  monkeypatch.setattr(ss, 'read_selection', lambda params: __import__('types').SimpleNamespace(readable=True, valid=True, raw=b'v40'))
  monkeypatch.setattr(ss, '_spec', lambda: (path, SETBACK_MIN_M, SETBACK_MAX_M, 6.0, clamp_setback))
  return path


def set_to(o, value, expected=None):
  return ss.apply(o, Request(value, ss.capability(o), o.vehicle_fingerprint(), expected))


def test_registered_as_a_slider_not_a_confirmed_toggle():
  # routed through the owner's apply dispatch (APPLY_KEYS), but NOT a confirmation-dialog key (no per-step prompt)
  assert ss.KEY in vehicle_settings.SLIDER_KEYS and ss.KEY in vehicle_settings.APPLY_KEYS
  assert ss.KEY not in vehicle_settings.KEYS and ss.KEY not in VEHICLE_BOOL_KEYS
  assert ss.CONFIRMS is False


def test_row_defaults_to_six_metres_and_is_a_stepper(tmp_setback):
  o = Owner(v40_params(alpha=True))
  row = ss.row(o, True, ss.capability(o))
  assert row.available and row.value == '6.0' and row.unit == 'm'
  assert (row.minimum, row.maximum, row.step) == (0.0, 10.0, 0.5)
  assert row.default_value == '6.0' and '6.0 m' in row.reason
  assert row.source is None  # unset file


@pytest.mark.parametrize('value', ['0.0', '2.0', '6.0', '10.0'])
def test_apply_round_trips_valid_slider_values(tmp_setback, value):
  o = Owner(v40_params(alpha=True))
  assert set_to(o, value, expected=None)
  row = ss.row(o, True, ss.capability(o))
  assert row.value == value and row.source == value.encode()
  # a follow-up change must carry the now-current file bytes as expected
  assert set_to(o, '6.0', expected=value.encode())
  assert ss.row(o, True, ss.capability(o)).value == '6.0'


def test_apply_rejects_out_of_range_and_off_step(tmp_setback):
  o = Owner(v40_params(alpha=True))
  assert not set_to(o, '-0.5')  # below the floor
  assert not set_to(o, '10.5')  # above the ceiling
  assert not set_to(o, '4.3')   # not on a 0.5 m step
  assert not set_to(o, 'nan')
  assert not set_to(o, 'words')
  assert ss.row(o, True, ss.capability(o)).value == '6.0'  # nothing was written


def test_apply_rejects_stale_or_unauthorized(tmp_setback):
  o = Owner(v40_params(alpha=True))
  assert set_to(o, '3.5', expected=None)
  assert not set_to(o, '4.0', expected=None)            # stale: file is now b'3.5', not None
  assert not set_to(o, '4.0', expected=b'9.9')          # stale: wrong expected
  assert not ss.apply(o, Request('4.0', None, o.vehicle_fingerprint(), expected=b'3.5'))  # no capability
  assert not ss.apply(o, Request('4.0', ss.capability(o), 'WRONG', expected=b'3.5'))      # wrong fingerprint
  assert not set_to(Owner(v40_params(alpha=True), parked=False), '4.0', expected=b'3.5')  # not parked
  assert ss.row(o, True, ss.capability(o)).value == '3.5'  # still the first write


def test_no_capability_without_alpha_long_or_on_other_cars(tmp_setback):
  assert ss.capability(Owner(v40_params(alpha=False))) is None
  o = Owner(v40_params(alpha=True), parked=False)
  assert not ss.row(o, False, ss.capability(o)).available  # visible but not editable while driving
