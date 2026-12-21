from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from opendbc.car.volvo.values import CarControllerParams
from openpilot.starpilot.car.volvo import op_stop_braking_settings as sb, prefill_b5_settings as pf, vehicle_settings
from openpilot.starpilot.car.volvo.tests.test_op_stop_braking_settings import Owner, v40_params
from openpilot.starpilot.ui.vehicle_bool import VEHICLE_BOOL_KEYS, confirmation_question


@dataclass
class Request:
  value: str
  capability: object
  vehicle_fingerprint: str
  expected: bytes | None = None
  confirmation: bool = True
  dependencies: tuple = ()
  key: str = pf.KEY


@pytest.fixture
def flag(monkeypatch, tmp_path):
  monkeypatch.setattr(sb, 'read_selection', lambda params: SimpleNamespace(readable=True, valid=True, raw=b'v40'))
  path = tmp_path / 'volvo_c1_prefill_b5'
  monkeypatch.setattr(pf.enabled, '__defaults__', (str(path),))
  monkeypatch.setattr(pf.apply, '__defaults__', (str(path),))
  return path


def turn(o, value, expected=None):
  return pf.apply(o, Request(value, pf.capability(o), o.vehicle_fingerprint(), expected))


def test_the_car_sides_flag_file_and_registered():
  assert pf.FLAG == CarControllerParams.C1_PREFILL_B5_FLAG == "/data/volvo_c1_prefill_b5"
  assert pf.KEY in vehicle_settings.KEYS and pf.KEY in VEHICLE_BOOL_KEYS
  assert pf.LABEL == 'Byte-5 Pre-Fill (test)'
  assert 'closed lot' in confirmation_question(SimpleNamespace(key=pf.KEY, value='On')).lower()
  assert confirmation_question(SimpleNamespace(key=pf.KEY, value='Off'))


def test_row_follows_the_file(flag):
  o = Owner(v40_params(alpha=True))
  row = pf.row(o, True, pf.capability(o))
  assert row.value == 'Off' and row.available and row.default_value == 'Off'
  flag.touch()
  assert pf.row(o, False, pf.capability(o)).value == 'On'


def test_on_creates_and_off_removes_the_file(flag):
  o = Owner(v40_params(alpha=True))
  assert turn(o, 'On', b'0') and flag.exists()
  assert turn(o, 'Off', b'1') and not flag.exists()
  assert turn(o, 'Off') and not flag.exists()  # already off


def test_on_only_parked_off_always(flag):
  driving = Owner(v40_params(alpha=True), parked=False)
  assert not pf.row(driving, False, pf.capability(driving)).available
  assert not turn(driving, 'On') and not flag.exists()
  flag.touch()
  assert pf.row(driving, False, pf.capability(driving)).available
  assert turn(driving, 'Off', b'1') and not flag.exists()


def test_stale_expected_value_refused(flag):
  o = Owner(v40_params(alpha=True))
  flag.touch()
  assert not turn(o, 'Off', b'0') and flag.exists()


def test_hidden_without_op_long():
  o = Owner(v40_params(alpha=False))
  assert pf.capability(o) is None
