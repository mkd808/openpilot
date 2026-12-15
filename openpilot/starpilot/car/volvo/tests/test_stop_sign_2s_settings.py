from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from opendbc.car.volvo.values import CarControllerParams
from openpilot.starpilot.car.volvo import op_pullaway_settings as pa, stop_sign_2s_settings as ss
from openpilot.starpilot.car.volvo.tests.test_op_pullaway_settings import Owner, v40_params
from openpilot.starpilot.ui.vehicle_bool import VEHICLE_BOOL_KEYS, confirmation_question


@dataclass
class Request:
  value: str
  capability: object
  vehicle_fingerprint: str
  expected: bytes | None = None
  confirmation: bool = True
  dependencies: tuple = ()
  key: str = ss.KEY


@pytest.fixture
def files(monkeypatch, tmp_path):
  monkeypatch.setattr(pa, 'read_selection', lambda params: SimpleNamespace(readable=True, valid=True, raw=b'v40'))
  pullaway, flag = tmp_path / 'volvo_c1_pullaway', tmp_path / 'volvo_c1_ss2s'
  monkeypatch.setattr(pa.enabled, '__defaults__', (str(pullaway),))
  monkeypatch.setattr(ss.enabled, '__defaults__', (str(flag),))
  monkeypatch.setattr(ss.apply, '__defaults__', (str(flag),))
  return SimpleNamespace(pullaway=pullaway, flag=flag)


def turn(o, value, expected=None):
  return ss.apply(o, Request(value, ss.capability(o), o.vehicle_fingerprint(), expected))


def test_its_own_flag_file_and_never_the_actuation_flag():
  assert ss.FLAG == CarControllerParams.C1_SS2S_FLAG != CarControllerParams.C1_SS2S_ACTUATE_FLAG
  assert ss.KEY in VEHICLE_BOOL_KEYS and 'logs only' in ss.LABEL
  assert 'Nothing is sent' in confirmation_question(SimpleNamespace(key=ss.KEY, value='On'))


def test_a_sub_toggle_of_the_pull_away(files):
  o = Owner(v40_params(alpha=True))
  row = ss.row(o, True, ss.capability(o))
  assert not row.available and 'Pull-away' in row.reason  # needs the pull-away first
  assert not turn(o, 'On') and not files.flag.exists()
  files.pullaway.touch()
  assert ss.row(o, True, ss.capability(o)).available
  assert turn(o, 'On', b'0') and files.flag.exists()
  files.pullaway.unlink()
  assert ss.row(o, True, ss.capability(o)).available  # Off stays reachable after the pull-away goes off
  assert turn(o, 'Off', b'1') and not files.flag.exists()


def test_on_only_while_parked_off_any_time(files):
  files.pullaway.touch()
  assert not turn(Owner(v40_params(alpha=True), parked=False), 'On')
  assert turn(Owner(v40_params(alpha=True)), 'On')
  assert turn(Owner(v40_params(alpha=True), parked=False), 'Off') and not files.flag.exists()


def test_no_row_without_alpha_long():
  assert ss.capability(Owner(v40_params(alpha=False))) is None
