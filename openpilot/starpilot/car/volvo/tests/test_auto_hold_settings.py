from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from opendbc.car.volvo.values import CarControllerParams
from openpilot.starpilot.car.volvo import auto_hold_settings as ah, op_pullaway_settings as pa, takeover_settings as tk, \
  vehicle_settings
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
  key: str = ah.KEY


@pytest.fixture
def files(monkeypatch, tmp_path):
  monkeypatch.setattr(pa, 'read_selection', lambda params: SimpleNamespace(readable=True, valid=True, raw=b'v40'))
  pullaway, flag, takeover = tmp_path / 'volvo_c1_pullaway', tmp_path / 'volvo_c1_auto_hold', tmp_path / 'volvo_c1_takeover'
  monkeypatch.setattr(pa.enabled, '__defaults__', (str(pullaway),))
  monkeypatch.setattr(tk.enabled, '__defaults__', (str(takeover),))
  monkeypatch.setattr(ah.enabled, '__defaults__', (str(flag),))
  monkeypatch.setattr(ah.apply, '__defaults__', (str(flag),))
  return SimpleNamespace(pullaway=pullaway, flag=flag, takeover=takeover)


def turn(o, value, expected=None):
  return ah.apply(o, Request(value, ah.capability(o), o.vehicle_fingerprint(), expected))


def test_its_own_flag_file_off_by_default():
  assert ah.FLAG == CarControllerParams.C1_AUTO_HOLD_FLAG == "/data/volvo_c1_auto_hold"
  assert ah.FLAG not in (CarControllerParams.C1_GREEN_RESUME_FLAG, CarControllerParams.C1_OP_TAKEOVER_FLAG,
                         CarControllerParams.C1_OP_PULLAWAY_FLAG)
  assert ah.KEY in vehicle_settings.KEYS and ah.KEY in VEHICLE_BOOL_KEYS
  assert 'brake' in confirmation_question(SimpleNamespace(key=ah.KEY, value='On'))


def test_needs_a_mode_with_the_brake_test_permission(files):
  o = Owner(v40_params(alpha=True))
  row = ah.row(o, True, ah.capability(o))
  assert not row.available and row.value == 'Off' and 'Hands-off stop and go' in row.reason
  assert not turn(o, 'On') and not files.flag.exists()
  for mode in (files.takeover, files.pullaway):
    mode.touch()
    assert ah.row(o, True, ah.capability(o)).available
    assert turn(o, 'On', b'0') and files.flag.exists()
    mode.unlink()
    assert ah.row(o, True, ah.capability(o)).available  # Off stays reachable
    assert turn(o, 'Off', b'1') and not files.flag.exists()


def test_on_only_while_parked_off_any_time(files):
  files.takeover.touch()
  assert not turn(Owner(v40_params(alpha=True), parked=False), 'On')
  assert turn(Owner(v40_params(alpha=True)), 'On')
  assert turn(Owner(v40_params(alpha=True), parked=False), 'Off') and not files.flag.exists()


def test_no_row_without_alpha_long():
  assert ah.capability(Owner(v40_params(alpha=False))) is None
