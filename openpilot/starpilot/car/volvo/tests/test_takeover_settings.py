from types import SimpleNamespace

import pytest

from opendbc.car.volvo.values import CarControllerParams
from openpilot.starpilot.car.volvo import op_pullaway_settings as pa
from openpilot.starpilot.car.volvo import takeover_settings as tko
from openpilot.starpilot.car.volvo.tests.test_op_pullaway_settings import Owner, Request, v40_params
from openpilot.starpilot.ui.vehicle_bool import VEHICLE_BOOL_KEYS, confirmation_question


@pytest.fixture
def files(monkeypatch, tmp_path):
  for module in (tko, pa):
    monkeypatch.setattr(module, 'read_selection', lambda params: SimpleNamespace(readable=True, valid=True, raw=b'v40'))
  flag, pa_flag = str(tmp_path / 'volvo_c1_takeover'), str(tmp_path / 'volvo_c1_pullaway')
  monkeypatch.setattr(tko.enabled, '__defaults__', (flag,))
  monkeypatch.setattr(tko.apply, '__defaults__', (flag,))
  monkeypatch.setattr(pa.enabled, '__defaults__', (pa_flag,))
  monkeypatch.setattr(pa.apply, '__defaults__', (pa_flag,))
  monkeypatch.setattr(CarControllerParams, 'C1_OP_TAKEOVER_FLAG', flag)
  return SimpleNamespace(flag=flag, pa_flag=pa_flag)


def owner(parked=True):
  return Owner(v40_params(alpha=True), parked)


def turn(module, o, value, expected):
  return module.apply(o, Request(value, module.capability(o), o.vehicle_fingerprint(), expected, key=module.KEY))


def test_only_with_alpha_long_on_the_brake_test_branch(files):
  assert tko.capability(owner()) is not None
  assert tko.capability(Owner(v40_params(alpha=False))) is None


def test_toggle_writes_its_flag_file(files, tmp_path):
  assert turn(tko, owner(), 'On', b'0') and tko.enabled()
  assert sorted(p.name for p in tmp_path.iterdir()) == ['volvo_c1_takeover']
  assert turn(tko, owner(), 'Off', b'1') and not tko.enabled()


def test_on_only_while_parked_off_any_time(files):
  assert not turn(tko, owner(parked=False), 'On', b'0') and not tko.enabled()
  open(files.flag, 'a').close()
  assert turn(tko, owner(parked=False), 'Off', b'1') and not tko.enabled()


def test_never_together_with_the_pullaway(files):
  open(files.pa_flag, 'a').close()
  assert not turn(tko, owner(), 'On', b'0') and not tko.enabled()
  assert not tko.row(owner(), True, tko.capability(owner())).available
  open(files.pa_flag, 'a').close()
  turn(pa, owner(), 'Off', b'1')
  assert turn(tko, owner(), 'On', b'0') and tko.enabled()
  assert not turn(pa, owner(), 'On', b'0') and not pa.enabled()  # and the other way round


def test_registered_with_a_confirmation_question():
  assert tko.KEY in VEHICLE_BOOL_KEYS
  question = confirmation_question(SimpleNamespace(key=tko.KEY, value='On'))
  assert 'next drive' in question and 'OFF' in question and 'City Safety' in question
