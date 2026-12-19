from types import SimpleNamespace

import pytest

from opendbc.car.volvo.interface import CarInterface
from opendbc.car.volvo.values import CAR, CarControllerParams, VolvoSafetyFlags
from openpilot.starpilot.car.volvo import op_cmd_stop_settings as cs
from openpilot.starpilot.car.volvo import op_pullaway_settings as pa
from openpilot.starpilot.car.volvo import takeover_settings as tko
from openpilot.starpilot.car.volvo.tests.test_op_pullaway_settings import Owner, Request, v40_params
from openpilot.starpilot.ui.vehicle_bool import VEHICLE_BOOL_KEYS, confirmation_question


@pytest.fixture
def flag(monkeypatch, tmp_path):
  monkeypatch.setattr(cs, 'read_selection', lambda params: SimpleNamespace(readable=True, valid=True, raw=b'v40'))
  path = str(tmp_path / 'volvo_c1_cmd_stop')
  monkeypatch.setattr(cs.enabled, '__defaults__', (path,))
  monkeypatch.setattr(cs.apply, '__defaults__', (path,))
  return path


def owner(parked=True):
  return Owner(v40_params(alpha=True), parked)


def turn(o, value, expected):
  return cs.apply(o, Request(value, cs.capability(o), o.vehicle_fingerprint(), expected, key=cs.KEY))


def test_only_with_alpha_long_on_the_brake_test_branch(flag):
  assert cs.capability(owner()) is not None
  assert cs.capability(Owner(v40_params(alpha=False))) is None


def test_toggle_writes_and_removes_the_flag_file(flag):
  assert turn(owner(), 'On', b'0') and cs.enabled()
  assert turn(owner(), 'Off', b'1') and not cs.enabled()


def test_on_only_while_parked_off_any_time(flag):
  assert not turn(owner(parked=False), 'On', b'0') and not cs.enabled()
  open(flag, 'a').close()
  assert turn(owner(parked=False), 'Off', b'1') and not cs.enabled()


def test_default_is_on():
  row = cs.row(SimpleNamespace(authority=lambda name: True), True, ('VOLVO_V40', 'volvo', b'v40'))
  assert row.default_value == 'On'


def test_registered_with_a_confirmation_question():
  assert cs.KEY in VEHICLE_BOOL_KEYS
  on = confirmation_question(SimpleNamespace(key=cs.KEY, value='On'))
  off = confirmation_question(SimpleNamespace(key=cs.KEY, value='Off'))
  assert 'LKA' in on and 'LKA' in off and on != off


def test_no_longer_retired_and_independent_of_114_178():
  # route 91: the file was deleted at every car start (C1_RETIRED_FLAGS), so ten double-taps did nothing
  assert cs.FLAG == CarControllerParams.C1_OP_CMD_STOP_FLAG == '/data/volvo_c1_cmd_stop'
  assert cs.FLAG not in CarControllerParams.C1_RETIRED_FLAGS
  assert cs.FLAG not in (tko.FLAG, pa.FLAG)


@pytest.mark.parametrize("takeover", [True, False])
def test_the_file_survives_car_start_at_114_and_178(monkeypatch, tmp_path, takeover):
  CCP = CarControllerParams
  path = tmp_path / 'volvo_c1_cmd_stop'
  path.touch()
  monkeypatch.setattr(CCP, 'C1_OP_CMD_STOP_FLAG', str(path))
  monkeypatch.setattr(CCP, 'C1_RETIRED_FLAGS', tuple(str(tmp_path / f'retired_{i}') for i in range(3)))
  monkeypatch.setattr(CCP, 'C1_OP_TAKEOVER_FLAG', str(tmp_path / ('takeover' if takeover else 'absent')))
  monkeypatch.setattr(CCP, 'C1_OP_PULLAWAY_FLAG', str(tmp_path / 'pullaway'))
  (tmp_path / 'pullaway').touch()
  if takeover:
    (tmp_path / 'takeover').touch()
  cp = CarInterface.get_non_essential_params(CAR.VOLVO_V40)
  cp = CarInterface._get_params(cp, CAR.VOLVO_V40, {0: {}, 1: {}, 2: {}}, [], True, False, False)
  param = cp.safetyConfigs[0].safetyParam
  assert bool(param & VolvoSafetyFlags.C1_TAKEOVER) == takeover and bool(param & VolvoSafetyFlags.C1_PULLAWAY) != takeover
  assert path.exists()
