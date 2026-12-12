from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from opendbc.car.volvo.interface import CarInterface
from opendbc.car.volvo.values import CAR, CarControllerParams
from openpilot.starpilot.car.volvo import op_pullaway_settings as pa, op_takeover_settings as tko
from openpilot.starpilot.ui.vehicle_bool import VEHICLE_BOOL_KEYS, confirmation_question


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
    return name == 'parked_preferences' and self.parked


@dataclass
class Request:
  value: str
  capability: object
  vehicle_fingerprint: str
  expected: bytes | None = None
  confirmation: bool = True
  dependencies: tuple = ()
  key: str = pa.KEY


@pytest.fixture
def files(monkeypatch, tmp_path):
  for module in (pa, tko):
    monkeypatch.setattr(module, 'read_selection', lambda params: SimpleNamespace(readable=True, valid=True, raw=b'v40'))
  flag, takeover = str(tmp_path / 'volvo_c1_pullaway'), str(tmp_path / 'volvo_c1_takeover')
  for module, path in ((pa, flag), (tko, takeover)):
    monkeypatch.setattr(module.enabled, '__defaults__', (path,))
    monkeypatch.setattr(module.apply, '__defaults__', (path,))
  monkeypatch.setattr(pa.stage, '__defaults__', (flag + '_kph',))
  monkeypatch.setattr(pa.effective_stage, '__defaults__', (flag + '_kph', flag + '_p2', flag + '_p3'))
  return SimpleNamespace(flag=flag, stage=flag + '_kph', takeover=takeover, p2=flag + '_p2', p3=flag + '_p3')


def owner(parked=True):
  return Owner(v40_params(alpha=True), parked)


def turn(o, value, expected, module=pa):
  return module.apply(o, Request(value, module.capability(o), o.vehicle_fingerprint(), expected, key=module.KEY))


def test_stage_file_is_next_to_the_flag():
  assert CarControllerParams.C1_OP_PULLAWAY_STAGE_FLAG == CarControllerParams.C1_OP_PULLAWAY_FLAG + '_kph'


def test_only_with_alpha_long_on_the_brake_test_branch(files):
  assert pa.capability(owner()) is not None
  assert pa.capability(Owner(v40_params(alpha=False))) is None


def test_on_resets_the_stage_to_p1(files):
  with open(files.stage, 'w') as f:
    f.write('32')
  assert pa.stage() == 32
  assert turn(owner(), 'On', b'0') and pa.enabled()
  assert pa.stage() == 0
  assert turn(owner(), 'Off', b'1') and not pa.enabled()


@pytest.mark.parametrize("text,cap", [("0", 0), ("5", 5), ("15", 15), ("32", 32), ("", 0), ("40", 0), ("-5", 0), ("p2", 0), ("5.0", 0)])
def test_unknown_stage_is_p1(files, text, cap):
  with open(files.stage, 'w') as f:
    f.write(text)
  assert pa.stage() == cap


def test_missing_stage_is_p1(files):
  assert pa.stage() == 0


def test_on_only_while_parked_off_any_time(files):
  assert not turn(owner(parked=False), 'On', b'0') and not pa.enabled()
  open(files.flag, 'a').close()
  assert turn(owner(parked=False), 'Off', b'1') and not pa.enabled()


def test_never_together_with_the_takeover(files):
  open(files.takeover, 'a').close()
  o = owner()
  assert not pa.row(o, True, pa.capability(o)).available
  assert not turn(o, 'On', b'0') and not pa.enabled()
  assert turn(o, 'Off', b'1', tko) and not tko.enabled()
  assert turn(o, 'On', b'0') and pa.enabled()
  assert not tko.row(o, True, tko.capability(o)).available
  assert not turn(o, 'On', b'0', tko) and not tko.enabled()


def test_row_shows_the_stage(files):
  with open(files.stage, 'w') as f:
    f.write('5')
  o = owner()
  assert 'P2' in pa.row(o, True, pa.capability(o)).reason


def test_registered_with_a_confirmation_question():
  assert pa.KEY in VEHICLE_BOOL_KEYS
  assert 'P1' in confirmation_question(SimpleNamespace(key=pa.KEY, value='On'))


def test_stage_toggles_paths_sit_next_to_the_flag():
  assert CarControllerParams.C1_OP_PULLAWAY_P2_FLAG == CarControllerParams.C1_OP_PULLAWAY_FLAG + '_p2'
  assert CarControllerParams.C1_OP_PULLAWAY_P3_FLAG == CarControllerParams.C1_OP_PULLAWAY_FLAG + '_p3'


@pytest.mark.parametrize("p2,p3,name", [(False, False, 'P1'), (True, False, 'P2'), (False, True, 'P3'), (True, True, 'P3')])
def test_row_shows_the_effective_stage(files, p2, p3, name):
  for on, path in ((p2, files.p2), (p3, files.p3)):
    if on:
      open(path, 'a').close()
  o = owner()
  assert f'{name}:' in pa.row(o, True, pa.capability(o)).reason
