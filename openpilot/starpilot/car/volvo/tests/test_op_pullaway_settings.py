from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from opendbc.car.volvo.interface import CarInterface
from opendbc.car.volvo.values import CAR, CarControllerParams
from openpilot.starpilot.car.volvo import op_pullaway_settings as pa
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
  monkeypatch.setattr(pa, 'read_selection', lambda params: SimpleNamespace(readable=True, valid=True, raw=b'v40'))
  flag = str(tmp_path / 'volvo_c1_pullaway')
  monkeypatch.setattr(pa.enabled, '__defaults__', (flag,))
  monkeypatch.setattr(pa.apply, '__defaults__', (flag,))
  return SimpleNamespace(flag=flag)


def owner(parked=True):
  return Owner(v40_params(alpha=True), parked)


def turn(o, value, expected):
  return pa.apply(o, Request(value, pa.capability(o), o.vehicle_fingerprint(), expected))


def test_only_with_alpha_long_on_the_brake_test_branch(files):
  assert pa.capability(owner()) is not None
  assert pa.capability(Owner(v40_params(alpha=False))) is None


def test_toggle_writes_only_its_flag_file(files, tmp_path):
  assert turn(owner(), 'On', b'0') and pa.enabled()
  assert sorted(p.name for p in tmp_path.iterdir()) == ['volvo_c1_pullaway']  # no stage file any more
  assert turn(owner(), 'Off', b'1') and not pa.enabled()


def test_on_only_while_parked_off_any_time(files):
  assert not turn(owner(parked=False), 'On', b'0') and not pa.enabled()
  open(files.flag, 'a').close()
  assert turn(owner(parked=False), 'Off', b'1') and not pa.enabled()


def test_registered_with_a_confirmation_question():
  assert pa.KEY in VEHICLE_BOOL_KEYS
  assert 'next drive' in confirmation_question(SimpleNamespace(key=pa.KEY, value='On'))


def test_the_stage_is_fixed_and_the_old_files_retired():
  CCP = CarControllerParams
  assert CCP.C1_PA_STAGE == 15
  assert {CCP.C1_OP_PULLAWAY_STAGE_FLAG, CCP.C1_OP_PULLAWAY_P2_FLAG, CCP.C1_OP_PULLAWAY_P3_FLAG} == set(CCP.C1_RETIRED_FLAGS)
  assert CCP.C1_OP_CMD_STOP_FLAG not in CCP.C1_RETIRED_FLAGS  # handoff 0.36: the commanded stop's toggle is back
  assert pa.FLAG not in CCP.C1_RETIRED_FLAGS and CCP.C1_OP_TAKEOVER_FLAG not in CCP.C1_RETIRED_FLAGS  # c1v40noaeb: 114 is back
