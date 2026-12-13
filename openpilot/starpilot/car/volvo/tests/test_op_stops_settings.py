from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from opendbc.car.volvo.interface import CarInterface
from opendbc.car.volvo.values import CAR, CarControllerParams
from openpilot.starpilot.car.volvo import op_stops_settings as st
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
  key: str = st.KEY


@pytest.fixture
def files(monkeypatch, tmp_path):
  monkeypatch.setattr(st, 'read_selection', lambda params: SimpleNamespace(readable=True, valid=True, raw=b'v40'))
  CCP = CarControllerParams
  paths = {f: str(tmp_path / f.rsplit('/', 1)[1]) for f in st.FLAGS}
  monkeypatch.setattr(CCP, 'C1_OP_FULLSTOP_HOLD_FLAG', paths[CCP.C1_OP_FULLSTOP_HOLD_FLAG])  # apply's order uses it
  local = tuple(paths[f] for f in st.FLAGS)
  for fn in (st.present, st.enabled, st.apply):
    monkeypatch.setattr(fn, '__defaults__', (local,))
  return local


def owner(parked=True):
  return Owner(v40_params(alpha=True), parked)


def turn(o, value, expected):
  return st.apply(o, Request(value, st.capability(o), o.vehicle_fingerprint(), expected))


def test_the_four_flag_files():
  CCP = CarControllerParams
  assert set(st.FLAGS) == {CCP.C1_OP_FULLSTOP_FLAG, CCP.C1_OP_FULLSTOP_HOLD_FLAG, CCP.C1_OP_EARLY_CANCEL_FLAG,
                           CCP.C1_OP_DEEPEN_FLAG}


def test_only_with_alpha_long_on_the_brake_test_branch(files):
  assert st.capability(owner()) is not None
  assert st.capability(Owner(v40_params(alpha=False))) is None


def test_on_and_off_write_all_four(files):
  assert turn(owner(), 'On', b'0') and st.present() == 4 and st.enabled()
  assert turn(owner(), 'Off', b'1') and st.present() == 0 and not st.enabled()


def test_a_partial_set_reads_off_and_either_change_sets_all(files):
  open(files[1], 'a').close()  # the HOLD alone, from the old toggles
  o = owner()
  row = st.row(o, True, st.capability(o))
  assert row.value == 'Off' and 'Partly on' in row.reason
  assert turn(o, 'Off', b'0') and st.present() == 0
  open(files[1], 'a').close()
  assert turn(o, 'On', b'0') and st.present() == 4


def test_on_only_while_parked_off_any_time(files):
  assert not turn(owner(parked=False), 'On', b'0') and st.present() == 0
  for path in files:
    open(path, 'a').close()
  assert turn(owner(parked=False), 'Off', b'1') and st.present() == 0


def test_registered_with_a_confirmation_question():
  assert st.KEY in VEHICLE_BOOL_KEYS
  assert 'Cancel' in confirmation_question(SimpleNamespace(key=st.KEY, value='On'))
