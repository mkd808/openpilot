from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from opendbc.car.volvo.interface import CarInterface
from opendbc.car.volvo.values import CAR, CarControllerParams
from openpilot.starpilot.car.volvo import op_pullaway_p2_settings as p2, op_pullaway_p3_settings as p3, op_pullaway_settings as pa
from openpilot.starpilot.car.volvo import vehicle_settings
from openpilot.starpilot.ui.vehicle_bool import VEHICLE_BOOL_KEYS, confirmation_question

STAGES = ((p2, 5), (p3, 15))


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
  key: str
  expected: bytes | None = None
  confirmation: bool = True
  dependencies: tuple = ()


@pytest.fixture
def files(monkeypatch, tmp_path):
  monkeypatch.setattr(pa, 'read_selection', lambda params: SimpleNamespace(readable=True, valid=True, raw=b'v40'))
  flag = str(tmp_path / 'volvo_c1_pullaway')
  monkeypatch.setattr(pa.enabled, '__defaults__', (flag,))
  paths = {}
  for module, _ in STAGES:
    path = str(tmp_path / module.KEY)
    paths[module] = path
    monkeypatch.setattr(module.enabled, '__defaults__', (path,))
    monkeypatch.setattr(module.apply, '__defaults__', (path,))
  monkeypatch.setattr(pa.effective_stage, '__defaults__', (flag + '_kph', paths[p2], paths[p3]))
  return SimpleNamespace(flag=flag, paths=paths)


def owner(parked=True):
  return Owner(v40_params(alpha=True), parked)


def turn(o, module, value, expected):
  return module.apply(o, Request(value, module.capability(o), o.vehicle_fingerprint(), module.KEY, expected))


def test_flags_are_the_controllers():
  assert p2.FLAG == CarControllerParams.C1_OP_PULLAWAY_P2_FLAG
  assert p3.FLAG == CarControllerParams.C1_OP_PULLAWAY_P3_FLAG


def test_registered_after_the_pull_away_row_with_questions():
  order = list(vehicle_settings.MODULES)
  assert order.index(pa) + 1 == order.index(p2) and order.index(p2) + 1 == order.index(p3)
  for module, kph in STAGES:
    assert module.KEY in VEHICLE_BOOL_KEYS
    assert f'{kph} km/h' in module.LABEL and f'{kph} km/h' in confirmation_question(SimpleNamespace(key=module.KEY, value='On'))


def test_no_p4_toggle():
  assert not any('32 km/h' in m.LABEL for m in vehicle_settings.MODULES)


def test_only_with_alpha_long_on_the_brake_test_branch(files):
  for module, _ in STAGES:
    assert module.capability(owner()) is not None
    assert module.capability(Owner(v40_params(alpha=False))) is None


@pytest.mark.parametrize("module,kph", STAGES)
def test_on_only_while_parked_off_any_time(files, module, kph):
  assert not turn(owner(parked=False), module, 'On', b'0') and not module.enabled()
  assert not module.row(owner(parked=False), False, module.capability(owner())).available
  assert turn(owner(), module, 'On', b'0') and module.enabled()
  assert pa.effective_stage() == kph
  assert module.row(owner(parked=False), False, module.capability(owner())).available  # Off stays reachable
  assert turn(owner(parked=False), module, 'Off', b'1') and not module.enabled()
  assert pa.effective_stage() == 0


def test_p3_wins_over_p2(files):
  o = owner()
  assert turn(o, p2, 'On', b'0') and turn(o, p3, 'On', b'0')
  assert pa.effective_stage() == 15
  assert turn(o, p3, 'Off', b'1')
  assert pa.effective_stage() == 5


def test_stale_or_unconfirmed_requests_are_refused(files):
  o = owner()
  assert not p2.apply(o, Request('On', p2.capability(o), o.vehicle_fingerprint(), p2.KEY, b'0', confirmation=False))
  assert not turn(o, p2, 'On', b'1')  # the row was stale
  assert not p2.enabled()


def test_turning_the_pull_away_on_leaves_the_stage_toggles(files, tmp_path):
  o = owner()
  assert turn(o, p3, 'On', b'0')
  assert pa.apply(o, Request('On', pa.capability(o), o.vehicle_fingerprint(), pa.KEY, b'0'), files.flag)
  assert p3.enabled() and pa.effective_stage() == 15  # the stage file reset to P1 does not override the toggle
