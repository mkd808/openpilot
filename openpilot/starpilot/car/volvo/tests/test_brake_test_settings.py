from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from opendbc.car.volvo.interface import CarInterface
from opendbc.car.volvo.values import CAR
from openpilot.starpilot.car.volvo import brake_test_settings as bt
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
  key: str = bt.KEY


@pytest.fixture
def selection(monkeypatch):
  monkeypatch.setattr(bt, 'read_selection', lambda params: SimpleNamespace(readable=True, valid=True, raw=b'v40'))


def test_only_on_the_brake_test_branch_with_alpha_long(selection):
  assert bt.capability(Owner(v40_params(alpha=True))) is not None  # safety param 50 on this branch
  assert bt.capability(Owner(v40_params(alpha=False))) is None


def test_depth_writes_and_off_removes_the_flag_file(selection, tmp_path):
  flag = str(tmp_path / 'volvo_c1_brake_test')
  owner = Owner(v40_params(alpha=True))
  cap = bt.capability(owner)
  assert bt.OPTIONS == ('Off', '-1.0', '-1.5', '-2.0')
  expected = b'Off'
  for option, text in (('-1.0', '1.0'), ('-1.5', '1.5'), ('-2.0', '2.0')):
    assert bt.apply(owner, Request(option, cap, owner.vehicle_fingerprint(), expected), flag)
    assert open(flag).read() == text and bt.selected(flag) == option and bt.enabled(flag)
    expected = option.encode()
  assert not bt.apply(owner, Request('-1.5', cap, owner.vehicle_fingerprint(), b'-1.0'), flag)  # stale view
  assert bt.apply(owner, Request('Off', cap, owner.vehicle_fingerprint(), b'-2.0'), flag) and not bt.enabled(flag)
  assert not bt.apply(owner, Request('On', cap, owner.vehicle_fingerprint(), b'Off'), flag)


def test_flag_file_text(tmp_path):
  flag = tmp_path / 'volvo_c1_brake_test'
  assert bt.selected(str(flag)) == 'Off'
  flag.write_text('')
  assert bt.selected(str(flag)) == '-1.0'  # the original test's empty file
  flag.write_text('3.0')
  assert bt.selected(str(flag)) == 'Off'


def test_on_only_while_parked_off_any_time(selection, tmp_path):
  flag = str(tmp_path / 'volvo_c1_brake_test')
  driving = Owner(v40_params(alpha=True), parked=False)
  cap = bt.capability(driving)
  assert not bt.apply(driving, Request('-1.5', cap, driving.vehicle_fingerprint(), b'Off'), flag) and not bt.enabled(flag)
  open(flag, 'w').write('1.5')
  assert bt.apply(driving, Request('Off', cap, driving.vehicle_fingerprint(), b'-1.5'), flag) and not bt.enabled(flag)


def test_needs_confirmation_and_matching_capability(selection, tmp_path):
  flag = str(tmp_path / 'volvo_c1_brake_test')
  owner = Owner(v40_params(alpha=True))
  cap = bt.capability(owner)
  assert not bt.apply(owner, Request('-1.0', cap, owner.vehicle_fingerprint(), b'Off', confirmation=False), flag)
  assert not bt.apply(owner, Request('-1.0', ('other',), owner.vehicle_fingerprint(), b'Off'), flag)
  assert not bt.enabled(flag)


def test_registered_with_a_confirmation_question():
  assert bt.KEY in VEHICLE_BOOL_KEYS
  for value in ('-1.0', '-1.5', '-2.0', 'Off'):
    assert 'brake test' in confirmation_question(SimpleNamespace(key=bt.KEY, value=value, vehicle_fingerprint='VOLVO_V40'))
