from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from opendbc.car.volvo.interface import CarInterface
from opendbc.car.volvo.values import CAR
from openpilot.starpilot.car.volvo import nvme_storage_settings as ns
from openpilot.starpilot.ui.vehicle_bool import VEHICLE_BOOL_KEYS, confirmation_question


def v40_params():
  cp = CarInterface.get_non_essential_params(CAR.VOLVO_V40)
  return CarInterface._get_params(cp, CAR.VOLVO_V40, {0: {}, 1: {}, 2: {}}, [], True, False, False)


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
  key: str = ns.KEY


@pytest.fixture
def paths(monkeypatch, tmp_path):
  monkeypatch.setattr(ns, 'read_selection', lambda params: SimpleNamespace(readable=True, valid=True, raw=b'v40'))
  device, unit = tmp_path / 'nvme0n1', tmp_path / 'nvme-media.service'
  device.touch()
  unit.touch()
  return str(tmp_path / 'no-nvme'), str(device), str(unit)


def test_only_with_an_nvme_and_its_mount_unit(paths, tmp_path):
  _, device, unit = paths
  owner = Owner(v40_params())
  assert ns.capability(owner, device, unit) is not None
  assert ns.capability(owner, str(tmp_path / 'none'), unit) is None
  assert ns.capability(owner, device, str(tmp_path / 'none')) is None


def test_off_creates_the_flag_on_removes_it(paths):
  flag, device, unit = paths
  owner = Owner(v40_params())
  cap = ns.capability(owner, device, unit)
  assert ns.enabled(flag)  # no flag: the NVMe is mounted
  assert ns.apply(owner, Request('Off', cap, owner.vehicle_fingerprint(), b'1'), flag, device, unit) and not ns.enabled(flag)
  assert ns.apply(owner, Request('On', cap, owner.vehicle_fingerprint(), b'0'), flag, device, unit) and ns.enabled(flag)


def test_only_while_parked(paths):
  flag, device, unit = paths
  driving = Owner(v40_params(), parked=False)
  cap = ns.capability(driving, device, unit)
  assert not ns.apply(driving, Request('Off', cap, driving.vehicle_fingerprint(), b'1'), flag, device, unit)
  assert ns.enabled(flag)


def test_needs_confirmation_and_matching_capability(paths):
  flag, device, unit = paths
  owner = Owner(v40_params())
  cap = ns.capability(owner, device, unit)
  assert not ns.apply(owner, Request('Off', cap, owner.vehicle_fingerprint(), b'1', confirmation=False), flag, device, unit)
  assert not ns.apply(owner, Request('Off', ('other',), owner.vehicle_fingerprint(), b'1'), flag, device, unit)
  assert ns.enabled(flag)


def test_registered_with_a_confirmation_question():
  assert ns.KEY in VEHICLE_BOOL_KEYS
  for value in ('On', 'Off'):
    assert 'reboot' in confirmation_question(SimpleNamespace(key=ns.KEY, value=value, vehicle_fingerprint='VOLVO_V40'))
  assert ns.FLAG == '/data/no-nvme'
