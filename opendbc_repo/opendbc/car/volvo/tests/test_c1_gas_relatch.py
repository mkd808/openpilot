"""Clean gas-override re-latch (C1_GAS_RELATCH_FLAG, feat/v40-road-test, route c3 2027-01-02).

On the V40 the stock ACC (pcmCruise) owns engage, so a gas tap during an OP launch/drive makes the camera drop
ACCStatusActive for a beat (c3: ~0.13 s) and OP flutters pcmDisable->pcmEnable->pcmDisable, breaking the clean
overrideLongitudinal and needing a manual Resume on lift. With the flag set, carstate BRIDGES a brief ACC-active
drop -- holding cruiseState.enabled True -- ONLY while the driver is on the gas AND the ECM still has ACC engaged
(0x145 byte 7 bits 0b11) AND no brake, for up to C1_GAS_RELATCH_FRAMES.

These tests prove both halves: the brief transient is bridged (a clean override, resumes on lift) AND the bridge
never masks a true disengage (a sustained drop, the ECM dropping ACC, a brake, or the flag off all disengage).
Uses test_c1_pullaway's real-CarInterface bench.
"""
import pytest

from opendbc.car.volvo.values import CarControllerParams as CCP
from opendbc.car.volvo.tests.test_c1_pullaway import Bench, CAM_ACTIVE, CAM_STANDBY, ECM_HOLD

ECM_DROPPED = ECM_HOLD[:7] + b"\xfe"  # 0x145 byte 7 bits no longer 0b11: the ECM dropped ACC


def _engaged(tmp_path, monkeypatch, armed=True, creep=False, v=3.0):
  """A cleanly engaged V40: camera ACC active, ECM engaged. v defaults to ~11 km/h (above the
  standstill-hold logic). creep=True also arms C1_CREEP_HOLD_FLAG; pass v below the creep cap."""
  flag = tmp_path / "volvo_c1_gas_relatch"
  monkeypatch.setattr(CCP, "C1_GAS_RELATCH_FLAG", str(flag))
  creep_flag = tmp_path / "volvo_c1_creep_hold"
  monkeypatch.setattr(CCP, "C1_CREEP_HOLD_FLAG", str(creep_flag))
  if armed:
    flag.touch()
  if creep:
    creep_flag.touch()
  b = Bench(tmp_path, monkeypatch)
  b.hold = False
  b.v = v
  b.fsm0 = CAM_ACTIVE
  b.ecm = ECM_HOLD   # byte 7 = 0xff -> ACC engaged
  b.run(0.3)         # establish cruiseState.enabled and a fresh ECM3 read
  assert _enabled(b), "bench should be cleanly engaged before the gas tap"
  return b


def _enabled(b) -> bool:
  return bool(b.ci.CS.out.cruiseState.enabled)


@pytest.fixture
def bench(tmp_path, monkeypatch):
  def make(**kw):
    return _engaged(tmp_path, monkeypatch, **kw)
  return make


def test_brief_transient_is_bridged(bench):
  """A <C1_GAS_RELATCH_FRAMES ACC-active drop with the gas held + ECM engaged keeps OP engaged (override)."""
  b = bench()
  b.gas, b.fsm0 = 20., CAM_STANDBY          # driver gasses; the camera drops ACCStatusActive for a beat
  held = all((b.step() or _enabled(b)) for _ in range(20))  # 0.20 s < 0.30 s window
  assert held, "a brief gas-tap ACC-active drop must not disengage (clean longitudinal override)"
  # driver lifts, the camera's ACC is back -> still engaged, OP resumes longitudinal with no manual Resume
  b.gas, b.fsm0 = 0., CAM_ACTIVE
  b.run(0.1)
  assert _enabled(b), "OP must stay engaged and resume on gas-lift"


def test_sustained_drop_still_disengages(bench):
  """An ACC-active drop longer than the bridge window is a real disengage, not masked."""
  b = bench()
  b.gas, b.fsm0 = 20., CAM_STANDBY
  b.run((CCP.C1_GAS_RELATCH_FRAMES + 20) / 100.)   # well past the window
  assert not _enabled(b), "a drop past C1_GAS_RELATCH_FRAMES must disengage for real"


def test_ecm_drop_is_never_bridged(bench):
  """If the ECM actually drops ACC, the bridge must not fire even within the window."""
  b = bench()
  b.gas, b.fsm0, b.ecm = 20., CAM_STANDBY, ECM_DROPPED
  b.run(0.05)
  assert not _enabled(b), "the ECM dropping ACC must disengage immediately (guarded, not bridged)"


def test_brake_is_never_bridged(bench):
  """A brake during the drop is a driver disengage, never bridged."""
  b = bench()
  b.gas, b.fsm0, b.brake = 20., CAM_STANDBY, True
  b.run(0.05)
  assert not _enabled(b), "a brake must disengage (never bridged)"


def test_flag_off_keeps_todays_flutter(bench):
  """Without the flag the gas-tap ACC drop disengages immediately (today's behavior, unchanged)."""
  b = bench(armed=False)
  b.gas, b.fsm0 = 20., CAM_STANDBY
  b.run(0.05)
  assert not _enabled(b), "with the flag off a gas-tap ACC drop must disengage (no bridge)"


def test_creep_hold_survives_a_sustained_low_speed_creep(tmp_path, monkeypatch):
  """A short stop + a sustained gas-creep to the line must NOT disengage with the creep-hold flag:
  OP stays a clean override so the green resume stays armed (the user's reverse-of-launch case)."""
  b = _engaged(tmp_path, monkeypatch, creep=True, v=1.0)   # ~3.6 km/h, under the 8 km/h creep cap
  b.gas, b.fsm0 = 20., CAM_STANDBY                         # driver creeps; the camera drops ACCStatusActive
  held = all((b.step() or _enabled(b)) for _ in range(500))  # 5 s sustained creep >> the 0.30 s gas-relatch bridge
  assert held, "a sustained low-speed creep must stay engaged with creep-hold (never disengage mid-creep)"
  # driver lifts at the line, the camera's ACC is back -> still engaged, green resume stays armed
  b.gas, b.fsm0 = 0., CAM_ACTIVE
  b.run(0.1)
  assert _enabled(b), "OP must stay engaged on gas-lift at the line so green resume can fire"


def test_creep_hold_off_disengages_a_sustained_creep(tmp_path, monkeypatch):
  """Without the creep-hold flag, a sustained creep disengages after the 0.30 s bridge (today's behavior)."""
  b = _engaged(tmp_path, monkeypatch, creep=False, v=1.0)  # gas_relatch armed, creep-hold NOT
  b.gas, b.fsm0 = 20., CAM_STANDBY
  b.run(0.6)                                               # past the 0.30 s gas-relatch window
  assert not _enabled(b), "without creep-hold a sustained creep must disengage (the problem we're fixing)"


def test_creep_hold_only_below_the_creep_cap(tmp_path, monkeypatch):
  """Above the creep cap it is a pull-away, not a creep: only the brief gas-relatch bridge applies."""
  b = _engaged(tmp_path, monkeypatch, creep=True, v=5.0)   # ~18 km/h, above the 8 km/h creep cap
  b.gas, b.fsm0 = 20., CAM_STANDBY
  b.run(0.6)
  assert not _enabled(b), "above the creep cap a sustained gas must disengage (not held as a creep)"


def test_creep_hold_brake_still_disengages(tmp_path, monkeypatch):
  """A brake during the creep is a driver disengage, never held."""
  b = _engaged(tmp_path, monkeypatch, creep=True, v=1.0)
  b.gas, b.fsm0, b.brake = 20., CAM_STANDBY, True
  b.run(0.1)
  assert not _enabled(b), "a brake must disengage even in a creep (never masks a true disengage)"


if __name__ == "__main__":
  raise SystemExit(pytest.main([__file__, "-q"]))
