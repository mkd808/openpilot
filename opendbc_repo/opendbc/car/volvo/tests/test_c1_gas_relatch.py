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


def _engaged(tmp_path, monkeypatch, armed=True):
  """A cleanly engaged, MOVING V40 (no standstill hold): camera ACC active, ECM engaged, ~11 km/h."""
  flag = tmp_path / "volvo_c1_gas_relatch"
  monkeypatch.setattr(CCP, "C1_GAS_RELATCH_FLAG", str(flag))
  if armed:
    flag.touch()
  b = Bench(tmp_path, monkeypatch)
  b.hold = False
  b.v = 3.0          # ~11 km/h: above the standstill-hold / gear-exit logic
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


if __name__ == "__main__":
  raise SystemExit(pytest.main([__file__, "-q"]))
