"""Lightweight regression guard for the V40 closed-loop benchmark.

Not a physics re-derivation — it pins the benchmark's headline numbers so a future
values.py / carcontroller.py / volvo_stop_braking.py change that breaks the modelled
red-light stop or green resume fails CI instead of silently drifting. Tolerances are
deliberately loose; see sim_v40_closed_loop.py for the calibration and its provenance.
"""
import numpy as np
import pytest

from openpilot.selfdrive.controls.tests import sim_v40_closed_loop as sim


def _solo_reds():
  return [s for s in sim.MATRIX if s.kind == "signal" and s.name.startswith("solo red")]


def test_solo_reds_land_near_setback():
  # calibrated to the real ~6.8 m landing at 6 m setback; allow a wide guard band
  for sc in _solo_reds():
    _, gap = sim.run_stop(sc)
    assert 4.0 < gap < 9.5, f"{sc.name}: gap {gap:.2f} m outside the anchored band"


def test_no_stop_blows_through_the_line():
  # every stop scenario must not overshoot the line by more than a car length
  for sc in sim.MATRIX:
    if sc.kind == "resume":
      continue
    tr, gap = sim.run_stop(sc)
    assert gap > -4.5, f"{sc.name}: overshoot {gap:.2f} m past the line"
    assert np.isfinite(gap) and tr["v"][-1] < 0.3, f"{sc.name}: did not reach a stop"


def test_peak_decel_within_op_authority():
  # OP-only braking is capped at C1_OP_BRAKE_DEEP_MIN; delivered peak must stay sane
  for sc in sim.MATRIX:
    if sc.kind == "resume":
      continue
    tr, _ = sim.run_stop(sc)
    assert -np.min(tr["a"]) < 2.6, f"{sc.name}: peak decel {-np.min(tr['a']):.2f} too firm"


def test_resume_fixes_help_and_dont_regress():
  resume_sc = next(s for s in sim.MATRIX if s.kind == "resume")
  on_default = sim.CCP.C1_LAUNCH_FLOOR_ACCEL > 0.0
  try:
    sim._set_launch_fixes(False)
    _, before = sim.run_resume(resume_sc, sim.V40PlantParams())
    sim._set_launch_fixes(True)
    _, after = sim.run_resume(resume_sc, sim.V40PlantParams())
  finally:
    sim._set_launch_fixes(on_default)
  assert before["t30"] and after["t30"], "resume never reached 30 km/h"
  assert after["t30"] <= before["t30"] + 0.1, "launch fixes must not slow the resume"
  assert after["launch_lag"] <= before["launch_lag"] + 0.01, "drive-off release must not add lag"


if __name__ == "__main__":
  raise SystemExit(pytest.main([__file__, "-q"]))
