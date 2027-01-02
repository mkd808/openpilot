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


def test_uphill_resume_fix_clears_the_stall():
  # c3 (2027-01-02): a green resume on a +8% uphill stalls mid-launch (the 20-25 km/h
  # planner-ease dips net accel below zero on the grade) and the driver has to gas.
  # The proposed grade-safe fixes must clear the stall and not slow the 0-30 vs stock.
  hill = next(s for s in sim.MATRIX if s.kind == "resume" and s.grade_pct > 0)
  on_default = sim.CCP.C1_LAUNCH_FLOOR_ACCEL > 0.0
  try:
    sim._set_launch_fixes(True)
    sim._set_grade_fixes(False)
    _, before = sim.run_resume(hill, sim.V40PlantParams())
    sim._set_grade_fixes(True)
    _, after = sim.run_resume(hill, sim.V40PlantParams())
  finally:
    sim._set_grade_fixes(False)
    sim._set_launch_fixes(on_default)
  assert before["stalled"], "expected the stock uphill resume to stall (the measured deficit)"
  assert not after["stalled"], "the grade-safe fix must clear the uphill launch stall"
  assert after["t30"] and after["t30"] <= before["t30"], "the fix must not slow the uphill 0-30"


def test_lead_follow_resume_yields_to_headway():
  # With a lead pulling away, the launch floor / drive-off release / anti-rollback all gate OFF
  # (not lead_present): the V40 must track the headway planner and never close inside the safe
  # following floor, on flat AND uphill, stock AND the unified launch tune.
  on_default = sim.CCP.C1_LAUNCH_FLOOR_ACCEL > 0.0
  try:
    for grade in (0.0, 8.26):
      for stock in (True, False):
        if stock:
          sim._set_launch_fixes(False); sim._set_grade_fixes(False)
        else:
          sim._set_launch_fixes(True); sim._set_grade_fixes(True, with_flash=True)
        _, res = sim.run_resume_lead(grade)
        assert not res["closed_inside"], f"grade {grade} stock={stock}: closed inside the safe gap ({res['min_gap_m']:.1f} m)"
        assert res["min_gap_m"] >= sim.HEADWAY_MIN_M - 0.5, f"grade {grade}: min gap {res['min_gap_m']:.1f} m"
        assert res["t30"], f"grade {grade} stock={stock}: lead-follow never reached 30 km/h"
  finally:
    sim._set_grade_fixes(False)
    sim._set_launch_fixes(on_default)


def test_unified_lead_follow_launch_lag_not_worse_than_stock():
  # the unified tune (faster BP0 release) must not make the lead-follow launch slower than stock
  on_default = sim.CCP.C1_LAUNCH_FLOOR_ACCEL > 0.0
  try:
    sim._set_launch_fixes(False); sim._set_grade_fixes(False)
    _, stock = sim.run_resume_lead(8.26)
    sim._set_launch_fixes(True); sim._set_grade_fixes(True, with_flash=True)
    _, unified = sim.run_resume_lead(8.26)
  finally:
    sim._set_grade_fixes(False)
    sim._set_launch_fixes(on_default)
  assert unified["launch_lag"] <= stock["launch_lag"] + 0.01, "unified lead-follow must not add launch lag"


def test_short_stop_creep_reaches_the_line_under_the_creep_cap():
  # a short-stop gas-creep to the line must roll the ~6.8 m shortfall while staying under the 8 km/h creep cap
  # (so the carstate creep-hold applies), on flat and uphill
  for grade in (0.0, 8.26):
    r = sim.run_short_stop_creep_resume(grade, creep_hold=True)
    assert r["creep_dist_m"] > sim.SHORT_STOP_GAP_M - sim.CREEP_STOP_BEFORE_M - 0.3, f"grade {grade}: creep stalled short"
    assert r["creep_peak_kph"] < sim.CCP.C1_CREEP_HOLD_MAX_SPEED * sim.KPH + 0.1, f"grade {grade}: creep exceeded the cap"
    assert r["resume_t30"], f"grade {grade}: green resume after the creep never reached 30 km/h"


if __name__ == "__main__":
  raise SystemExit(pytest.main([__file__, "-q"]))
