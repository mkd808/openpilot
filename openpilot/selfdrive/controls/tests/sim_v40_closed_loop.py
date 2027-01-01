#!/usr/bin/env python3
"""Offline closed-loop longitudinal simulator for the Volvo V40 (C1) — comma's
"no testing in cars" workflow.

WHAT IT IS
  A physics-in-the-loop harness: an empirical V40 longitudinal *plant* (below)
  driven by the V40's own longitudinal command law, so red-light stops and
  green-light resumes can be graded offline before any on-car drive.

WHAT IS REAL vs MODELLED (be honest about fidelity):
  * REAL, imported from the tree (so a tune in values.py / volvo_stop_braking.py
    flows straight through):
      - opendbc.car.volvo.values.CarControllerParams  (every C1_* constant)
      - openpilot.selfdrive.controls.lib.volvo_stop_braking.StopDecel and its
        geometric stop-decel law (stop_decel / signal_stop_decel / the COMMIT
        logic) — this is what actually decides *where* the car aims to stop.
  * TRANSCRIBED from opendbc/car/volvo/carcontroller.py (line refs inline):
      - the jerk-limited c1_accel ramp (C1_LONG_JERK_UP/DOWN),
      - the brake onset request table (_c1_brake_request, values.py:187-188),
      - the signal pre-charge arm/ramp/handoff-floor + over-grab cap.
    The full CarController.update() is NOT instantiated here (it is welded to CAN
    packers, CarState and /data flag files); the longitudinal decision path it
    runs each frame is reproduced faithfully and cites its source lines.
  * EMPIRICAL PLANT, fitted/anchored to a 67-route V40 corpus: the local
    bf/c0/c1/b8 (2026-12-31..2027-01-01) plus the archived fork routes on
    /Volumes/1TBSSD/dev_backup_2026-12-26 (routes 0x5d-0xa5). corpus_build.py
    mines them (read-only) into CORPUS_NPZ = /Users/aka/dev/rlogs/sim_corpus.npz
    (198 stop episodes, 600 launches, 161k brake + 239k accel delivery points);
    corpus_anchor() prints the anchor the plant is calibrated to and the sim
    never needs the SSD mounted. The plant is a single hydraulic-pressure (BP0)
    state: the *same* mechanism is the cold-brake onset lag AND the launch
    dead-time (residual pressure must bleed before drive delivers).

FIDELITY (open-loop validation: replay the real logged brake command through
  the plant and compare to the logged aEgo/BP0/distance):
  * On stops OP genuinely owns (e.g. c1@171 s): peak BP0 78 vs 70 real, stopping
    distance within ~12 %, peak decel 1.46 vs 1.71 m/s^2. Good.
  * It CANNOT reproduce camera/AEB-assisted hard stops (bf@23/@481: real BP0
    240-315, decel 4+): the camera's hydraulic braking is not in the OP command
    signal, so a command-only replay cannot see it. The matrix below therefore
    grades OP-owned, no-lead signal stops — the regime this branch's pre-charge
    / stop-brake code governs.
  * Landing is CALIBRATED (task b) to the corpus: brake_delivery_eff=0.78 matches
    the corpus brake delivery (0.77x of command in the -0.6..-1.5 band), and a
    coast-then-brake planner (PLANNER_BRAKE_ACCEL) reproduces the real coast-then-
    firm-brake profile so solo reds AND the long/gentle approach all land ~6.5 m
    (corpus ~6.8 m at 6 m setback), not early from far out. A terminal release/
    idle-creep rolls the car the last few m to the line (routes 7b/78/69). Peak
    decel stays ~1.4-1.7 m/s^2: OP-only is capped at C1_OP_BRAKE_DEEP_MIN and
    delivers ~0.78 of it, so it cannot reach the corpus's 2.3-2.8 m/s^2 peaks --
    those are camera/AEB-assisted braking, not in OP's command.

Run it:  (from the repo root, with PYTHONPATH set to the three repos)
    python openpilot/selfdrive/controls/tests/sim_v40_closed_loop.py
It prints the STOPS grade table for whatever CarControllerParams is checked out,
plus a RESUME before/after A/B toggling the task-(a) launch fixes. It is the
permanent offline regression benchmark for the V40 longitudinal port.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from opendbc.car import DT_CTRL
from opendbc.car.volvo.values import CarControllerParams as CCP
from openpilot.selfdrive.controls.lib import volvo_stop_braking as SB

KPH = 3.6


# ---------------------------------------------------------------------------
# Empirical plant  (fitted from rlogs bf/c0/c1/b8; numbers cited per field)
# ---------------------------------------------------------------------------
@dataclass
class V40PlantParams:
  # BrakePress0 (0x1B0 counts) -> delivered decel. Linear regression over every
  # OP-braking frame (longActive, no gas, cmd<-0.1, aEgo<0) across bf/c0/c1:
  #   decel = 0.01547 * BP0 + 0.284   (r over 24k frames). The +0.284 floor is
  # the automatic's idle/engine drag with no hydraulic pressure.
  bp_decel_slope: float = 0.01547   # m/s^2 per count
  bp_decel_floor: float = 0.284     # m/s^2 at BP0=0 (engine/coast drag)
  # BCM pressure servo time constants. Build tuned so open-loop replay of the
  # real logged brake command reproduces the real aEgo / peak-BP0 / stopping
  # distance across bf/c0/c1 clean OP stops (see validate_plant). Release is
  # slower than build, so pressure lingers when the command eases -> the primed
  # over-grab (values.py C1_OP_BRAKE_OVERSHOOT; "route 1b: -0.96 asked -2.4 got").
  bp_build_tau_s: float = 0.33      # s, first-order build toward commanded pressure
  bp_bleed_tau_s: float = 0.55      # s, slower release
  bp_seen: float = CCP.C1_BRAKE_TEST_PRESSURE_SEEN  # 10: "pressure has started"
  # Cold onset dead-time: from the first brake command, pressure does not begin
  # building for ~this long (carcontroller comments: 1.3-2.4 s build-up; the
  # ease-in note: 0.26-0.5 s once the car already slows). Pre-charge removes it.
  bp_onset_deadtime_s: float = 1.6
  bp_onset_deadtime_moving_s: float = 0.35  # already decelerating
  # Over-response: a primed BCM commanded to deepen overshoots the target
  # pressure (values.py C1_OP_BRAKE_OVERSHOOT=0.8; "route 1b: -0.96 asked, -2.4
  # reached"). Modelled as a build overshoot factor applied while rising.
  bp_overshoot: float = 1.06
  # Drive delivery: first-order lag (cross-corr best lag 268 ms) toward
  # gain(v)*cmd. gain ramps up off the line (torque-converter slack) and while
  # residual BP0 still bleeds; steady ~0.95 by 5 km/h (bin fit: 17% at 0-5,
  # 82-124% at 5-20 km/h).
  # Ease-consumption (landing anchor, task b): the brake table (_c1_brake_request)
  # deliberately over-requests — it asks a deeper goal than bare geometry to beat
  # the cold hydraulic lag. On a real dynamic approach the cold BCM delivers only
  # a fraction of that eased goal (pressure always chasing), so the NET decel is
  # ~bare geometry and the car lands just beyond setback. Calibrated against the
  # real precharge-flagged bf stops: OP-owned terminal decel ~2.2 m/s^2 at BP0
  # ~142 (bf@211 s) and the 60-route ~6.8 m landing at 6 m setback ([[v40-solo-
  # red-stop-shortfall]]). Applied only to the eased portion of a braking command.
  brake_delivery_eff: float = 0.78
  # Terminal idle-creep (landing anchor, task b): a slushbox automatic creeps
  # forward at idle; in the terminal phase the brake module eases as the model
  # horizon recedes and the car rolls the last few m to the line (routes 7b/78/69:
  # "stopDecel fell, the planner went positive, OP let go and the car crept"). A
  # +accel that partly offsets light terminal braking below creep_speed, so a
  # solo red lands ~6.8 m not ~10 m. Calibrated with brake_delivery_eff to the
  # real bf landing + 60-route baseline.
  idle_creep: float = 0.35          # m/s^2 forward at idle
  idle_creep_speed: float = 8.0 / KPH  # applies below this speed
  terminal_release: float = 0.65    # below creep_speed the brake module eases (delivers this fraction)
  terminal_ease_max: float = 1.7    # ...only for a GENTLE terminal command; an urgent stop still brakes full
  accel_tau_s: float = 0.27
  accel_gain_hi: float = 0.95
  accel_lowspeed_mps: float = 1.4   # v below which converter slack cuts gain
  accel_creep_frac: float = 0.30    # torque-converter creep torque still delivered at v=0
  # Residual-pressure launch block: drive delivers ~nothing while BP0 > this
  # (the 0-5 km/h 17% bin is this dead-time, not a weak command).
  launch_bp_block: float = 20.
  # 1->2 upshift torque hole (task c): the TG-81SC's 1->2 shift on pull-away
  # drops delivered accel briefly (route bf@615.7-619 s: aEgo +1.5 -> -0.5 while
  # the command held). A one-shot transient while accelerating through this speed.
  # Sized to the corpus's 20-30 km/h delivery shortfall (104% at 10-20 -> 69% at
  # 20-30 over 239k accel points / 67 routes), a ~30% hole, not the -1.4 transient
  # of the single bf@611 event. With the +0.43 planner-ease this makes the "before"
  # resume 0->30 ~10.8 s, in the corpus OP-launch spread (median 9.2 s).
  upshift_speed: float = 20.5 / KPH
  upshift_dip: float = -0.8         # m/s^2 subtracted from delivered accel during the hole
  upshift_dip_s: float = 0.55       # duration of the torque hole
  # Resume release (task a): a clean drive-off (no residual brake) lets the BCM
  # dump its hold faster than the default bleed. Set by run_resume when modelling
  # the fix; the real lever is BCM-gated, so this quantifies the ceiling.
  resume_bleed_tau_s: float = 0.55  # overridden faster when the drive-off release is on


class V40Plant:
  """Single-state hydraulic longitudinal plant. State: v (m/s), a (m/s^2),
  bp0 (0x1B0 counts), and travelled distance (m)."""

  def __init__(self, v0: float, p: V40PlantParams | None = None):
    self.p = p or V40PlantParams()
    self.v = float(v0)
    self.a = 0.0
    self.bp0 = 0.0
    self.dist = 0.0
    self._brake_cmd_frames = 0  # consecutive frames of braking command (onset timer)
    self._upshifted = False     # 1->2 upshift torque-hole already fired
    self._upshift_t = 0.0       # time elapsed inside the torque hole

  def _bp_target(self, decel: float) -> float:
    # inverse of the delivered-decel map: pressure that yields this decel
    return max(0.0, (decel - self.p.bp_decel_floor) / self.p.bp_decel_slope)

  def step(self, cmd_accel: float, precharge_decel: float, dt: float = DT_CTRL) -> None:
    """Advance one frame. cmd_accel is the c1_accel the controller commands
    (m/s^2, <0 brake). precharge_decel (>=0) is the held pre-pressure the BCM is
    asked to carry independently of the brake command (the signal pre-charge)."""
    p = self.p
    braking = cmd_accel < 0.0
    # --- BrakePress0 dynamics ------------------------------------------------
    # ease-consumption: the cold BCM delivers only brake_delivery_eff of the brake
    # table's eased over-request (task b). The held pre-charge pressure is not eased.
    brake_decel = (-cmd_accel) * p.brake_delivery_eff if braking else 0.0
    want_decel = max(brake_decel, precharge_decel)
    bp_target = self._bp_target(want_decel)
    if bp_target > self.bp0:
      if braking:
        self._brake_cmd_frames += 1
      moving = self.v > 0.3
      deadtime = p.bp_onset_deadtime_moving_s if moving else p.bp_onset_deadtime_s
      # pre-charge (precharge_decel>0) means the BCM is already being primed: no
      # cold dead-time. The BCM is a pressure servo: first-order toward the
      # commanded pressure (fast when the error is large -> hard stops reach
      # 200-315 counts in ~1 s, as in the rlogs), NOT a fixed ramp.
      if precharge_decel > 0.0 or self.bp0 > p.bp_seen or \
         self._brake_cmd_frames * dt >= deadtime:
        tgt = bp_target * p.bp_overshoot    # servo overshoots the request while rising
        self.bp0 += (dt / (p.bp_build_tau_s + dt)) * (tgt - self.bp0)
      # else: still inside the cold onset dead-time — no pressure yet
    else:
      self._brake_cmd_frames = 0
      # release: pressure lingers (primed over-grab) unless a clean resume drive-off
      # lets the BCM dump it faster (resume_bleed_tau_s, task a)
      tau = min(p.bp_bleed_tau_s, p.resume_bleed_tau_s)
      self.bp0 += (dt / (tau + dt)) * (bp_target - self.bp0)

    # --- delivered acceleration ---------------------------------------------
    if self.bp0 > p.bp_seen:
      # hydraulic braking dominates; drive is blocked while pressure is up
      a_cmd = -(p.bp_decel_slope * self.bp0 + p.bp_decel_floor)
      # terminal phase: on a GENTLE approach the brake module eases as the horizon
      # recedes and the converter creeps, so the car rolls the last few m to the
      # line. An urgent terminal command (a tight stop) still brakes in full.
      if braking and self.v < p.idle_creep_speed and -cmd_accel < p.terminal_ease_max:
        a_cmd = a_cmd * p.terminal_release + p.idle_creep
    elif cmd_accel > 0.0 and self.bp0 <= p.launch_bp_block:
      slack = min(1.0, max(0.0, self.v / p.accel_lowspeed_mps))   # 0 at rest -> 1 by lowspeed
      gain = p.accel_gain_hi * (p.accel_creep_frac + (1.0 - p.accel_creep_frac) * slack)
      a_cmd = gain * cmd_accel
    else:
      a_cmd = -p.bp_decel_floor if self.v > 0.1 else 0.0  # coast drag

    # 1->2 upshift torque hole while accelerating through upshift_speed (task c)
    if cmd_accel > 0.0 and not self._upshifted and self.v >= p.upshift_speed:
      self._upshifted = True
      self._upshift_t = 0.0
    if self._upshifted and self._upshift_t < p.upshift_dip_s:
      a_cmd += p.upshift_dip
      self._upshift_t += dt

    # first-order actuator lag toward a_cmd
    alpha = dt / (p.accel_tau_s + dt)
    self.a += alpha * (a_cmd - self.a)

    # --- integrate -----------------------------------------------------------
    self.v = max(0.0, self.v + self.a * dt)
    self.dist += self.v * dt


# ---------------------------------------------------------------------------
# Command law  (transcribed from carcontroller.py; line refs to 96cff21cdd)
# ---------------------------------------------------------------------------
def brake_request(target: float, a_ego: float) -> float:
  """carcontroller._c1_brake_request (values.py:187-188 table + ease). The brake
  table's request for `target`, eased off while the car already brakes harder."""
  ease_max = max(CCP.C1_BRAKE_TEST_EASE, CCP.C1_BRAKE_EASE_PER_MPS2 * abs(target))
  ease = float(np.clip(CCP.C1_BRAKE_TEST_EASE_GAIN * (target - a_ego), 0.0, ease_max))
  return float(np.interp(target, CCP.C1_BRAKE_ACCEL_BP, CCP.C1_BRAKE_REQUEST_V)) + ease


class V40Long:
  """Reproduces carcontroller.py's per-frame longitudinal decision for the C1
  OP-braking / resume path (lines ~1660-1880). Not every full-stop sub-stage is
  modelled; the dominant ramp, onset, pre-charge prime and handoff floor are."""

  def __init__(self):
    self.c1_accel = 0.0
    self.ob_active = False          # in an OP braking episode
    self.ob_release = False
    self.pc_latch_frame: int | None = None
    self.pc_prime_frame: int | None = None
    self.pc_handoff_floor = 0.0
    self.frame = 0

  def _signal_precharge_accel(self, armed: bool, in_range: bool, hard_cancel: bool) -> float:
    """carcontroller.py:1656-1676 — arm/hold latch + ramped prime. Returns the
    (negative) held pre-pressure request, 0 when not priming."""
    if self.pc_latch_frame is None:
      if armed and in_range and not hard_cancel:
        self.pc_latch_frame = self.frame
    elif not in_range or hard_cancel:
      self.pc_latch_frame = None
    active = (self.pc_latch_frame is not None and
              (self.frame - self.pc_latch_frame) * DT_CTRL < CCP.C1_SIGNAL_PRECHARGE_LATCH_S)
    if not active:
      self.pc_latch_frame = None
      return 0.0
    ramp = min(1.0, max(0.0, (self.frame - self.pc_latch_frame) * DT_CTRL / CCP.C1_SIGNAL_PRECHARGE_RAMP_S))
    return CCP.C1_SIGNAL_PRECHARGE_ACCEL * ramp

  def update(self, v: float, a: float, plan_accel: float, stop_decel: float,
             signal_m: float, signal_need: float,
             pc_armed: bool, pc_in_range: bool, pc_hard_cancel: bool,
             lead_present: bool = False) -> tuple[float, float]:
    """One 100 Hz frame. Returns (c1_accel command, precharge_decel for plant).

    plan_accel : the longitudinal planner's accel request (m/s^2)
    stop_decel : volvo_stop_braking.StopDecel output for this frame (>=0)
    """
    self.frame += 1
    pc_accel = self._signal_precharge_accel(pc_armed, pc_in_range, pc_hard_cancel)
    priming = pc_accel < 0.0

    # op_want: the planner, or the stop-brake floor once a stop is committed
    op_want = plan_accel
    if stop_decel > 0.0:
      # C1_OP_STOP_BRAKE_FLOOR (values.py:553): never gentler than this once stopping
      op_want = min(op_want, -max(stop_decel, CCP.C1_OP_STOP_BRAKE_FLOOR))
    op_want = max(op_want, CCP.C1_OP_BRAKE_DEEP_MIN)          # -2.0 floor
    if priming:
      op_want = min(op_want, pc_accel)                        # carcontroller:1681

    braking = op_want < 0.0 or (self.ob_active and op_want < CCP.C1_LONG_ACCEL_MIN)

    if braking:
      self.ob_active = True
      onset = not (self.c1_accel < 0.0)                       # first braking frame
      target = op_want
      if onset:
        goal = float(np.interp(target, CCP.C1_BRAKE_ACCEL_BP, CCP.C1_BRAKE_REQUEST_V))
      else:
        goal = brake_request(target, a)
      # overshoot release limiter (carcontroller:1828, _c1_brake_release)
      if a < target - CCP.C1_OP_BRAKE_OVERSHOOT:
        self.ob_release = True
      elif a > target - CCP.C1_BRAKE_TEST_OVERSHOOT:
        self.ob_release = False
      if self.ob_release:
        goal = min(goal, 0.0)
      # jerk-limited ramp (carcontroller:1849)
      self.c1_accel = min(max(goal, self.c1_accel - CCP.C1_LONG_JERK_DOWN * DT_CTRL),
                          self.c1_accel + CCP.C1_LONG_JERK_UP * DT_CTRL)
      # pre-charge handoff floor + over-grab cap (carcontroller:1850-1855)
      if priming:
        self.pc_prime_frame = self.frame
        self.pc_handoff_floor = pc_accel
      elif self.pc_prime_frame is not None and \
           0 <= (self.frame - self.pc_prime_frame) * DT_CTRL < CCP.C1_SIGNAL_PRECHARGE_HANDOFF_S and \
           self.pc_handoff_floor < 0.0:
        self.c1_accel = min(self.c1_accel, self.pc_handoff_floor)   # don't ease above the prime
        if (signal_m - CCP.C1_SIGNAL_PRECHARGE_SETBACK_M > CCP.C1_SIGNAL_PRECHARGE_HANDOFF_FAR_M
            and signal_need < CCP.C1_SIGNAL_PRECHARGE_HANDOFF_URGENT):
          self.c1_accel = max(self.c1_accel, CCP.C1_SIGNAL_PRECHARGE_HANDOFF_CAP)
      if not braking:
        self.ob_active = False
    else:
      # drive / resume: ramp toward the clamped plan at JERK_UP (carcontroller:1864-1880)
      self.ob_active = False
      self.ob_release = False
      accel = min(max(plan_accel, CCP.C1_LONG_ACCEL_MIN), CCP.C1_LONG_ACCEL_MAX)
      if priming:
        accel = min(accel, pc_accel)
      # resume drive-off release (task a): no residual brake into the launch (carcontroller drive_off)
      if (CCP.C1_RESUME_RELEASE_SPEED > 0.0 and accel >= 0.0 and v < CCP.C1_RESUME_RELEASE_SPEED
          and not lead_present and not priming):
        accel = max(accel, 0.0)
        self.c1_accel = max(self.c1_accel, 0.0)
      # launch floor (task a): bridge the ~20-25 km/h upshift + planner-ease dip into clear road
      if (CCP.C1_LAUNCH_FLOOR_ACCEL > 0.0 and accel > 0.0 and not lead_present and
          CCP.C1_LAUNCH_FLOOR_MIN_SPEED <= v < CCP.C1_LAUNCH_FLOOR_MAX_SPEED):
        accel = max(accel, min(CCP.C1_LAUNCH_FLOOR_ACCEL, CCP.C1_LONG_ACCEL_MAX))
      self.c1_accel = min(max(accel, self.c1_accel - CCP.C1_LONG_JERK_DOWN * DT_CTRL),
                          self.c1_accel + CCP.C1_LONG_JERK_UP * DT_CTRL)

    precharge_decel = -pc_accel if priming else 0.0
    return self.c1_accel, precharge_decel


# ---------------------------------------------------------------------------
# Scenarios  (the test matrix)
# ---------------------------------------------------------------------------
@dataclass
class Scenario:
  name: str
  v0_kph: float
  dist_m: float              # distance to the stop line at t=0
  kind: str                  # 'signal' (mapped light, pre-charge) | 'model' (vision stop) | 'resume'
  setback_m: float = SB.SIGNAL_SETBACK_M
  lead: bool = False         # queued lead-car stop
  plan_cruise_accel: float = CCP.C1_LONG_ACCEL_MAX   # resume: planner's drive request


# Coast-then-brake planner (corpus-matched): real V40 stops coast, then brake
# firmly late (peak decel 2.3-2.8 m/s^2, median eff ~0.8), not a gentle constant
# decel from far out. OP commits to braking once the stop point is within the
# distance needed to stop at PLANNER_BRAKE_ACCEL (times a small onset margin).
# PBA=1.3 lands solo reds ~6.5 m and the long/gentle approach ~6.6 m (no longer
# braking early from far out), matching the real ~6.8 m across the 198-stop
# corpus. Peak decel stays ~1.4-1.7 m/s^2: OP-only is capped at C1_OP_BRAKE_DEEP_MIN
# (-2.0) and delivers ~0.78 of it, so it cannot reach the corpus's 2.3-2.8 peaks --
# those are camera/AEB-assisted braking, which is not in OP's command.
PLANNER_BRAKE_ACCEL = 1.3   # m/s^2, the comfortable decel the planner coasts toward
BRAKE_ONSET_MARGIN = 1.15   # start a touch before the bare comfortable distance


def run_stop(sc: Scenario, plant_params: V40PlantParams | None = None, max_s: float = 30.0):
  plant = V40Plant(sc.v0_kph / KPH, plant_params)
  ctrl = V40Long()
  sd = SB.StopDecel()
  n = int(max_s / DT_CTRL)
  trace = {k: np.zeros(n) for k in ("t", "v", "a", "cmd", "bp0", "decel_tgt", "horizon")}
  stopped_frame = None
  braking_latched = False
  for i in range(n):
    now_ns = int(i * DT_CTRL * 1e9)
    remaining = sc.dist_m - plant.dist          # true remaining distance to the stop line
    # A mapped-light stop the camera does not see visually: only the MAP (signal)
    # term fires (aims setback_m before the node). A vision stop: the model horizon
    # fires (STOP_LINE_MARGIN_M). Don't engage both or the 15 m margin dominates.
    if sc.kind == "signal":
      signal_m, model_horizon = remaining, None
    else:
      signal_m, model_horizon = 0.0, max(remaining, 0.01)
    # geometric need to stop setback_m before the node / at the model horizon
    need = SB.signal_stop_decel(plant.v, signal_m, sc.setback_m) if sc.kind == "signal" else \
        SB.stop_decel(plant.v, model_horizon, SB.STOP_LINE_MARGIN_M)
    # coast-then-brake commit: brake once the stop point is within comfortable braking distance
    stop_point = remaining - (sc.setback_m if sc.kind == "signal" else SB.STOP_LINE_MARGIN_M)
    brake_dist = plant.v ** 2 / (2. * PLANNER_BRAKE_ACCEL)
    if need > CCP.C1_OP_BRAKE_ENTER and stop_point <= brake_dist * BRAKE_ONSET_MARGIN:
      braking_latched = True
    full_stop = plant.v < CCP.C1_FULLSTOP_COMMIT_SPEED and remaining < 40.0
    # REAL stop-decel law — engaged only once OP has committed to the stop (the stop episode)
    stop_tgt = sd.update(now_ns, stop_braking=braking_latched and remaining > 0.2, v_ego=plant.v,
                         horizon_m=model_horizon,
                         signal_m=signal_m, full_stop=full_stop, setback_m=sc.setback_m)
    # pre-charge gating (signal stops only): primes DURING the coast, before the brake commits
    pc_armed = (sc.kind == "signal" and remaining > 0 and
                need >= CCP.C1_SIGNAL_PRECHARGE_MIN_DECEL)
    pc_in_range = sc.kind == "signal" and 0 < signal_m <= CCP.C1_SIGNAL_PRECHARGE_RANGE_M
    pc_cancel = sc.lead  # a close moving lead hard-cancels the prime
    plan_accel = -need if braking_latched else 0.0
    cmd, pc_decel = ctrl.update(plant.v, plant.a, plan_accel, stop_tgt, signal_m, need,
                                pc_armed, pc_in_range, pc_cancel)
    plant.step(cmd, pc_decel)
    for k, val in (("t", i * DT_CTRL), ("v", plant.v), ("a", plant.a), ("cmd", cmd),
                   ("bp0", plant.bp0), ("decel_tgt", stop_tgt), ("horizon", remaining)):
      trace[k][i] = val
    if plant.v < 0.05 and stopped_frame is None and i > 20:
      stopped_frame = i
      break
  end = stopped_frame or n - 1
  for k in trace:
    trace[k] = trace[k][:end + 1]
  gap = sc.dist_m - plant.dist                 # remaining distance to the line at stop (setback landed)
  return trace, gap


def resume_plan_accel(v: float, accel_max: float) -> float:
  """The longitudinal planner's drive request on a green-light resume, with the
  empirical 20-25 km/h ease measured on-road (bin fit: cmd_mean +0.43 there;
  bf@615.7-619 s) modelled explicitly so the benchmark grades the stall."""
  if 20.0 / KPH <= v < 25.0 / KPH:
    return 0.43
  return accel_max


def run_resume(sc: Scenario, plant_params: V40PlantParams | None = None, max_s: float = 25.0):
  plant = V40Plant(0.0, plant_params)
  plant.bp0 = 80.0  # held at a stop (BCM hydraulic hold), as in rlog bf@611
  # task a: a clean drive-off release (C1_RESUME_RELEASE_SPEED on) lets the BCM
  # dump its hold faster -> the modelled ceiling on cutting the launch dead-time.
  if CCP.C1_RESUME_RELEASE_SPEED > 0.0:
    plant.p.resume_bleed_tau_s = 0.22
  ctrl = V40Long()
  n = int(max_s / DT_CTRL)
  trace = {k: np.zeros(n) for k in ("t", "v", "a", "cmd", "bp0")}
  t30 = t50 = launch_lag = None
  for i in range(n):
    plan = resume_plan_accel(plant.v, sc.plan_cruise_accel)   # models the 20-25 planner-ease (task c)
    cmd, _ = ctrl.update(plant.v, plant.a, plan, 0.0, 0.0, 0.0, False, False, False, lead_present=False)
    plant.step(cmd, 0.0)
    for k, val in (("t", i * DT_CTRL), ("v", plant.v), ("a", plant.a), ("cmd", cmd), ("bp0", plant.bp0)):
      trace[k][i] = val
    if launch_lag is None and plant.v > 0.3:
      launch_lag = i * DT_CTRL
    if t30 is None and plant.v >= 30 / KPH:
      t30 = i * DT_CTRL
    if t50 is None and plant.v >= 50 / KPH:
      t50 = i * DT_CTRL
      break
  for k in trace:
    trace[k] = trace[k][:i + 1]
  return trace, dict(launch_lag=launch_lag, t30=t30, t50=t50)


MATRIX = [
  Scenario("solo red  35 km/h (signal)", 35, 55, "signal"),
  Scenario("solo red  45 km/h (signal)", 45, 80, "signal"),
  Scenario("solo red  50 km/h (signal)", 50, 95, "signal"),
  Scenario("solo red  60 km/h (signal)", 60, 130, "signal"),
  Scenario("firm stop   45 (signal)",    45, 58, "signal"),
  Scenario("long approach  50 (signal)", 50, 150, "signal"),
  Scenario("vision stop   45 (model)",   45, 70, "model"),
  Scenario("queued lead  40 km/h",       40, 55, "signal", lead=True),
  Scenario("resume 0->50 (green)",        0,  0, "resume"),
]


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------
SETBACK_TARGET_M = 4.5
SETBACK_TOL_M = 0.4


def jerk_rms(trace) -> float:
  if len(trace["a"]) < 3:
    return 0.0
  return float(np.sqrt(np.mean(np.diff(trace["a"]) ** 2)) / DT_CTRL)


CORPUS_NPZ = "/Users/aka/dev/rlogs/sim_corpus.npz"


def corpus_anchor():
  """Print the real-corpus anchor the plant is calibrated to, if the local cache
  (built from the archive + local rlogs) is present. Never needs the SSD."""
  import os
  if not os.path.exists(CORPUS_NPZ):
    print("  (corpus cache absent — run build_sim_corpus.py once with the archive mounted)")
    return
  d = np.load(CORPUS_NPZ, allow_pickle=True)
  stops, launch, brk = d["stop_events"], d["launch_events"], d["brake_pts"]
  v0, dist, eff = stops[:, 0], stops[:, 1], stops[:, 2]
  sel = (v0 >= 30) & (v0 < 60)
  cmd, aego = brk[:, 0], brk[:, 1]
  mid = (cmd >= -1.5) & (cmd < -0.6)
  op = (launch[:, 6] > 0.5) & (launch[:, 5] < 0.5)
  t30 = launch[op, 2]; t30 = t30[~np.isnan(t30)]
  print(f"  CORPUS ANCHOR ({len(d['route_meta'])} routes, {len(stops)} stops, {len(launch)} launches):")
  print(f"    stop eff-decel {np.median(eff[sel]):.2f} m/s^2, dist {np.median(dist[sel]):.0f} m (30-60 km/h); "
        f"brake delivery {np.median(aego[mid] / cmd[mid]):.2f}x; OP launch 0-30 {np.median(t30):.1f} s")


def _set_launch_fixes(on: bool):
  """Toggle the task-(a) launch improvements (for the before/after A/B)."""
  CCP.C1_LAUNCH_FLOOR_ACCEL = 1.1 if on else 0.0
  CCP.C1_RESUME_RELEASE_SPEED = (4 / KPH) if on else 0.0


def _land(gap: float) -> str:
  if abs(gap - SETBACK_TARGET_M) <= SETBACK_TOL_M:
    return "PASS"
  return "SHORT" if gap > SETBACK_TARGET_M + SETBACK_TOL_M else "OVER"


def grade():
  ppar = V40PlantParams()
  on_by_default = CCP.C1_LAUNCH_FLOOR_ACCEL > 0.0
  print(f"\n  V40 CLOSED-LOOP  (CCP: ACCEL_MAX={CCP.C1_LONG_ACCEL_MAX} JERK_UP={CCP.C1_LONG_JERK_UP} "
        f"LAUNCH_FLOOR={CCP.C1_LAUNCH_FLOOR_ACCEL} PRECHARGE={CCP.C1_SIGNAL_PRECHARGE_ACCEL} "
        f"SETBACK={SB.SIGNAL_SETBACK_M}m)")
  corpus_anchor()

  print("\n  STOPS  (braking path — the task-a launch tune does not touch it)")
  hdr = f"  {'scenario':<28} {'gap_m':>6} {'land':>5} {'peakDec':>7} {'peakBP0':>7} {'jerkRMS':>7}"
  print(hdr + "\n  " + "-" * (len(hdr) - 2))
  for sc in MATRIX:
    if sc.kind == "resume":
      continue
    tr, gap = run_stop(sc, ppar)
    print(f"  {sc.name:<28} {gap:6.2f} {_land(gap):>5} {-np.min(tr['a']):7.2f} "
          f"{np.max(tr['bp0']):7.0f} {jerk_rms(tr):7.1f}")
  print(f"  land target {SETBACK_TARGET_M}+-{SETBACK_TOL_M} m before the line; calibrated to the real")
  print("  precharge-flagged bf landing (~6.8 m at 6 m setback). SHORT = stopped too far back.")

  print("\n  RESUME 0->50 km/h  (before = task-a launch fixes OFF, after = ON)")
  rh = f"  {'config':<10} {'launch_lag':>10} {'0-30':>6} {'0-50':>6} {'peakA':>6} {'jerkRMS':>7}"
  print(rh + "\n  " + "-" * (len(rh) - 2))
  resume_sc = next(s for s in MATRIX if s.kind == "resume")
  for label, on in (("before", False), ("after", True)):
    _set_launch_fixes(on)
    tr, res = run_resume(resume_sc, V40PlantParams())
    ll = f"{res['launch_lag']:.2f}s" if res['launch_lag'] else "  -  "
    t30 = f"{res['t30']:.1f}s" if res['t30'] else "  -  "
    t50 = f"{res['t50']:.1f}s" if res['t50'] else "  -  "
    print(f"  {label:<10} {ll:>10} {t30:>6} {t50:>6} {np.max(tr['a']):+6.2f} {jerk_rms(tr):7.1f}")
  _set_launch_fixes(on_by_default)  # restore
  print("  'before' shows the modelled 20-25 km/h planner-ease + 1->2 upshift dip (task c);")
  print("  'after' = launch floor bridges the dip + clean drive-off release cuts the dead-time.\n")


if __name__ == "__main__":
  grade()
