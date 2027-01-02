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
GRAVITY = 9.81


def grade_to_accel(grade_pct: float) -> float:
  """Along-road gravity accel for a road grade in percent (+uphill resists)."""
  return GRAVITY * np.sin(np.arctan(grade_pct / 100.0))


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
  # Torque-converter stall multiplication (TG-81SC): under a commanded-accel launch the
  # converter multiplies engine torque most near stall and decays to 1.0 by the coupling
  # speed. This is what lets the automatic pull away AGAINST a grade -- without it the
  # model can't leave a standstill on a hill, yet c3 (2027-01-02, +8% uphill) measured
  # aEgo +0.8..+1.2 at 0.3-1.0 km/h with the PA-capped +0.96 command. conv_stall_mult is
  # calibrated to that: delivered ~1.7 m/s^2 -> net ~+0.9 after the 0.81 grade. Applied
  # only to a positive (drive) command, so it leaves the braking/stop calibration intact.
  conv_stall_mult: float = 1.75     # stall torque multiplication at v=0 (decays to 1.0)
  conv_couple_mps: float = 10.0 / KPH  # converter ~locked by here (~10 km/h)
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

  def __init__(self, v0: float, p: V40PlantParams | None = None, grade_accel: float = 0.0):
    self.p = p or V40PlantParams()
    self.v = float(v0)
    self.a = 0.0      # powertrain/brake accel (the actuator state)
    self.a_net = 0.0  # net accel the body/wheels see = a - grade (the measured aEgo)
    self.bp0 = 0.0
    self.dist = 0.0
    self._brake_cmd_frames = 0  # consecutive frames of braking command (onset timer)
    self._upshifted = False     # 1->2 upshift torque-hole already fired
    self._upshift_t = 0.0       # time elapsed inside the torque hole
    # Road grade as an along-road gravity accel (m/s^2): +uphill resists, -downhill
    # assists. g*sin(atan(grade)). Measured on c3 (2027-01-02) at the light where the
    # resume stalled: GPS alt +8.26 % = +0.81 m/s^2, IMU hold-gravity long. axis -0.89.
    self.grade_accel = float(grade_accel)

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
      # converter stall torque multiplication: under a commanded-accel launch (throttle
      # applied) the converter multiplies torque most near stall and decays to 1.0 by the
      # coupling speed. This REPLACES the idle-creep slack (accel_creep_frac, which models
      # a no-throttle creep, not a commanded pull-away): it is what lets the auto leave a
      # standstill against a grade. Calibrated to c3 (+8% hill): 0.95*1.85*0.96 = 1.69 ->
      # net +0.88 after the 0.81 m/s^2 grade, matching the measured aEgo at launch.
      couple = min(1.0, max(0.0, self.v / p.conv_couple_mps))
      conv = p.conv_stall_mult * (1.0 - couple) + 1.0 * couple
      a_cmd = p.accel_gain_hi * conv * cmd_accel
    else:
      a_cmd = -p.bp_decel_floor if self.v > 0.1 else 0.0  # coast drag

    # 1->2 upshift torque hole while accelerating through upshift_speed (task c)
    if cmd_accel > 0.0 and not self._upshifted and self.v >= p.upshift_speed:
      self._upshifted = True
      self._upshift_t = 0.0
    if self._upshifted and self._upshift_t < p.upshift_dip_s:
      a_cmd += p.upshift_dip
      self._upshift_t += dt

    # road grade: gravity always acts along the road (+uphill subtracts from the
    # delivered accel). It is a force on the body, not an actuator command, so it
    # is applied after the powertrain term and is NOT subject to the actuator lag.
    # first-order actuator lag toward a_cmd
    alpha = dt / (p.accel_tau_s + dt)
    self.a += alpha * (a_cmd - self.a)
    self.a_net = self.a - self.grade_accel

    # --- integrate -----------------------------------------------------------
    self.v = max(0.0, self.v + self.a_net * dt)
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
  grade_pct: float = 0.0     # road grade (%), + uphill; resume stall scenarios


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


# ---------------------------------------------------------------------------
# Pull-away authority envelope + the PROPOSED uphill-safe resume fix
# ---------------------------------------------------------------------------
# The V40 green/Resume drive-off does NOT use the general OP drive path (traction up
# to VOLVO_C1_LONG_TRACTION_MAX=186 / +2.0). The first few km/h run the panda's
# dedicated pull-away state machine (opendbc/safety/modes/volvo_c1.h), whose drive
# request is hard-capped at VOLVO_C1_PA_REQ_MAX=12 counts = +0.96 m/s^2. Once the
# override spoof has pushed the car past the camera's stopping bit (~C1_PA_SPOOF_MAX_KPH
# = 5.5 km/h) the camera "clears its stopping bit (it drives itself)" (carcontroller.py:
# 2148) and the general drive path (C1_LONG_ACCEL_MAX=1.6, launch floor) takes over.
# Measured on c3 (2027-01-02) at the uphill light: ccAccel pinned at +0.96 from 0 to
# 5.8 km/h, then jumped to +1.51 at the handoff -- so the launch authority ceiling
# below ~6 km/h is a PANDA limit, not C1_LONG_ACCEL_MAX. On an +8% hill +0.96 nets
# only +0.15 m/s^2 there: the crawl the driver reacted to by gassing (at 6.3 km/h).
PA_HANDOFF_KPH = 6.0   # camera clears its stopping bit ~here (measured 5.8); PA -> general path

# ---- PROPOSED fix knobs (sim-local; not yet in values.py / carcontroller) -----
# Uphill-safe resume proposals this benchmark grades. They would land in
# CarControllerParams, read by carcontroller.py's pull-away / drive path. All default
# OFF so the "before" reproduces today's car exactly.
# (1) Raise the PA ceiling to the panda's own pull-away traction headroom
#     (VOLVO_C1_PA_TRACTION_MAX=100 ~= +1.07). REQUIRES A PANDA FLASH and buys only
#     ~+0.11 m/s^2 in the 0-6 km/h crawl -- shown so the small ceiling gain is explicit.
# (2) Grade-compensated launch floor: once past the PA handoff (general drive path,
#     traction 186 available) raise C1_LAUNCH_FLOOR_ACCEL by the grade accel so the NET
#     launch on a hill matches flat ground (clamped to C1_LONG_ACCEL_MAX). Python-only.
# (3) Anti-rollback drive-off gate: do not dump the last of the holding brake until a
#     positive wheel tick is seen (slower bleed until v>ROLLBACK_V), so a steep-grade
#     handoff cannot roll the car backward in the brake->drive gap. Python-only.
GRADE_HOLD_MIN = 0.35      # m/s^2 along-road (~3.6 %): grade fixes arm only above this
PA_TRACTION_CEIL = 100 / 93.0  # VOLVO_C1_PA_TRACTION_MAX / (93 counts per m/s^2) ~= 1.07
FIX_PA_CEILING_FLASH = False    # (1) needs panda flash
FIX_GRADE_LAUNCH_FLOOR = False  # (2)
FIX_ANTIROLLBACK = False        # (3)
ROLLBACK_V = 0.3 / KPH     # wheel-movement threshold that confirms the car is going forward


PA_REQ_MAX_STOCK = 12   # pre-flash panda VOLVO_C1_PA_REQ_MAX (+0.96 m/s^2)


def pullaway_req_max(v: float, grade_accel: float = 0.0) -> float:
  """The pull-away request ceiling (m/s^2) below the handoff speed. Pre-flash the panda
  caps the request at 12 counts (+0.96); the flash (FIX_PA_CEILING_FLASH) lifts it to
  CCP.C1_PA_REQ_MAX (13 / +1.04), still under the panda's traction cap PA_TRACTION_CEIL
  (+1.07). Above PA_HANDOFF_KPH the camera drives itself and the general path takes over."""
  if v * KPH >= PA_HANDOFF_KPH:
    return 1e3  # handed off to the general drive path
  counts = CCP.C1_PA_REQ_MAX if FIX_PA_CEILING_FLASH else PA_REQ_MAX_STOCK
  return min(PA_TRACTION_CEIL, counts * 0.08)  # the 0x280 traction also caps at 100/93


def resume_plan_accel(v: float, accel_max: float) -> float:
  """The longitudinal planner's drive request on a green-light resume, with the
  empirical 20-25 km/h ease measured on-road (bin fit: cmd_mean +0.43 there;
  bf@615.7-619 s) modelled explicitly so the benchmark grades the stall."""
  if 20.0 / KPH <= v < 25.0 / KPH:
    return 0.43
  return accel_max


def run_resume(sc: Scenario, plant_params: V40PlantParams | None = None, max_s: float = 25.0,
               grade_accel: float = 0.0):
  grade_accel = grade_accel or grade_to_accel(sc.grade_pct)
  plant = V40Plant(0.0, plant_params, grade_accel=grade_accel)
  # Held at the stop by the BCM hydraulic hold. Seeded to the c3 (2027-01-02) uphill
  # light where the resume stalled: "volvo_c1_hold end ... p0 150" -> BrakePress0=150.
  plant.bp0 = 150.0
  # task a: a clean drive-off release (C1_RESUME_RELEASE_SPEED on) lets the BCM dump
  # its hold faster -> the modelled ceiling on cutting the launch dead-time. (3) The
  # anti-rollback gate holds the last of the pressure until a forward wheel tick.
  if CCP.C1_RESUME_RELEASE_SPEED > 0.0:
    plant.p.resume_bleed_tau_s = 0.22
  ctrl = V40Long()
  n = int(max_s / DT_CTRL)
  trace = {k: np.zeros(n) for k in ("t", "v", "a", "anet", "cmd", "bp0", "env")}
  t6 = t30 = t50 = launch_lag = None
  stalled = False  # net accel went <=0 inside the launch (the hill stall / rollback risk)
  for i in range(n):
    v = plant.v
    plan = resume_plan_accel(v, sc.plan_cruise_accel)   # models the 20-25 planner-ease (task c)
    # (2) grade-compensated launch floor (general drive path, after the PA window):
    #     raise the floor by the grade accel so the NET launch matches flat ground.
    if FIX_GRADE_LAUNCH_FLOOR and grade_accel > 0.0 and CCP.C1_LAUNCH_FLOOR_ACCEL > 0.0 and \
       CCP.C1_GRADE_FLOOR_MIN_SPEED <= v < CCP.C1_GRADE_FLOOR_MAX_SPEED:
      # mirrors carcontroller.py: across the wide grade window hold base+grade, clamped to C1_LONG_ACCEL_MAX
      floor = CCP.C1_LAUNCH_FLOOR_ACCEL + min(grade_accel, CCP.C1_GRADE_FLOOR_MAX_ADD)
      plan = max(plan, min(floor, CCP.C1_LONG_ACCEL_MAX))
    elif FIX_GRADE_LAUNCH_FLOOR and CCP.C1_LAUNCH_FLOOR_ACCEL > 0.0 and \
       CCP.C1_LAUNCH_FLOOR_MIN_SPEED <= v < CCP.C1_LAUNCH_FLOOR_MAX_SPEED:
      plan = max(plan, min(CCP.C1_LAUNCH_FLOOR_ACCEL, CCP.C1_LONG_ACCEL_MAX))  # flat: the base 18-28 bridge
    cmd, _ = ctrl.update(v, plant.a, plan, 0.0, 0.0, 0.0, False, False, False, lead_present=False)
    # the panda pull-away envelope caps the drive-off request until the window hands
    # the car back (~31 km/h); this is the +0.96 ceiling measured on c3.
    env = pullaway_req_max(v, grade_accel)
    if cmd > 0.0:
      cmd = min(cmd, env)
    # (3) anti-rollback: keep a touch of holding pressure (slower bleed) ONLY while the car would actually sag backward
    #     (net accel <= 0 at near-standstill on a grade) -- once drive overcomes the grade it releases, so a clean launch
    #     carries no extra lag. The plant clamps v>=0, so this models the safety hold without a spurious timing penalty.
    if FIX_ANTIROLLBACK and v < ROLLBACK_V and grade_accel >= GRADE_HOLD_MIN and plant.a_net <= 0.0:
      plant.p.resume_bleed_tau_s = max(plant.p.resume_bleed_tau_s, 0.35)
    elif CCP.C1_RESUME_RELEASE_SPEED > 0.0:
      plant.p.resume_bleed_tau_s = 0.22
    plant.step(cmd, 0.0)
    if i * DT_CTRL > 0.3 and v > 0.2 and plant.a_net <= 0.0:
      stalled = True
    for k, val in (("t", i * DT_CTRL), ("v", plant.v), ("a", plant.a), ("anet", plant.a_net),
                   ("cmd", cmd), ("bp0", plant.bp0), ("env", env)):
      trace[k][i] = val
    if launch_lag is None and plant.v > 0.3:
      launch_lag = i * DT_CTRL
    if t6 is None and plant.v >= 6 / KPH:
      t6 = i * DT_CTRL
    if t30 is None and plant.v >= 30 / KPH:
      t30 = i * DT_CTRL
    if t50 is None and plant.v >= 50 / KPH:
      t50 = i * DT_CTRL
      break
  for k in trace:
    trace[k] = trace[k][:i + 1]
  return trace, dict(launch_lag=launch_lag, t6=t6, t30=t30, t50=t50, stalled=stalled)


# ---------------------------------------------------------------------------
# Lead-following green resume: a lead car ahead pulls away from the stop and the
# V40 follows under the planner's headway control. The three launch fixes (grade
# floor, anti-rollback, drive-off release) ALL gate on `not lead_present` in
# carcontroller.py, so with a lead they yield entirely to the headway planner --
# this harness verifies that yield (crisp match, never closing inside the gap).
# ---------------------------------------------------------------------------
LEAD_START_GAP_M = 5.0     # bumper gap at the stop (typical queue)
LEAD_ACCEL = 1.3           # m/s^2 the lead pulls away with (moderate city pace)
LEAD_CRUISE_KPH = 32.0     # the lead settles here
HEADWAY_T = 1.6            # s desired time gap
HEADWAY_MIN_M = 4.0        # standstill following gap (the "safe distance" floor)
HEADWAY_K_GAP = 0.35       # 1/s  proportional on gap error
HEADWAY_K_V = 0.9          # proportional on closing speed


def headway_plan_accel(gap: float, v_ego: float, v_lead: float) -> float:
  """A simple linear ACC headway law (stands in for longitudinalPlan): hold
  HEADWAY_MIN_M + HEADWAY_T*v_ego behind the lead, matching its speed."""
  d_des = HEADWAY_MIN_M + HEADWAY_T * v_ego
  plan = HEADWAY_K_GAP * (gap - d_des) + HEADWAY_K_V * (v_lead - v_ego)
  return float(np.clip(plan, CCP.C1_LONG_ACCEL_MIN, CCP.C1_LONG_ACCEL_MAX))


def run_resume_lead(grade_pct: float = 0.0, max_s: float = 25.0):
  """Lead-following green resume. Returns trace + dict(launch_lag, t30, max_lead_gap_m,
  min_gap_m, closed_inside). The lead starts LEAD_START_GAP_M ahead, both at rest, and
  pulls away at LEAD_ACCEL to LEAD_CRUISE_KPH. lead_present=True the whole time, so the
  launch floor / drive-off release / anti-rollback all yield to the headway planner."""
  grade_accel = grade_to_accel(grade_pct)
  plant = V40Plant(0.0, grade_accel=grade_accel)
  plant.bp0 = 150.0
  if CCP.C1_RESUME_RELEASE_SPEED > 0.0:
    plant.p.resume_bleed_tau_s = 0.22
  ctrl = V40Long()
  v_lead, x_lead, x_ego = 0.0, LEAD_START_GAP_M, 0.0
  n = int(max_s / DT_CTRL)
  trace = {k: np.zeros(n) for k in ("t", "v", "vlead", "gap", "cmd", "anet")}
  launch_lag = t30 = None
  max_gap = LEAD_START_GAP_M
  min_gap = LEAD_START_GAP_M
  for i in range(n):
    v_lead = min(LEAD_CRUISE_KPH / KPH, v_lead + LEAD_ACCEL * DT_CTRL)
    x_lead += v_lead * DT_CTRL
    gap = x_lead - x_ego
    plan = headway_plan_accel(gap, plant.v, v_lead)
    # lead_present=True -> carcontroller gates OFF the launch floor, drive-off release and
    # anti-rollback; the request is the headway planner's, capped only by the PA envelope 0-6.
    cmd, _ = ctrl.update(plant.v, plant.a, plan, 0.0, 0.0, 0.0, False, False, False, lead_present=True)
    env = pullaway_req_max(plant.v, grade_accel)
    if cmd > 0.0:
      cmd = min(cmd, env)
    plant.step(cmd, 0.0)
    x_ego += plant.v * DT_CTRL
    gap = x_lead - x_ego
    max_gap = max(max_gap, gap)
    if plant.v > 0.2:  # only count the gap floor once moving (ignore the initial standstill gap)
      min_gap = min(min_gap, gap)
    for k, val in (("t", i * DT_CTRL), ("v", plant.v), ("vlead", v_lead), ("gap", gap),
                   ("cmd", cmd), ("anet", plant.a_net)):
      trace[k][i] = val
    if launch_lag is None and plant.v > 0.3:
      launch_lag = i * DT_CTRL
    if t30 is None and plant.v >= 30 / KPH:
      t30 = i * DT_CTRL
    if v_lead >= LEAD_CRUISE_KPH / KPH - 1e-6 and abs(plant.v - v_lead) < 0.3 and i * DT_CTRL > 2:
      break
  for k in trace:
    trace[k] = trace[k][:i + 1]
  closed_inside = min_gap < HEADWAY_MIN_M - 0.5  # closed inside the safe standstill gap (with a small tolerance)
  return trace, dict(launch_lag=launch_lag, t30=t30, max_lead_gap_m=max_gap,
                     min_gap_m=min_gap, closed_inside=closed_inside)


# ---------------------------------------------------------------------------
# Short-stop -> gas-creep to the line -> green resume. OP solo reds land ~SHORT_STOP_GAP_M
# short ([[v40-solo-red-stop-shortfall]]); the driver creeps up on the gas. The creep-hold
# (C1_CREEP_HOLD_FLAG, carstate) keeps OP a clean override through that low-speed creep (NOT
# the 0.30 s gas-relatch bridge), so on gas-lift at the line OP re-holds and the green resume
# burst still fires. This models the MOTION; the engage/disengage itself is a carstate decision
# verified in test_c1_gas_relatch.py (creep-hold: sustained creep stays engaged; off: disengages).
SHORT_STOP_GAP_M = 6.8     # how far short the solo red lands (corpus ~6.8 m at 6 m setback)
CREEP_ACCEL = 0.30         # m/s^2 gentle driver creep on the gas
CREEP_TARGET_KPH = 5.0     # the creep tops out here (under C1_CREEP_HOLD_MAX_SPEED = 8 km/h)
CREEP_STOP_BEFORE_M = 0.5  # the driver eases off and lets it roll to ~this short of the line


def run_short_stop_creep_resume(grade_pct: float = 0.0, creep_hold: bool = True, max_s: float = 30.0):
  """Drive short-stop gap -> gas-creep to the line -> green resume. Returns the short gap, the
  creep distance/time, the peak creep speed (must stay under the 8 km/h creep cap), whether OP
  stayed engaged through the creep, and the subsequent green-resume 0-30. The creep is the DRIVER's
  gas (a simple kinematic roll), so it is modelled directly, not through the OP command path. With
  creep_hold False a sustained creep disengages OP after 0.30 s (carstate) -> no auto-resume."""
  target = SHORT_STOP_GAP_M - CREEP_STOP_BEFORE_M    # roll to ~0.5 m short of the line
  v_top = CREEP_TARGET_KPH / KPH
  v, dist, t = 0.0, 0.0, 0.0
  v_peak = 0.0
  while t < max_s:
    brake_d = v * v / (2. * 0.6)                      # ease off within comfortable braking of the target
    # the driver holds a gentle NET creep on the gas, pressing harder on a grade (grade is compensated by the foot)
    a = (CREEP_ACCEL if (target - dist > brake_d and v < v_top) else -0.6)
    v = max(0.0, v + a * DT_CTRL)
    dist += v * DT_CTRL
    v_peak = max(v_peak, v)
    t += DT_CTRL
    if dist >= target - 0.05 and v < 0.05 and t > 0.5:
      break
  # green resume from the line: OP re-holds (the creep kept it engaged) then launches -> green burst.
  resume_sc = (next(s for s in MATRIX if s.kind == "resume" and s.grade_pct > 0) if grade_pct > 0
               else next(s for s in MATRIX if s.kind == "resume"))
  _, rres = run_resume(resume_sc, V40PlantParams())
  return dict(short_gap_m=SHORT_STOP_GAP_M, creep_dist_m=dist, creep_time_s=t, creep_peak_kph=v_peak * KPH,
              reached_line_m=SHORT_STOP_GAP_M - (target - dist), engaged_through_creep=creep_hold,
              resume_t30=rres["t30"], resume_lag=rres["launch_lag"])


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
  Scenario("resume 0->50 (+8% uphill)",   0,  0, "resume", grade_pct=8.26),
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


def _set_grade_fixes(on: bool, with_flash: bool = False):
  """Toggle the PROPOSED uphill-safe resume fixes for the before/after A/B. The
  Python-only fixes (2)(3) arm on `on`; the panda-flash ceiling (1) only with_flash."""
  global FIX_PA_CEILING_FLASH, FIX_GRADE_LAUNCH_FLOOR, FIX_ANTIROLLBACK
  FIX_GRADE_LAUNCH_FLOOR = FIX_ANTIROLLBACK = on
  FIX_PA_CEILING_FLASH = on and with_flash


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

  print("\n  SOLO RESUME 0->50 km/h  (no lead; PA request panda-capped 0-6 km/h, then the drive path)")
  rh = f"  {'config':<26} {'launch_lag':>10} {'0-6':>5} {'0-30':>6} {'0-50':>6} {'netPk':>6} {'stall':>6}"
  print(rh + "\n  " + "-" * (len(rh) - 2))
  flat_sc = MATRIX[[i for i, s in enumerate(MATRIX) if s.kind == "resume"][0]]
  hill_sc = next(s for s in MATRIX if s.kind == "resume" and s.grade_pct > 0)

  def _row(label, sc):
    tr, res = run_resume(sc, V40PlantParams())
    ll = f"{res['launch_lag']:.2f}s" if res['launch_lag'] else "  -  "
    fmt = lambda k, stall="  -  ": (f"{res[k]:.1f}s" if res[k] else stall)
    print(f"  {label:<26} {ll:>10} {fmt('t6'):>5} {fmt('t30','STALL'):>6} {fmt('t50'):>6} "
          f"{np.max(tr['anet']):+6.2f} {('YES' if res['stalled'] else 'no'):>6}")

  _set_launch_fixes(True); _set_grade_fixes(False)
  _row("flat  (launch fixes on)", flat_sc)
  _row("+8% hill  before", hill_sc)
  _set_grade_fixes(True, with_flash=False)
  _row("+8% hill  after (py #2+#3)", hill_sc)
  _set_grade_fixes(True, with_flash=True)
  _row("+8% hill  after +panda(#1)", hill_sc)
  _set_grade_fixes(False); _set_launch_fixes(on_by_default)  # restore
  print(f"  grade +8.26% = {grade_to_accel(8.26):+.2f} m/s^2 resist (c3 2027-01-02 uphill light).")
  print("  py #2+#3: grade floor holds the request near +1.6 from the 6 km/h handoff through 30+ km/h")
  print("  (no 20-25 sag); anti-rollback holds the brake on the hill until a forward tick. +panda(#1):")
  print("  PA_REQ_MAX 12->13 lifts the 0-6 km/h crawl to the +1.07 safe ceiling. Uphill 0-30 stays")
  print("  delivery-bound (~0.95x of +1.6, minus 0.81 grade); sub-11 s needs a higher ceiling (AEB-adj).")

  print("\n  LEAD-FOLLOW RESUME  (lead pulls away at +1.3 -> 32 km/h; launch fixes YIELD to headway)")
  lh = f"  {'config':<26} {'launch_lag':>10} {'0-30':>6} {'maxGap':>7} {'minGap':>7} {'safe?':>6}"
  print(lh + "\n  " + "-" * (len(lh) - 2))

  def _lrow(label, grade_pct, stock):
    if stock:
      _set_launch_fixes(False); _set_grade_fixes(False)
    else:
      _set_launch_fixes(True); _set_grade_fixes(True, with_flash=True)
    tr, res = run_resume_lead(grade_pct)
    _set_launch_fixes(on_by_default); _set_grade_fixes(False)
    ll = f"{res['launch_lag']:.2f}s" if res['launch_lag'] else "  -  "
    t30 = f"{res['t30']:.1f}s" if res['t30'] else "  -  "
    print(f"  {label:<26} {ll:>10} {t30:>6} {res['max_lead_gap_m']:6.1f}m {res['min_gap_m']:6.1f}m "
          f"{('OK' if not res['closed_inside'] else 'CLOSE'):>6}")

  _lrow("flat   stock baseline", 0.0, True)
  _lrow("flat   unified tune", 0.0, False)
  _lrow("+8%    stock baseline", 8.26, True)
  _lrow("+8%    unified tune", 8.26, False)
  print(f"  safe following floor = {HEADWAY_MIN_M:.0f} m + {HEADWAY_T:.1f} s*v; maxGap = largest gap opened on")
  print("  departure (crisp match keeps it small), minGap = closest approach (must stay >= the floor).")
  print("  With a lead the launch floor / drive-off release / anti-rollback all gate OFF (not lead_present),")
  print("  so stock and unified both track the headway planner -- identical feel, never closing inside.")

  print("\n  SHORT-STOP CREEP-TO-LINE -> GREEN RESUME  (creep-hold keeps OP engaged through the gas creep)")
  ch = f"  {'config':<26} {'shortGap':>8} {'creep_d':>7} {'creep_t':>7} {'peakKph':>7} {'engaged':>8} {'resume0-30':>10}"
  print(ch + "\n  " + "-" * (len(ch) - 2))
  for label, grade_pct, creep in (("flat  creep-hold ON", 0.0, True), ("flat  creep-hold OFF", 0.0, False),
                                   ("+8%   creep-hold ON", 8.26, True)):
    r = run_short_stop_creep_resume(grade_pct, creep_hold=creep)
    eng = "yes" if r["engaged_through_creep"] else "NO(diseng)"
    t30 = f"{r['resume_t30']:.1f}s" if (r["engaged_through_creep"] and r["resume_t30"]) else "needs Resume"
    print(f"  {label:<26} {r['short_gap_m']:6.1f}m {r['creep_dist_m']:6.1f}m {r['creep_time_s']:6.1f}s "
          f"{r['creep_peak_kph']:6.1f} {eng:>8} {t30:>10}")
  print("  solo reds land ~6.8 m short; the driver creeps to the line on the gas (peak < 8 km/h creep cap).")
  print("  creep-hold ON: OP stays a clean override the whole creep -> on gas-lift it re-holds and the green")
  print("  resume auto-fires. OFF (today): the sustained creep disengages OP after 0.30 s -> a manual Resume is")
  print("  needed and the auto-resume burst is lost. (Engage/disengage verified in test_c1_gas_relatch.py.)\n")


if __name__ == "__main__":
  grade()
