"""Volvo V40 step 5 phase B: is OP's planner slowing for a stop (a stop sign, a red light), not a lead or a limit?

On the V40 OP only brakes while its plan follows a lead (hudControl.leadBraking), so a stop the FSM ignores is only
coasted to. With the opt-in "OP Braking for stops" toggle the car side may also brake while this says the plan is
for a stop. Two Starpilot signals count, each only while fresh:
  - conditional experimental mode switched to experimental for a stop (reason cem_stop): the model sees a stop
    ahead (route 7c7d3d5e5ff31d51/0000002c: about 55-60 m before a stop sign, 6 s before the driver braked)
  - Force Stop (Enhanced Stops) is forcing a stop (a confirmed stop sign or light): its episode is running
"""

FRESH_NS = 500_000_000
CEM_STOP_REASON = 'cem_stop'


def fresh(sm, service: str, now_ns: int) -> bool:
  try:
    return bool(sm.seen[service] and sm.valid[service] and 0 <= now_ns - int(sm.logMonoTime[service]) <= FRESH_NS)
  except (KeyError, TypeError, ValueError):
    return False


def stop_braking_requested(cem_fresh: bool, cem_experimental: bool, cem_reason: str,
                           force_stop_fresh: bool, force_stop_episode_ns: int) -> bool:
  cem_stop = cem_fresh and cem_experimental and cem_reason == CEM_STOP_REASON
  force_stop = force_stop_fresh and force_stop_episode_ns > 0
  return bool(cem_stop or force_stop)


def from_sm(sm, now_ns: int) -> bool:
  try:
    cem = sm['slcState'].conditionalMode
    plan = sm['starpilotLongitudinalPlan']
    return stop_braking_requested(fresh(sm, 'slcState', now_ns), bool(cem.experimental), str(cem.reason),
                                  fresh(sm, 'starpilotLongitudinalPlan', now_ns), int(plan.forceStopEpisodeMonoTime))
  except (AttributeError, KeyError, TypeError, ValueError):
    return False


# Steady stop braking (route 0000002e: OP started 47-79 m out where a steady -0.9..-1.6 would do, but braked gently,
# then firmer near the line, still at 12-13 km/h there: it felt late). The model's planned path over its 10 s horizon
# ends at the stop (standstill_clear_horizon), STOP_LINE_MARGIN_M past where the driver stopped on that route, so the
# decel that stops at the line is v^2 / 2 (horizon - margin). Kept HOLD_S when the horizon drops out near the line.
# The brake module builds pressure 1.3-2.4 s after OP's request (routes 28-2f), so the distance the car covers in
# BRAKE_DELAY_S at the current speed doesn't count: the steady decel is firmer from the start (stop 2 of route
# 0000002e: 1.33 instead of 1.11) and the car reaches the line slower.
STOP_LINE_MARGIN_M = 15.0
MIN_STOP_DISTANCE_M = 5.0
BRAKE_DELAY_S = 1.0
HOLD_NS = 1_000_000_000


def stop_decel(v_ego: float, horizon_m: float | None) -> float:
  if horizon_m is None or v_ego <= 0.:
    return 0.
  return v_ego ** 2 / (2. * max(horizon_m - STOP_LINE_MARGIN_M - v_ego * BRAKE_DELAY_S, MIN_STOP_DISTANCE_M))


class StopDecel:
  """The steady decel for the current stop, held briefly when the model's horizon is missing; 0 outside a stop."""
  def __init__(self):
    self.value = 0.
    self.at_ns = 0

  def update(self, now_ns: int, stop_braking: bool, v_ego: float, horizon_m: float | None) -> float:
    if not stop_braking:
      self.value, self.at_ns = 0., 0
      return 0.
    decel = stop_decel(v_ego, horizon_m)
    if decel > 0.:
      self.value, self.at_ns = decel, now_ns
    elif now_ns - self.at_ns > HOLD_NS:
      self.value = 0.
    return self.value
