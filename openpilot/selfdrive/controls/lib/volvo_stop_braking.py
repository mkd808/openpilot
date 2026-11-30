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
