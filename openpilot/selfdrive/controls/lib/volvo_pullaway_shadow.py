"""Volvo V40 green-light pull-away, SHADOW ONLY: nothing is sent. In a stock ACC hold this logs when an automatic pull-away
would go on StarPilot's green-light advisory (starpilotLongitudinalPlan.departureAlertKind 1, which runs only with the Green
Light Alert setting on), and how that compares with the driver's own Resume.

The advisory is a one-shot: it fires once per stop and stays up for 3 s (departure_alert.DURATION_NS). On routes 70/71 it was
right 1 time in 4 (late by 3.2 s once, a missed green, and a false one at a give-way with no light), so it may only move the
car once these logs, checked against the video, show no false one over ~20 real light stops.

Events (dicts, the caller logs them):
  green      the advisory came up in a hold: hold_s since the hold began, the lead it saw
  would_go   GO_DELAY_S after it, still held with no lead within LEAD_CLEAR_M, no pedal, the driver attentive (once a hold)
  no_go      the advisory's 3 s passed without a would_go, with the last reasons it was blocked
  model_release  the driving model's raw stop (modelV2.action.shouldStop) cleared in the hold for the first time, set
             before: the timing the advisory is built on, logged even if the driver's Resume comes first (route 7b hold 1:
             the model cleared 0.4 s before the Resume, so no advisory fired). Re-sets after it count as flickers
  planner_release  the planner's stop (longitudinalPlan.shouldStop) cleared in the hold for the first time, after it had been
             set PLANNER_ARM_S: route 7f cleared it 0.13/0.14 s after the green (video), 0.3-0.9 s before the model's raw stop and
             before the driver's Resume (+0.54/+0.45 s), and kept it set through a queued hold (90-136 s). Set's own ~0.1 s
             blip at the start of every hold (7f at 163.84/447.34 s) isn't one (planner_blips). Re-sets after it count as
             planner_flickers (7f event 3: back on at +1.74 s)
  planner_would_go  the planner's stop then stayed clear PLANNER_GO_S (once a hold): ~0.4 s after the green, about a
             driver's own Resume. Logged with what would block an automatic pull-away, but nothing blocks the log
  hold_end   how the hold ended (driver_resume / driver_gas / acc_off / moved) and the timings against green, would_go, the
             model's release and the planner's
"""
from dataclasses import dataclass, field

GO_DELAY_S = 1.0     # the advisory still up and the car still held this long after it came up
GREEN_S = 3.0        # how long the advisory stays up (departure_alert.DURATION_NS)
LEAD_CLEAR_M = 15.0  # no lead (radar or vision, moving or not) closer than this
MIN_LOGGED_HOLD_S = 1.0
PLANNER_ARM_S = 0.5  # the planner's stop set this long in the hold before its clearing counts as a release (Set's blip: 0.1 s)
PLANNER_GO_S = 0.25  # then clear this long: planner_would_go


@dataclass
class _Hold:
  t0: float
  green_t: float | None = None
  would_go_t: float | None = None
  no_go_logged: bool = False
  blocked: list = field(default_factory=list)
  resume_t: float | None = None
  model_stop_seen: bool = False
  model_stop: bool = False
  model_release_t: float | None = None
  model_flickers: int = 0
  planner_stop: bool = False
  planner_set_t: float | None = None  # the planner's stop set since (in this hold)
  planner_clear_t: float | None = None  # clear since, once released
  planner_release_t: float | None = None
  planner_would_go_t: float | None = None
  planner_flickers: int = 0
  planner_blips: int = 0


def driver_attentive(dms) -> bool:
  """driverMonitoringState -> attentive: a face seen and not distracted. visionPolicyState.isDistracted alone is False
  whenever no face is detected (policy.py needs faceProb > 0.7 for it), so a hidden or missing face must not count."""
  vision = dms.visionPolicyState
  return bool(vision.faceDetected and not vision.isDistracted)


def _rel(t: float | None, since: float | None) -> float | None:
  return None if t is None or since is None else round(t - since, 2)


class VolvoPullawayShadow:
  def __init__(self):
    self.hold: _Hold | None = None

  @property
  def would_go(self) -> bool:
    """True from would_go until the hold ends (what an actuating version would ask the car side for)."""
    return self.hold is not None and self.hold.would_go_t is not None

  def update(self, t: float, holding: bool, green: bool, lead_present: bool, lead_d: float, brake: bool, gas: bool,
             attentive: bool, resume_pressed: bool, acc_enabled: bool, model_stop: bool = False,
             planner_stop: bool = False) -> list[dict]:
    events: list[dict] = []
    hold = self.hold
    if hold is None:
      if holding:
        self.hold = _Hold(t0=t)
      return events

    if not holding:
      outcome = ("acc_off" if not acc_enabled else "driver_gas" if gas else
                 "driver_resume" if hold.resume_t is not None else "moved")
      if t - hold.t0 >= MIN_LOGGED_HOLD_S or hold.green_t is not None:
        events.append({"ev": "hold_end", "hold_s": round(t - hold.t0, 2), "outcome": outcome,
                       "green_s": _rel(hold.green_t, hold.t0), "would_go_s": _rel(hold.would_go_t, hold.t0),
                       "resume_after_green_s": _rel(hold.resume_t, hold.green_t),
                       "resume_after_would_go_s": _rel(hold.resume_t, hold.would_go_t),
                       "model_release_s": _rel(hold.model_release_t, hold.t0), "model_flickers": hold.model_flickers,
                       "green_after_model_release_s": _rel(hold.green_t, hold.model_release_t),
                       "resume_after_model_release_s": _rel(hold.resume_t, hold.model_release_t),
                       "planner_release_s": _rel(hold.planner_release_t, hold.t0),
                       "planner_would_go_s": _rel(hold.planner_would_go_t, hold.t0),
                       "planner_flickers": hold.planner_flickers, "planner_blips": hold.planner_blips,
                       "model_release_after_planner_release_s": _rel(hold.model_release_t, hold.planner_release_t),
                       "green_after_planner_release_s": _rel(hold.green_t, hold.planner_release_t),
                       "resume_after_planner_release_s": _rel(hold.resume_t, hold.planner_release_t),
                       "resume_after_planner_would_go_s": _rel(hold.resume_t, hold.planner_would_go_t)})
      self.hold = None
      return events

    if resume_pressed and hold.resume_t is None:
      hold.resume_t = t
    if model_stop:
      if hold.model_release_t is not None and not hold.model_stop:
        hold.model_flickers += 1
      hold.model_stop_seen = True
    elif hold.model_stop and hold.model_release_t is None:
      hold.model_release_t = t
      events.append({"ev": "model_release", "hold_s": round(t - hold.t0, 2), "lead": bool(lead_present),
                     "lead_d": round(lead_d, 1) if lead_present else None, "green_before": hold.green_t is not None,
                     "resume_before": hold.resume_t is not None})
    hold.model_stop = model_stop
    lead_near = lead_present and lead_d < LEAD_CLEAR_M
    events += self._planner(t, hold, planner_stop, lead_present, lead_d, lead_near, brake, gas, attentive)
    if green and hold.green_t is None:
      hold.green_t = t
      events.append({"ev": "green", "hold_s": round(t - hold.t0, 2), "lead": bool(lead_present),
                     "lead_d": round(lead_d, 1) if lead_present else None, "resume_before": hold.resume_t is not None})
    if hold.green_t is not None and hold.would_go_t is None and not hold.no_go_logged:
      since = t - hold.green_t
      if since >= GREEN_S:
        hold.no_go_logged = True
        events.append({"ev": "no_go", "hold_s": round(t - hold.t0, 2), "blocked": hold.blocked})
      elif since >= GO_DELAY_S:
        hold.blocked = [why for why, bad in (("lead", lead_near), ("brake", brake), ("gas", gas),
                                             ("inattentive", not attentive), ("resume_pressed", hold.resume_t is not None))
                        if bad]
        if not hold.blocked:
          hold.would_go_t = t
          events.append({"ev": "would_go", "hold_s": round(t - hold.t0, 2), "after_green_s": round(since, 2),
                         "lead": bool(lead_present), "lead_d": round(lead_d, 1) if lead_present else None})
    return events

  @staticmethod
  def _planner(t, hold, planner_stop, lead_present, lead_d, lead_near, brake, gas, attentive) -> list[dict]:
    events = []
    if planner_stop:
      if not hold.planner_stop:
        hold.planner_set_t = t
        if hold.planner_release_t is not None:
          hold.planner_flickers += 1
      hold.planner_clear_t = None
    elif hold.planner_stop:
      if hold.planner_release_t is not None:
        hold.planner_clear_t = t
      elif hold.planner_set_t is not None and t - hold.planner_set_t >= PLANNER_ARM_S:
        hold.planner_release_t = hold.planner_clear_t = t
        events.append({"ev": "planner_release", "hold_s": round(t - hold.t0, 2), "lead": bool(lead_present),
                       "lead_d": round(lead_d, 1) if lead_present else None, "green_before": hold.green_t is not None,
                       "resume_before": hold.resume_t is not None, "model_released_before": hold.model_release_t is not None,
                       "gas": bool(gas)})
      else:
        hold.planner_blips += 1
    hold.planner_stop = planner_stop
    if (hold.planner_would_go_t is None and hold.planner_clear_t is not None and
        t - hold.planner_clear_t >= PLANNER_GO_S - 1e-6):
      hold.planner_would_go_t = t
      blocked = [why for why, bad in (("lead", lead_near), ("brake", brake), ("gas", gas), ("inattentive", not attentive),
                                      ("resume_pressed", hold.resume_t is not None)) if bad]
      events.append({"ev": "planner_would_go", "hold_s": round(t - hold.t0, 2),
                     "after_planner_release_s": round(t - hold.planner_release_t, 2), "blocked": blocked,
                     "lead": bool(lead_present), "lead_d": round(lead_d, 1) if lead_present else None,
                     "model_released_before": hold.model_release_t is not None})
    return events
