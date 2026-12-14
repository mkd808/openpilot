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
  hold_end   how the hold ended (driver_resume / driver_gas / acc_off / moved) and the timings against green and would_go
"""
from dataclasses import dataclass, field

GO_DELAY_S = 1.0     # the advisory still up and the car still held this long after it came up
GREEN_S = 3.0        # how long the advisory stays up (departure_alert.DURATION_NS)
LEAD_CLEAR_M = 15.0  # no lead (radar or vision, moving or not) closer than this
MIN_LOGGED_HOLD_S = 1.0


@dataclass
class _Hold:
  t0: float
  green_t: float | None = None
  would_go_t: float | None = None
  no_go_logged: bool = False
  blocked: list = field(default_factory=list)
  resume_t: float | None = None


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
             attentive: bool, resume_pressed: bool, acc_enabled: bool) -> list[dict]:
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
                       "resume_after_would_go_s": _rel(hold.resume_t, hold.would_go_t)})
      self.hold = None
      return events

    if resume_pressed and hold.resume_t is None:
      hold.resume_t = t
    lead_near = lead_present and lead_d < LEAD_CLEAR_M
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
