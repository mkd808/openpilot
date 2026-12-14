from openpilot.selfdrive.controls.lib.volvo_pullaway_shadow import GO_DELAY_S, GREEN_S, LEAD_CLEAR_M, VolvoPullawayShadow

DT = 0.05


def step(holding=True, green=False, lead=False, lead_d=50., brake=False, gas=False, attentive=True, resume=False, acc=True):
  return (holding, green, lead, lead_d, brake, gas, attentive, resume, acc)


def run(steps):
  shadow = VolvoPullawayShadow()
  out = []
  for i, s in enumerate(steps):
    for ev in shadow.update(i * DT, *s):
      out.append((round(i * DT, 2), ev))
  return out, shadow


def n(seconds, **kw):
  return [step(**kw)] * int(round(seconds / DT))


def by(events, name):
  return [ev for _, ev in events if ev["ev"] == name]


def test_would_go_one_second_after_the_green_with_nothing_ahead():
  events, shadow = run(n(2.) + n(GREEN_S, green=True) + n(1., resume=True) + n(0.2, holding=False))
  (go,) = by(events, "would_go")
  assert abs(go["after_green_s"] - GO_DELAY_S) < DT + 1e-6 and go["hold_s"] > 2.
  assert not by(events, "no_go")
  (end,) = by(events, "hold_end")
  assert end["outcome"] == "driver_resume" and end["would_go_s"] is not None
  assert end["resume_after_would_go_s"] > 0 and end["resume_after_green_s"] > end["resume_after_would_go_s"]


def test_never_without_the_green():
  events, shadow = run(n(10.) + n(0.2, holding=False))
  assert not by(events, "would_go") and not by(events, "green") and not shadow.would_go
  assert by(events, "hold_end")[0]["outcome"] == "moved"


def test_a_near_lead_blocks_it_a_far_one_doesnt():
  events, _ = run(n(1.) + n(GREEN_S + 0.1, green=True, lead=True, lead_d=LEAD_CLEAR_M - 1))
  assert not by(events, "would_go") and by(events, "no_go")[0]["blocked"] == ["lead"]
  events, _ = run(n(1.) + n(GREEN_S, green=True, lead=True, lead_d=LEAD_CLEAR_M + 5))
  assert by(events, "would_go")


def test_blocked_by_a_pedal_or_an_inattentive_driver():
  for kw, why in ((dict(brake=True), "brake"), (dict(gas=True), "gas"), (dict(attentive=False), "inattentive")):
    events, _ = run(n(1.) + n(0.5, green=True) + n(GREEN_S, green=True, **kw))
    assert not by(events, "would_go") and why in by(events, "no_go")[0]["blocked"], kw


def test_goes_late_once_the_block_clears_within_the_advisory():
  events, _ = run(n(1.) + n(1.5, green=True, attentive=False) + n(1., green=True))
  (go,) = by(events, "would_go")
  assert 1.5 <= go["after_green_s"] < GREEN_S


def test_not_after_the_driver_already_pressed_resume():
  events, _ = run(n(1.) + n(0.5, green=True) + n(0.1, green=True, resume=True) + n(GREEN_S, green=True))
  assert not by(events, "would_go") and "resume_pressed" in by(events, "no_go")[0]["blocked"]


def test_once_per_hold_and_reset_by_the_next():
  steps = n(1.) + n(GREEN_S, green=True) + n(1.) + n(0.2, holding=False) + n(1.) + n(GREEN_S, green=True) + n(0.2, holding=False)
  events, _ = run(steps)
  assert len(by(events, "would_go")) == 2 and len(by(events, "hold_end")) == 2


def test_acc_off_ends_the_hold():
  events, shadow = run(n(1.) + n(GREEN_S, green=True) + [step(holding=False, acc=False)])
  assert by(events, "hold_end")[0]["outcome"] == "acc_off" and not shadow.would_go


def _dms(face, distracted):
  from openpilot.cereal import log
  dms = log.DriverMonitoringState.new_message()
  dms.visionPolicyState.faceDetected = face
  dms.visionPolicyState.isDistracted = distracted
  return dms


def test_driver_attentive_reads_the_real_schema():
  # route 7b: controlsd read dms.isDistracted, which driverMonitoringState doesn't have, and the shadow disabled itself
  from openpilot.selfdrive.controls.lib.volvo_pullaway_shadow import driver_attentive
  assert driver_attentive(_dms(True, False))
  assert not driver_attentive(_dms(True, True))
  assert not driver_attentive(_dms(False, False))  # no face: isDistracted stays False, but that isn't attentive
