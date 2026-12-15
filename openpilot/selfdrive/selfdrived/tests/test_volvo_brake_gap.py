import pytest

from openpilot.selfdrive.selfdrived.volvo_brake_gap import BrakeGapWarning, HOLD_S, STOP_HANDOFF_HOLD_S, StopHandoffAlert, stopping_decel

DT = 0.01
# route 00000016 at 126 s: 40 km/h, OP wants -0.94 but only its -0.48 coast goes out, stopped car 58 m ahead
RED_LIGHT = {'long_active': True, 'v_ego': 11.1, 'desired_accel': -0.94, 'output_accel': -0.48, 'lead_present': True, 'd_rel': 58., 'v_rel': -11.1}


def run(seconds: float, **frame) -> bool:
  warning = BrakeGapWarning()
  fired = False
  for i in range(round(seconds / DT)):
    fired = warning.update(i * DT, **frame)
  return fired


def test_stopping_decel():
  assert stopping_decel(58., -11.1) == pytest.approx(11.1 ** 2 / (2 * 54.))
  assert stopping_decel(20., 0.) == 0. and stopping_decel(20., 2.) == 0.
  assert stopping_decel(3., -2.) == pytest.approx(4.)  # inside the standoff: 0.5 m floor


def test_fires_approaching_stopped_car_after_hold():
  assert not run(HOLD_S - 0.05, **RED_LIGHT)
  assert run(HOLD_S + 0.05, **RED_LIGHT)


@pytest.mark.parametrize("change", [
  {'long_active': False},
  {'v_ego': 2.0},  # walking pace
  {'output_accel': -0.68, 'desired_accel': -1.46},  # OP braking off: the camera's early braking (route 13 at 157.7 s)
  {'output_accel': -2.0, 'op_braking': True},  # the camera is braking: its own request went out
  {'desired_accel': -1.2, 'output_accel': -1.25, 'op_braking': True},  # OP's own braking already gives what it wants
  {'desired_accel': -0.6},  # OP only wants gentle coasting
  {'lead_present': False},
  {'v_rel': 0.5},  # lead pulling away
  {'d_rel': 25., 'v_rel': -2.0},  # closing slowly: coasting is enough (route 16 at 304-309 s)
])
def test_quiet(change):
  assert not run(2.0, **{**RED_LIGHT, **change})


def test_fires_when_op_braking_is_not_enough():
  # step 2b: OP brakes at its ~-1.0 limit (request -1.25) but wants -2.0 with a stopped car close ahead
  assert run(HOLD_S + 0.05, **{**RED_LIGHT, 'desired_accel': -2.0, 'output_accel': -1.25, 'd_rel': 35., 'op_braking': True})


def test_restarts_hold_when_condition_breaks():
  warning = BrakeGapWarning()
  t = 0.
  for _ in range(20):
    assert not warning.update(t, **RED_LIGHT)
    t += DT
  assert not warning.update(t, **{**RED_LIGHT, 'output_accel': -1.5})
  for _ in range(round(HOLD_S / DT) - 1):
    t += DT
    assert not warning.update(t, **RED_LIGHT)


# route 0000002e at 190.4 s: OP braked for a stop sign down to 10.5 km/h and still wanted -1.85; its Cancel was ignored
STOP_HANDOFF = {'long_active': True, 'v_ego': 10.5 / 3.6, 'desired_accel': -1.85, 'stop_braking': True}


def run_handoff(seconds: float, **frame) -> bool:
  alert = StopHandoffAlert()
  fired = False
  for i in range(round(seconds / DT)):
    fired = alert.update(i * DT, **frame)
  return fired


def test_brake_alert_at_the_stop_handoff():
  assert not run_handoff(STOP_HANDOFF_HOLD_S - 0.05, **STOP_HANDOFF)
  assert run_handoff(STOP_HANDOFF_HOLD_S + 0.05, **STOP_HANDOFF)


@pytest.mark.parametrize("change", [
  {'stop_braking': False},  # slowing for a lead or a limit: the camera's stop, or no stop at all
  {'v_ego': 20 / 3.6},  # above 15 km/h OP still brakes for the stop itself
  {'v_ego': 1 / 3.6},  # stopped
  {'desired_accel': -0.2},  # OP doesn't really want to stop
  {'long_active': False},  # ACC off: the driver has it
])
def test_no_brake_alert(change):
  assert not run_handoff(2.0, **{**STOP_HANDOFF, **change})


def test_full_stop_alerts_only_when_the_stop_stalls():
  # route 0000003f at 161.6 s: with OP full stop on, OP finishes the stop; the alert waits for a stall (not slowing)
  assert not run_handoff(3.0, **STOP_HANDOFF, full_stop=True, a_ego=-1.5)
  assert not run_handoff(0.9, **STOP_HANDOFF, full_stop=True, a_ego=0.)
  assert run_handoff(1.1, **STOP_HANDOFF, full_stop=True, a_ego=0.)  # at 162-167 s it crawled at 8.5 km/h


def run_stop(frames, **frame):
  alert, fired = StopHandoffAlert(), []
  for i, f in enumerate(frames):
    fired.append(alert.update(i * DT, **{**STOP_HANDOFF, 'v_ego': 0., 'full_stop': True, **frame, **f}))
  return fired


def test_full_stop_holds_without_the_alert():
  # C2: stopped and held, openpilot engaged: no BRAKE (the stop signal may end while held)
  frames = [{}] * 60 + [{'brake_hold': True}] * 1000 + [{'brake_hold': True, 'stop_braking': False}] * 500
  assert not any(run_stop(frames))


def test_full_stop_alerts_when_the_hold_goes():
  assert run_stop([{}] * 60 + [{'brake_hold': True}] * 100 + [{'stop_braking': False}])[-1]


def test_full_stop_alerts_when_no_hold_comes():
  fired = run_stop([{}] * 250)
  assert not fired[190] and fired[210]


def test_no_alert_when_the_driver_goes():
  assert not any(run_stop([{}] * 60 + [{'brake_hold': True}] * 100 + [{'long_active': False}] * 50))


def test_full_stop_handoff_alerts_at_the_standstill():
  # without the hold (C1_FULLSTOP_HOLD off) OP cancels at the standstill: hold the brake at once
  assert run_handoff(0.05, **{**STOP_HANDOFF, 'v_ego': 0.}, full_stop=True, full_stop_hold=False)


def test_hold_brake_alert_only_when_stopped():
  from openpilot.selfdrive.selfdrived.volvo_brake_gap import hold_brake_alert
  assert hold_brake_alert(0., True)  # stopped at the line: "Hold the Brake"
  assert not hold_brake_alert(10 / 3.6, True)  # still rolling: BRAKE!
  assert not hold_brake_alert(0., False)


def test_tap_brake_alert_follows_the_car_sides_file(tmp_path):
  from openpilot.selfdrive.selfdrived.volvo_brake_gap import TAP_BRAKE_MAX_AGE_S, TapBrakeAlert
  path = tmp_path / "volvo_c1_tap_brake"
  alert = TapBrakeAlert(str(path))
  assert not alert.active(100.)  # no file: no alert
  path.write_text("100.000")  # the car side's start, CLOCK_MONOTONIC
  assert alert.active(100.) and alert.active(100. + TAP_BRAKE_MAX_AGE_S - 0.1)
  assert alert.active(99.9996)  # read back within the same ms: the rounded start may lead `now`
  assert not alert.active(100. + TAP_BRAKE_MAX_AGE_S + 0.1)  # a stale file (a crashed card) never shows it
  path.write_text("")
  assert not alert.active(100.)  # half-written
  path.unlink()
  assert not alert.active(100.)
