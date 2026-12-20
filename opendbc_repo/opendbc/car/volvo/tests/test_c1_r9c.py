# Routes 9c/9d (handoff 0.51/0.52), closed loop: the real CarController with volvo_c1.h validating every frame (test_c1_long's
# takeover bench).
import pytest

from opendbc.car import DT_CTRL
from opendbc.car.volvo.values import CarControllerParams
from opendbc.car.volvo.carcontroller import CarController
from opendbc.car.volvo.tests.test_c1_long import ECM3_ENG, ECM3_ENG_HOLD, FSM4, Tko, lib, logs_of, tko_to_hold

CCP = CarControllerParams


@pytest.fixture
def takeover_flags(monkeypatch):
  import opendbc.car.volvo.carcontroller as carcontroller
  flags = (CCP.C1_OP_STOP_BRAKE_FLAG, CCP.C1_OP_FULLSTOP_FLAG, CCP.C1_OP_BRAKE_FLAG, CCP.C1_OP_TAKEOVER_FLAG)
  monkeypatch.setattr(carcontroller.os.path, "exists", lambda path: path in flags)


def tko_settled_hold(tko):
  """OP's own takeover hold, the ECM in its b9 hold long enough for OP's Resume (route 99 L2 gate), no stop signal."""
  tko_to_hold(tko)
  for _ in range(CCP.C1_TKO_ECM_HOLD_MIN_FRAMES + 20):
    tko.step(cam="standby", v=0., ecm3=ECM3_ENG_HOLD, hold=True, accel=-0.4)


def pressed(tko, bus):
  return sum(1 for _, d, b in tko.drive.cancels if b == bus and d[7] & 0x20)


def test_takeover_op_resume_is_a_full_burst(takeover_flags):
  # route 9c at 487.717: the green light's Resume in OP's takeover hold went out as 1 frame per bus (the burst's first frame
  # set c1_tko_go_frame, which _c1_tko_resume_ready then refused), and the ECM kept its hold. The driver's 10-frame press
  # and 9d's 30-frame stock-hold burst were both accepted
  tko = Tko()
  tko_settled_hold(tko)
  car, cam = 0, 0
  for _ in range(60):
    tko.step(cam="standby", v=0., ecm3=ECM3_ENG_HOLD, hold=True, accel=-0.4, cruise_resume=True)
    car += pressed(tko, 0)
    cam += pressed(tko, 2)
  assert car == CCP.C1_RESUME_HOLD_FRAMES and cam >= CCP.C1_RESUME_HOLD_FRAMES, (car, cam)  # every frame passed the panda
  assert tko.drive.cc.c1_tko_go_frame is not None and lib.get_controls_allowed()


def test_takeover_op_resume_burst_stops_when_the_ecm_lets_go(takeover_flags):
  # the ECM taking the press (b9 -> a1, 9d: +0.20 s) ends the burst: the panda allows OP's Resume only in the ECM's hold
  tko = Tko()
  tko_settled_hold(tko)
  car = 0
  for i in range(40):
    ecm3 = ECM3_ENG_HOLD if i < 10 else ECM3_ENG
    tko.step(cam="standby", v=0., ecm3=ecm3, hold=True, accel=-0.4, cruise_resume=True)
    car += pressed(tko, 0)
  assert 0 < car <= 11, car


def test_takeover_op_resume_burst_stops_on_the_brake(takeover_flags):
  tko = Tko()
  tko_settled_hold(tko)
  car = 0
  for i in range(40):
    tko.step(cam="standby", v=0., ecm3=ECM3_ENG_HOLD, hold=True, accel=-0.4, cruise_resume=True, brake=i >= 10,
             strict=False)
    car += pressed(tko, 0)
  assert 0 < car <= 10, car


def test_takeover_op_resume_one_burst_per_press_window(takeover_flags):
  # still one burst: the ECM keeping its hold (C1_TKO_RELEASE_MAX_FRAMES) doesn't start a second one inside the rearm time
  tko = Tko()
  tko_settled_hold(tko)
  car = 0
  for _ in range(CCP.C1_RESUME_REARM_FRAMES - 10):
    tko.step(cam="standby", v=0., ecm3=ECM3_ENG_HOLD, hold=True, accel=-0.4, cruise_resume=True)
    car += pressed(tko, 0)
  assert car == CCP.C1_RESUME_HOLD_FRAMES, car


def test_stop_latch_never_arms_at_a_standstill(takeover_flags, monkeypatch):
  # route 9c at 487.47: the green cleared the stop signal in OP's hold and the "dropped mid-stop" latch armed at -0.0 km/h,
  # keeping OP's stop on (up to C1_OP_STOP_LATCH_FRAMES) into the green. The latch is for a dropout while still rolling
  logs = logs_of(monkeypatch)
  tko = Tko()
  cc = tko.drive.cc
  tko_to_hold(tko)  # stopped and held with the stop signal on
  for _ in range(100):
    tko.step(cam="standby", v=0., ecm3=ECM3_ENG_HOLD, hold=True, accel=-0.4, stop_braking=False)
  assert cc.c1_ob_latch_frame is None and not cc.c1_ob_stop
  assert not any("stop latched" in m for m in logs), [m for m in logs if "latch" in m]


def test_stop_latch_still_arms_while_rolling(takeover_flags, monkeypatch):
  # route 83 at 515.3 s (the latch's reason): the signal dropping at 21 km/h mid-stop still latches
  logs = logs_of(monkeypatch)
  tko = Tko()
  cc = tko.drive.cc
  for _ in range(100):
    tko.step(v=30.)
  for _ in range(40):
    tko.step(v=6., accel=-1.5, stop_braking=True, stop_decel=1.5)
  assert cc.c1_ob_active and cc.c1_ob_stop
  tko.step(v=5.9, accel=-1.5, stop_braking=False)
  assert cc.c1_ob_latch_frame is not None and cc.c1_ob_stop
  assert sum("stop latched at 21.2 km/h" in m for m in logs) == 1, [m for m in logs if "latch" in m]
  assert CCP.C1_OP_STOP_LATCH_MIN_SPEED * 3.6 <= 1.0 and CCP.C1_OP_STOP_LATCH_FRAMES * DT_CTRL == 6.


# Handoff 0.52 F / 0.53: the SpeedTarget stop curve (C1_SPEED_TARGET_FLAG). OP's brake-mode 0x280 byte 5 was the speed less
# 15 km/h, 0 from 15 km/h on (9c S3 / 9d S1: BrakePress0 kept rising while it was 0-3)

KPH = 1 / 3.6
st = CarController.c1_stop_speed_target


def test_speed_target_stays_up_at_15kph_with_room():
  # (a) 15 km/h, 8.7 m to the stop point (stopDecel 1.0): the plain target is 0, the curve ~10 km/h
  v = 15 * KPH
  assert max(v - CCP.C1_BRAKE_TARGET_DROP, 0.) == 0.
  assert 9. < st(v, 1.0) < 12.


def test_speed_target_reaches_zero_only_at_the_end():
  # (b) a 1.0 m/s^2 stop from 25 km/h: the target falls with the distance left and is 0 only in the last ~1.2-2 m
  a, v, d, dt, prev, zero_at = 1.0, 25 * KPH, (25 * KPH) ** 2 / 2.0, 0.01, None, None
  while v > 0.05:
    kph = st(v, v ** 2 / (2 * d))
    assert prev is None or kph <= prev + 1e-6
    if kph == 0. and zero_at is None:
      zero_at = d
    prev = kph
    v, d = v - a * dt, d - v * dt
  assert zero_at is not None and CCP.C1_ST_FINAL_M <= zero_at <= 1.7, zero_at


def test_speed_target_never_below_the_plain_one():
  # the panda's floor is speed - 17 (max of its samples): never under speed - 15
  for v_kph in range(0, 60, 3):
    for decel in (0., 0.3, 1.0, 2.0, 4.0):
      assert st(v_kph * KPH, decel) >= max(v_kph - 15, 0) - 1e-6


@pytest.fixture
def st_flags(monkeypatch):
  import opendbc.car.volvo.carcontroller as carcontroller
  flags = (CCP.C1_OP_STOP_BRAKE_FLAG, CCP.C1_OP_FULLSTOP_FLAG, CCP.C1_OP_BRAKE_FLAG, CCP.C1_OP_TAKEOVER_FLAG,
           CCP.C1_SPEED_TARGET_FLAG)
  monkeypatch.setattr(carcontroller.os.path, "exists", lambda path: path in flags)


def stop_approach(tko, decel_of_v, v0=25., v1=4., **kwargs):
  """OP's solo stop from v0 to v1 km/h at ~1 m/s^2 with stopDecel = decel_of_v(v); returns [(v km/h, byte 5)] of OP's 0x280s
  to the car while it brakes (every one already accepted by volvo_c1.h in Drive.step)."""
  out = []
  for _ in range(100):
    tko.step(v=30.)
  v = v0 * KPH
  while v > v1 * KPH:
    tko.step(v=v, accel=-1.0, stop_braking=True, stop_decel=decel_of_v(v), **kwargs)
    out += [(v * 3.6, d[5]) for a, d, b in tko.drive.long_sends if a == FSM4 and b == 0 and (d[6] & 0x3) == 0]
    v -= 0.01
  return out


def test_speed_target_closed_loop_accepted_and_up_at_15kph(st_flags):
  # (a)+(c) on the panda, the camera active: every 0x280 accepted; > 0 at 15 km/h with 8.7 m left (the plain one: 0)
  tko = Tko()
  rows = stop_approach(tko, lambda v: 1.0)
  assert rows and lib.get_controls_allowed()
  at15 = [b5 for v, b5 in rows if 14.5 <= v <= 15.5]
  assert at15 and min(at15) > 0 and all(b5 >= max(int(round(v - 15)), 0) for v, b5 in rows), at15


def test_speed_target_in_the_takeover_accepted(st_flags):
  # (c) the takeover (tko_to_hold's sequence: OP's stop with the camera active, its cancel, then its standby from 21.6 km/h
  # down): every 0x280 on the takeover's template accepted by volvo_c1_tko_mode_ok, byte 5 above the plain target
  tko = Tko()
  cc = tko.drive.cc
  for _ in range(100):
    tko.step(v=30.)
  for _ in range(40):
    tko.step(v=6., accel=-1.5, stop_braking=True, stop_decel=1.5, a_ego=-1.2)
  for _ in range(20):
    tko.step(cam="standby", v=6., accel=-1.5, stop_braking=True, stop_decel=1.5, a_ego=-1.2)
  assert cc.c1_tko_standby and cc.c1_tko_scoped
  rows = []
  for i in range(30):
    v = 6. - i * 0.07
    tko.step(cam="standby", v=v, accel=-1.0, stop_braking=True, stop_decel=1.5, a_ego=-1.2)
    rows += [(v * 3.6, d[5]) for a, d, b in tko.drive.long_sends if a == FSM4 and b == 0 and (d[6] & 0x3) == 0]
  assert rows and lib.get_controls_allowed()
  assert any(b5 > max(int(round(v - 15)), 0) for v, b5 in rows), rows


def test_speed_target_off_without_its_flag(takeover_flags):
  tko = Tko()
  rows = stop_approach(tko, lambda v: 1.0)
  assert rows and all(b5 == max(int(round(v - 15)), 0) for v, b5 in rows), rows[:5]


def test_speed_target_late_stop_falls_back_for_good(st_flags, monkeypatch):
  # (d) stopDecel reaching C1_ST_LATE_DECEL: the plain target from that frame to the end of the stop, even if it eases again
  logs = logs_of(monkeypatch)
  tko = Tko()
  rows = stop_approach(tko, lambda v: 2.0 if v > 18 * KPH else 0.8)
  late = [(v, b5) for v, b5 in rows if v < 18]
  assert late and all(b5 == max(int(round(v - 15)), 0) for v, b5 in late), late[:5]
  assert sum("volvo_c1_speed_target late" in m for m in logs) == 1


def test_speed_target_plain_with_a_lead(st_flags):
  tko = Tko()
  rows = stop_approach(tko, lambda v: 1.0, lead=True)
  assert all(b5 == max(int(round(v - 15)), 0) for v, b5 in rows), rows[:5]


def test_speed_target_over_braking_is_not_late(st_flags, monkeypatch):
  # 9c S3 (8.1 m short): stopDecel 1.9-2.0 from 31 km/h while the car already did -1.1...-2.6. Not late: the curve stays
  logs = logs_of(monkeypatch)
  tko = Tko()
  rows = stop_approach(tko, lambda v: 1.95, a_ego=-1.5)
  assert not any("volvo_c1_speed_target late" in m for m in logs)
  assert any(b5 > max(int(round(v - 15)), 0) for v, b5 in rows if v < 25), rows[-5:]
