# Handoff 0.59: the 0x280 byte 5 pre-fill (C1_PREFILL_B5_FLAG). The stock camera counts byte 5 down to 0-9 km/h over the ~1 s
# before its hydraulic flag (v40-logs 0d/19/08) and gets BrakePress0 0.34-0.47 s after it; OP sent the camera's cruising
# value, then the speed - 15 from its flag on (1.46-3.67 s). volvo_c1.h lets byte 5 under its 17 km/h floor only inside
# VOLVO_C1_PREFILL_*.
import pytest

from opendbc.can import CANPacker
from opendbc.car import DT_CTRL
from opendbc.car.volvo.eucd_params import LongMode
from opendbc.car.volvo.values import CarControllerParams
from opendbc.car.volvo.tests.test_c1_long import (DBC, FSM2, FSM2_DRIVE, FSM4, FSM4_ACTIVE, Tko, lib, logs_of, mode_msg, packet,
                                                   request)

CCP = CarControllerParams
KPH = 1 / 3.6
CAM_B5 = FSM4_ACTIVE[5]  # the camera's byte 5 in Tko's drive (29)
BASE_FLAGS = (CCP.C1_OP_STOP_BRAKE_FLAG, CCP.C1_OP_FULLSTOP_FLAG, CCP.C1_OP_BRAKE_FLAG, CCP.C1_OP_TAKEOVER_FLAG)


def flags_fixture(monkeypatch, extra=()):
  import opendbc.car.volvo.carcontroller as carcontroller
  flags = BASE_FLAGS + tuple(extra)
  monkeypatch.setattr(carcontroller.os.path, "exists", lambda path: path in flags)


@pytest.fixture
def pf_on(monkeypatch):
  flags_fixture(monkeypatch, (CCP.C1_PREFILL_B5_FLAG,))


@pytest.fixture
def pf_off(monkeypatch):
  flags_fixture(monkeypatch)


def approach(tko, pre_s=1.5, v0=35., lead=False, pressure_after_s=None, brake_s=1.5):
  """OP's solo stop at ~v0 km/h: coasting (-0.3) with the stop signal at onset decel ~0.73 for pre_s (none if 0), then
  stopDecel 1.3 (onset ~1.4: OP's flag) for brake_s. Returns [(t from the flag's first frame or None, v km/h, mode, byte 5,
  flag)] of OP's 0x280s to the car (every one accepted by volvo_c1.h in Drive.step)."""
  cc = tko.drive.cc
  for _ in range(100):
    tko.step(v=v0)
  rows, v, t_flag, n = [], v0 * KPH, None, 0
  for i in range(int((pre_s + brake_s) / DT_CTRL)):
    late = i * DT_CTRL >= pre_s
    p0 = 0
    if t_flag is not None and pressure_after_s is not None and (n - t_flag) * DT_CTRL >= pressure_after_s:
      p0 = 20
    out = tko.step(v=v, accel=-1.3 if late else -0.3, stop_braking=True, stop_decel=1.3 if late else 0.7, lead=lead,
                   a_ego=-0.4, brake_pressure=p0)
    flag = bool(out[FSM2][2] & 0x20)
    if flag and t_flag is None:
      t_flag = n
    rows.append((None if t_flag is None else (n - t_flag) * DT_CTRL, v * 3.6, out[FSM4][6] & 3, out[FSM4][5], flag))
    v -= (1.0 if flag else 0.4) * DT_CTRL
    n += 1
  assert lib.get_controls_allowed() and cc.c1_fs_stage <= 1
  return rows


def test_prefill_counts_down_to_the_floor_before_the_flag(pf_on, monkeypatch):
  # (b) the countdown starts at onset ~0.73 (1.5 s before the flag), from the speed - 15, never rising, at the floor (<= 4)
  # by the flag; OP's coast frames and brake frames alike accepted by volvo_c1.h (Drive.step asserts each)
  logs = logs_of(monkeypatch)
  rows = approach(Tko())
  pre = [r for r in rows if r[0] is None and r[2] != LongMode.DRIVE]
  assert pre and any(r[2] == LongMode.COAST for r in pre)
  counting = [r for r in pre if r[3] < CAM_B5]
  assert counting and counting[0][3] <= round(counting[0][1] - 15) + 1, counting[:3]
  b5 = [r[3] for r in rows if r[3] < CAM_B5]
  assert all(b <= a for a, b in zip(b5, b5[1:], strict=False)), b5
  at_flag = next(r for r in rows if r[0] == 0.)
  assert at_flag[3] <= 4 and at_flag[2] == LongMode.BRAKE, at_flag
  assert all(r[3] <= 4 for r in rows if r[0] is not None)  # and through OP's braking
  assert sum("volvo_c1_prefill_b5 start at" in m for m in logs) == 1


def test_prefill_countdown_takes_about_a_second(pf_on):
  rows = approach(Tko(), pre_s=3.)
  start = next(i for i, r in enumerate(rows) if r[3] < CAM_B5)
  floor = next(i for i, r in enumerate(rows) if r[3] <= CCP.C1_PF_FLOOR_KPH)
  assert 0.9 <= (floor - start) * DT_CTRL <= 1.1


def test_late_stop_counts_down_from_the_flag(pf_on):
  # the stop signal at the flag's onset at once (9d S1 / 7d): the countdown starts with the flag, the floor ~1 s later
  rows = approach(Tko(), pre_s=0.)
  assert all(r[3] == CAM_B5 for r in rows if r[0] is None)
  floor = next(r for r in rows if r[3] <= CCP.C1_PF_FLOOR_KPH)
  assert 0.9 <= floor[0] <= 1.1, floor


def test_unchanged_without_the_flag(pf_off, monkeypatch):
  # (c) the flag removed: the camera's byte 5 before OP's flag, the speed - 15 from it, as on d431f9543b; no prefill lines
  logs = logs_of(monkeypatch)
  rows = approach(Tko())
  assert all(r[3] == CAM_B5 for r in rows if r[0] is None), [r for r in rows if r[0] is None][:5]
  braking = [r for r in rows if r[0] is not None and r[2] == LongMode.BRAKE]
  assert braking and all(r[3] == min(CAM_B5, max(int(round(r[1] - 15)), 0)) for r in braking), braking[:5]
  assert not any("volvo_c1_prefill_b5 start" in m for m in logs)


def test_no_prefill_with_a_lead(pf_on):
  rows = approach(Tko(), lead=True)
  assert all(r[3] == CAM_B5 for r in rows if r[0] is None)


def test_lag_logged_every_stop(pf_on, pf_off, monkeypatch):
  # the A/B's measure, with or without the flag: flag -> the first BrakePress0 > 0
  for on in (True, False):
    flags_fixture(monkeypatch, (CCP.C1_PREFILL_B5_FLAG,) if on else ())
    logs = logs_of(monkeypatch)
    approach(Tko(), pressure_after_s=0.4)
    lag = [m for m in logs if "volvo_c1_prefill_b5 lag" in m]
    assert len(lag) == 1 and "after 0.40 s" in lag[0] and f"prefill {'on' if on else 'off'}" in lag[0], lag
    assert ("byte 5 at the flag 2" in lag[0]) if on else ("byte 5 at the flag 2" not in lag[0])


def test_lag_logged_when_no_pressure_comes(pf_on, monkeypatch):
  logs = logs_of(monkeypatch)
  approach(Tko(), brake_s=CCP.C1_PF_LAG_MAX_S + 0.5)
  assert any("volvo_c1_prefill_b5 lag" in m and "no BrakePress0 (timeout)" in m for m in logs)


# (a) volvo_c1.h directly (param 50: long + brake test, no takeover)

PACKER = CANPacker(DBC)
CAM_COAST = bytes.fromhex("400000000016dda3")  # the camera's coast 0x280, byte 5 22
CAM_BRAKE = bytes.fromhex("400000000016dc00")  # its engine-braking brake mode, byte 5 22
CAM_DRIVE = bytes.fromhex("400000000016de62")


def panda(v_kph=35., cam_mode=CAM_COAST, cam_request=FSM2_DRIVE):
  assert lib.set_safety_hooks(36, 50) == 0
  lib.init_tests()
  lib.set_timer(1_000_000)
  lib.set_controls_allowed(True)
  for _ in range(3):
    lib.safety_rx_hook(packet(PACKER.make_can_msg('VehicleSpeed1', 0, {'VehicleSpeed': v_kph})))
  lib.safety_rx_hook(packet((FSM2, cam_request, 2)))
  lib.safety_rx_hook(packet((FSM4, cam_mode, 2)))


def op_request(accel, brake=False):
  return lib.safety_tx_hook(packet((FSM2, request(FSM2_DRIVE, accel, brake), 0)))


def op_mode(cam_mode, mode, b5, accel=-0.3):
  dat = bytearray(mode_msg(cam_mode, accel, mode))
  dat[5] = b5
  return lib.safety_tx_hook(packet((FSM4, bytes(dat), 0)))


@pytest.mark.parametrize("cam_mode,mode", [(CAM_COAST, LongMode.COAST), (CAM_BRAKE, LongMode.BRAKE)])
def test_panda_allows_prefill_down_to_zero(cam_mode, mode):
  panda(cam_mode=cam_mode)
  assert op_request(-0.3)
  assert op_mode(cam_mode, mode, 0) and op_mode(cam_mode, mode, 2) and op_mode(cam_mode, mode, 22)
  assert not op_mode(cam_mode, mode, 23)  # never above the camera's


def test_panda_allows_prefill_while_op_brakes():
  panda(cam_mode=CAM_BRAKE)
  assert op_request(-1.0, brake=True)
  assert op_mode(CAM_BRAKE, LongMode.BRAKE, 0, accel=-1.0)


def test_panda_keeps_the_floor_when_op_asks_for_drive():
  panda(cam_mode=CAM_COAST)
  assert op_request(+0.3)
  assert not op_mode(CAM_COAST, LongMode.COAST, 0)
  panda(cam_mode=CAM_BRAKE)
  assert op_request(+0.3)
  assert not op_mode(CAM_BRAKE, LongMode.BRAKE, 0) and op_mode(CAM_BRAKE, LongMode.BRAKE, 18)  # 35 - 17


def test_panda_keeps_the_floor_without_a_fresh_op_request():
  panda(cam_mode=CAM_BRAKE)
  assert not op_mode(CAM_BRAKE, LongMode.BRAKE, 0)  # no 0x160 from OP yet
  assert op_request(-0.3)
  lib.set_timer(1_000_000 + 60_000)  # > one 0x160 gap later
  lib.safety_rx_hook(packet((FSM4, CAM_BRAKE, 2)))
  lib.safety_rx_hook(packet((FSM2, FSM2_DRIVE, 2)))
  assert not op_mode(CAM_BRAKE, LongMode.BRAKE, 0)


def test_panda_keeps_the_floor_above_60kph():
  panda(v_kph=62., cam_mode=CAM_BRAKE)
  assert op_request(-0.3)
  assert not op_mode(CAM_BRAKE, LongMode.BRAKE, 0) and not op_mode(CAM_BRAKE, LongMode.BRAKE, 21)  # floor 62 - 17 = 45
  panda(v_kph=58., cam_mode=CAM_BRAKE)
  assert op_request(-0.3)
  assert op_mode(CAM_BRAKE, LongMode.BRAKE, 0)


def test_panda_never_lowers_byte5_in_drive():
  panda(cam_mode=CAM_DRIVE)
  assert op_request(-0.3)
  assert not op_mode(CAM_DRIVE, LongMode.DRIVE, 0, accel=0.5)


def test_panda_prefill_never_while_the_camera_brakes_hydraulically():
  cam_brakes = bytes.fromhex("9000fd5433f001a5")  # FSM2_BRAKE: the camera's hydraulic flags
  panda(cam_mode=CAM_BRAKE, cam_request=cam_brakes)
  op_request(-0.3)
  assert not op_mode(CAM_BRAKE, LongMode.BRAKE, 0)
