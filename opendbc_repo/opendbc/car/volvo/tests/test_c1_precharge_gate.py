"""Pure-Python tests for the V40 signal pre-charge gate predicates and the 250 m scan window.

Independent of msgq / the compiled IPC extension: these import only the pure predicate functions and the constants,
so they run anywhere. They cover the Dec 31 2026 R1/R2 audit changes: the narrowed close-moving-lead gate, the
cold-boot GPS guard, and the widened 110 -> 250 m pre-charge range (with the side-street corridor verified in
test_volvo_signals.py).
"""
from opendbc.car.volvo.carcontroller import signal_precharge_lead_blocks, signal_precharge_gps_blocks
from opendbc.car.volvo.values import CarControllerParams as CCP


# --- pc_lead: only a close, MOVING lead blocks the pre-charge --------------

def test_far_or_stopped_lead_does_not_block():
  # a car stopped well up the queue at the red (far, not moving) -> pre-charge still arms
  assert signal_precharge_lead_blocks(present=True, d_rel=60., lead_v=0.) is False     # far, stopped
  assert signal_precharge_lead_blocks(present=True, d_rel=104., lead_v=12.) is False    # far, moving (route b8 case)
  assert signal_precharge_lead_blocks(present=True, d_rel=20., lead_v=0.) is False      # close but stopped
  assert signal_precharge_lead_blocks(present=True, d_rel=20., lead_v=1.5) is False     # close but crawling (<2 m/s)
  assert signal_precharge_lead_blocks(present=False, d_rel=10., lead_v=10.) is False     # no lead


def test_close_moving_lead_blocks():
  assert signal_precharge_lead_blocks(present=True, d_rel=20., lead_v=5.) is True        # close AND moving -> block
  assert signal_precharge_lead_blocks(present=True, d_rel=44.9, lead_v=2.1) is True       # just inside both limits


def test_pc_lead_boundaries():
  near, move = CCP.C1_SIGNAL_PRECHARGE_LEAD_NEAR_M, CCP.C1_SIGNAL_PRECHARGE_LEAD_MOVE_V
  assert near == 45. and move == 2.0
  assert signal_precharge_lead_blocks(True, near, move + 1.) is False        # d_rel == 45 is not < 45
  assert signal_precharge_lead_blocks(True, near - 0.1, move) is False       # lead_v == 2.0 is not > 2.0
  assert signal_precharge_lead_blocks(True, near - 0.1, move + 0.1) is True


# --- gps_converging: coarse fix early after boot blocks -------------------

def test_gps_coarse_early_blocks():
  assert signal_precharge_gps_blocks(accuracy_m=12., elapsed_s=30.) is True     # coarse, in warm-up
  assert signal_precharge_gps_blocks(accuracy_m=9., elapsed_s=0.) is True


def test_gps_fine_or_late_does_not_block():
  assert signal_precharge_gps_blocks(accuracy_m=3., elapsed_s=30.) is False     # converged, in warm-up
  assert signal_precharge_gps_blocks(accuracy_m=12., elapsed_s=150.) is False    # coarse but past warm-up


def test_gps_boundaries():
  acc, warm = CCP.C1_SIGNAL_PRECHARGE_GPS_ACC_M, CCP.C1_SIGNAL_PRECHARGE_GPS_WARMUP_S
  assert acc == 8.0 and warm == 120.
  assert signal_precharge_gps_blocks(acc, warm - 1.) is False        # hAcc == 8 is not > 8
  assert signal_precharge_gps_blocks(acc + 0.1, warm) is False       # elapsed == 120 is not < 120
  assert signal_precharge_gps_blocks(acc + 0.1, warm - 1.) is True


# --- 250 m scan window: geometry gate scales the arm point with speed -----

def _pc_geo(signal_m, v_ego):
  """Mirror of the carcontroller pre-charge geometry gate."""
  need = (v_ego ** 2 / (2. * max(signal_m - CCP.C1_SIGNAL_PRECHARGE_SETBACK_M, 1.))) if signal_m > 0. else 0.
  return 0. < signal_m <= CCP.C1_SIGNAL_PRECHARGE_RANGE_M and need >= CCP.C1_SIGNAL_PRECHARGE_MIN_DECEL


def test_range_widened_to_250():
  assert CCP.C1_SIGNAL_PRECHARGE_RANGE_M == 250.


def test_arms_far_at_highway_speed_but_not_at_250_when_slow():
  assert _pc_geo(250., 80 / 3.6) is True       # 80 km/h, 250 m -> need ~1.01 >= 0.6: arms ~11 s out
  assert _pc_geo(250., 70 / 3.6) is True        # 70 km/h still arms at 250 m
  assert _pc_geo(250., 55 / 3.6) is False       # 55 km/h at 250 m -> need ~0.48 < 0.6: waits until closer
  assert _pc_geo(237., 60 / 3.6) is True        # 60 km/h arms ~237 m (where need reaches 0.6)
  assert _pc_geo(300., 80 / 3.6) is False       # beyond the 250 m range, never arms
