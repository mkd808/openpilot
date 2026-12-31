import json

from openpilot.selfdrive.controls.lib import volvo_signals as vs
from openpilot.selfdrive.controls.lib.volvo_stop_braking import StopDecel, signal_stop_decel

LAT, LON = -33.76, 150.84
M_LAT = 1 / 111320.  # degrees per meter north


def at(north_m=0., east_m=0.):
  import math
  return (LAT + north_m * M_LAT, LON + east_m / (111320. * math.cos(math.radians(LAT))))


def test_light_ahead_on_the_line_of_travel():
  assert abs(vs.ahead_m(LAT, LON, 0., [at(north_m=100)]) - 100) < 0.5  # heading north, 100 m ahead
  assert abs(vs.ahead_m(LAT, LON, 90., [at(east_m=180)]) - 180) < 0.5  # heading east
  assert abs(vs.ahead_m(LAT, LON, 0., [at(north_m=200), at(north_m=60)]) - 60) < 0.5  # the nearest


def test_lights_behind_beside_or_far_dont_count():
  assert vs.ahead_m(LAT, LON, 0., [at(north_m=-50)]) == 0.  # behind
  assert vs.ahead_m(LAT, LON, 0., [at(north_m=60, east_m=40)]) == 0.  # a side street's light
  assert vs.ahead_m(LAT, LON, 0., [at(north_m=300)]) == 0.  # beyond 250 m
  assert vs.ahead_m(LAT, LON, 90., [at(north_m=100)]) == 0.  # on the cross road


def test_long_range_scan_sees_lights_to_250m():
  # the widened pre-charge scan relies on SignalLocator reporting aligned lights out to AHEAD_M (250 m)
  assert abs(vs.ahead_m(LAT, LON, 0., [at(north_m=240)]) - 240) < 0.5   # aligned, 240 m ahead
  assert vs.ahead_m(LAT, LON, 0., [at(north_m=300)]) == 0.              # still nothing beyond 250 m


def test_long_range_side_street_rejected():
  # at 200-250 m a perpendicular or parallel side-street light must NOT be reported (no early pre-charge for it)
  assert vs.ahead_m(LAT, LON, 0., [at(east_m=250)]) == 0.               # 90deg off: light on the cross road 250 m east
  assert vs.ahead_m(LAT, LON, 0., [at(north_m=250, east_m=50)]) == 0.   # parallel road: 250 m ahead, 50 m to the side
  # the along/cross corridor is ~+-8.5deg (12 m lane floor) beyond 80 m: ~36 m lateral at 240 m is in, ~45 m is out.
  # ahead_m returns the along-track distance (~240), not the straight-line to the node.
  assert abs(vs.ahead_m(LAT, LON, 0., [at(north_m=240, east_m=30)]) - 240) < 1.0   # 30 m lateral at 240 m: accepted
  assert vs.ahead_m(LAT, LON, 0., [at(north_m=240, east_m=45)]) == 0.              # 45 m lateral at 240 m: rejected


def test_locator_needs_a_good_moving_fix(tmp_path):
  path = tmp_path / "signals.json"
  path.write_text(json.dumps({"signals": [list(at(north_m=120))]}))
  loc = vs.SignalLocator(str(path))
  assert abs(loc.update(True, LAT, LON, 0., 12., 5., now=0.) - 120) < 0.5
  assert loc.update(False, LAT, LON, 0., 12., 5., now=1.) == 0.  # no fix
  assert loc.update(True, LAT, LON, 0., 1., 5., now=2.) == 0.  # too slow for a bearing
  assert loc.update(True, LAT, LON, 0., 12., 40., now=3.) == 0.  # poor accuracy
  assert vs.SignalLocator(str(tmp_path / "missing.json")).update(True, LAT, LON, 0., 12., 5., now=0.) == 0.


def test_locked_signal_latches_through_low_speed(tmp_path):
  # a light within LOCK_ACQUIRE_M is latched when moving, then dead-reckoned on GPS distance below MIN_SPEED
  path = tmp_path / "signals.json"
  path.write_text(json.dumps({"signals": [list(at(north_m=50))]}))
  loc = vs.SignalLocator(str(path))
  assert abs(loc.update(True, LAT, LON, 0., 12., 5., now=0.) - 50) < 0.5  # acquire + latch at 50 m
  assert loc.locked is not None
  near = at(north_m=30.)  # 20 m from the node, now too slow for a bearing
  assert abs(loc.update(True, near[0], near[1], 0., 1.0, 5., now=1.) - 20) < 1.0  # old code would drop to 0 here
  stopped = at(north_m=44.)  # at a standstill 6 m before the node
  assert abs(loc.update(True, stopped[0], stopped[1], 0., 0.0, 5., now=2.) - 6) < 1.0
  assert loc.locked is not None  # continuous down to 0 km/h, no dropout


def test_latch_clears_after_passing_the_node(tmp_path):
  path = tmp_path / "signals.json"
  path.write_text(json.dumps({"signals": [list(at(north_m=50))]}))
  loc = vs.SignalLocator(str(path))
  loc.update(True, LAT, LON, 0., 12., 5., now=0.)  # lock at 50 m
  near = at(north_m=48.)
  loc.update(True, near[0], near[1], 0., 2., 5., now=1.)  # creep to 2 m before the node
  past = at(north_m=60.)  # 10 m beyond the node
  assert loc.update(True, past[0], past[1], 0., 8., 5., now=2.) == 0. and loc.locked is None


def test_far_lock_is_not_latched(tmp_path):
  # a light beyond LOCK_ACQUIRE_M is reported live but not latched, so a stop below MIN_SPEED still reads 0
  path = tmp_path / "signals.json"
  path.write_text(json.dumps({"signals": [list(at(north_m=120))]}))
  loc = vs.SignalLocator(str(path))
  assert abs(loc.update(True, LAT, LON, 0., 12., 5., now=0.) - 120) < 0.5 and loc.locked is None
  assert loc.update(True, LAT, LON, 0., 1., 5., now=1.) == 0.  # too slow, nothing latched


def test_signal_stop_decel_and_the_firmer_of_map_and_model():
  # 50 km/h, light 120 m ahead: 13.9^2 / 2 (120 - 8 - 13.9) = 0.98
  assert abs(signal_stop_decel(50 / 3.6, 120.) - 0.96) < 0.01  # SIGNAL_SETBACK_M 6 (was 8: 0.98)
  assert signal_stop_decel(50 / 3.6, 0.) == 0. and signal_stop_decel(50 / 3.6, 250.) == 0.
  d = StopDecel()
  # the model sees the stop late (horizon 40 m: needs ~5.4); the map's 120 m isn't firmer -> the model's
  assert d.update(1, True, 50 / 3.6, 40., 120.) > 5.
  # the model's horizon says 200 m (an easy 0.6) but the light is 60 m away: the map's firmer 2.5
  assert abs(d.update(2, True, 50 / 3.6, 200., 60.) - signal_stop_decel(50 / 3.6, 60.)) < 1e-6
