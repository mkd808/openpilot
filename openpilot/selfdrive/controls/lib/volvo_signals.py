"""Volvo V40: mapped traffic lights ahead, for OP's stop braking.

The driving model sees a red light only 4-5 s ahead (routes 37/38/3e), too late at 50 km/h for the V40's 2-3 s brake
build-up. OpenStreetMap has the lights where the driver stops (4-5 m from the mapped node on routes 37 and 3e). The
list lives on the device only (SIGNALS_PATH, a JSON file built on-device from OpenStreetMap): {"signals": [[lat, lon], ...]}.
A light counts as ahead when it is within AHEAD_M in front along the GPS bearing and near the line of travel. It can't
tell red from green: the model still decides whether to stop; the map gives the distance and an early heads-up.

Low-speed latch (Dec 2026, route aa stop #2): acquiring a light needs a reliable GPS bearing, so MIN_SPEED gates new
locks against stationary compass drift. But once a light is locked within LOCK_ACQUIRE_M while moving, dropping it below
MIN_SPEED on the final approach handed the stop point to the over-reading model horizon and the car parked ~25 m short.
So a locked node is latched down to 0 km/h on straight-line GPS distance (no bearing needed), and cleared once the car
passes it or draws back from its closest approach.
"""
import json
import math
import os
import time

SIGNALS_PATH = "/data/volvo_c1_signals.json"
AHEAD_M = 250.
CROSS_MIN_M = 12.  # off the line of travel: at least this, or CROSS_FRACTION of the distance ahead
CROSS_FRACTION = 0.15
MIN_SPEED = 3.  # m/s, below it the GPS bearing isn't reliable (new locks only)
MAX_ACCURACY_M = 15.
LOCK_ACQUIRE_M = 65.  # a light this close, locked while moving, is latched down to 0 km/h on GPS distance
LATCH_CLEAR_MARGIN_M = 4.  # drop the latch once we draw back this far from the closest approach (passed / left)
RELOAD_S = 10.
M_PER_DEG = 111320.


def nearest_ahead(lat: float, lon: float, bearing_deg: float, signals):
  """The nearest light ahead near the line of travel as (distance_m, (lat, lon)); (0., None) when none."""
  b = math.radians(bearing_deg)
  sin_b, cos_b = math.sin(b), math.cos(b)
  m_per_deg_lon = M_PER_DEG * math.cos(math.radians(lat))
  span_lat, span_lon = AHEAD_M / M_PER_DEG, AHEAD_M / max(m_per_deg_lon, 1.)
  best = 0.
  best_node = None
  for s_lat, s_lon in signals:
    if abs(s_lat - lat) > span_lat or abs(s_lon - lon) > span_lon:
      continue
    north, east = (s_lat - lat) * M_PER_DEG, (s_lon - lon) * m_per_deg_lon
    along = east * sin_b + north * cos_b
    cross = abs(east * cos_b - north * sin_b)
    if 0. < along <= AHEAD_M and cross <= max(CROSS_MIN_M, CROSS_FRACTION * along) and (best == 0. or along < best):
      best, best_node = along, (s_lat, s_lon)
  return best, best_node


def ahead_m(lat: float, lon: float, bearing_deg: float, signals) -> float:
  """Distance along the bearing to the nearest light ahead near the line of travel; 0 when none."""
  return nearest_ahead(lat, lon, bearing_deg, signals)[0]


def straight_line_m(lat: float, lon: float, node) -> float:
  """Flat-earth GPS distance (m) to a node; valid at a standstill where the bearing is not."""
  m_per_deg_lon = M_PER_DEG * math.cos(math.radians(lat))
  return math.hypot((node[0] - lat) * M_PER_DEG, (node[1] - lon) * m_per_deg_lon)


class SignalLocator:
  def __init__(self, path: str = SIGNALS_PATH):
    self.path = path
    self.signals: list = []
    self.mtime = None
    self.checked = -RELOAD_S
    self.value = 0.
    self.locked = None  # (lat, lon) of a latched node, held through the low-speed approach
    self.locked_min = 0.  # closest straight-line approach seen to the latched node

  def reload(self, now: float) -> None:
    if now - self.checked < RELOAD_S:
      return
    self.checked = now
    try:
      mtime = os.path.getmtime(self.path)
      if mtime != self.mtime:
        with open(self.path) as f:
          self.signals = [(float(a), float(b)) for a, b in json.load(f)["signals"]]
        self.mtime = mtime
    except (OSError, ValueError, KeyError, TypeError):
      self.signals, self.mtime = [], None

  def update(self, has_fix: bool, lat: float, lon: float, bearing_deg: float, speed: float, accuracy_m: float,
             now: float | None = None) -> float:
    self.reload(time.monotonic() if now is None else now)
    return self.locate(has_fix, lat, lon, bearing_deg, speed, accuracy_m)

  def locate(self, has_fix, lat, lon, bearing_deg, speed, accuracy_m):
    if not (has_fix and self.signals and 0. < accuracy_m <= MAX_ACCURACY_M and
            math.isfinite(lat) and math.isfinite(lon)):
      self.locked = None
      self.value = 0.
      return self.value
    # Acquire or refresh a lock only with a reliable bearing (needs speed >= MIN_SPEED).
    if speed >= MIN_SPEED and math.isfinite(bearing_deg):
      dist, node = nearest_ahead(lat, lon, bearing_deg, self.signals)
      if node is not None and 0. < dist <= LOCK_ACQUIRE_M:
        if node != self.locked:
          self.locked, self.locked_min = node, dist
        else:
          self.locked_min = min(self.locked_min, dist)
        self.value = dist
        return self.value
      if self.locked is None:
        # moving with nothing in lock range: report the live distance (far light, or none)
        self.value = dist
        return self.value
    # Latched: dead-reckon straight-line GPS distance to the held node, continuous to 0 km/h.
    if self.locked is not None:
      d = straight_line_m(lat, lon, self.locked)
      if d > self.locked_min + LATCH_CLEAR_MARGIN_M or d > LOCK_ACQUIRE_M + LATCH_CLEAR_MARGIN_M:
        self.locked = None  # passed the node, drew back from it, or drifted out of range
        self.value = 0.
        return self.value
      self.locked_min = min(self.locked_min, d)
      self.value = d
      return self.value
    self.value = 0.
    return self.value
