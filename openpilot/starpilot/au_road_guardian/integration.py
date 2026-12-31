"""Native SLC glue for AU Road Guardian (ported from the ZeroG module's hooks.py).

Both entry points FAIL OPEN to stock behaviour on any error, and the logic only ever
lowers a limit to 40 or removes a stray 40, or zeroes a positive offset during a
double-demerit window — it never raises a limit and never commands acceleration.

  apply_observations  post-processes speed_limits.runtime:Runtime._observations
  clamp_offset        wraps      speed_limits.speed_domain:adjusted_limit
  headline_state      UI badge   (SCHOOL 40 / CAM / 2x DEMERITS)
"""
import os
import time

from openpilot.starpilot.au_road_guardian import guardian_core as core

# Native default settings (the ZeroG module.json defaults; no ZeroG settings store here).
DEFAULT_SETTINGS = {
  "enforce": True,
  "suppress_offpeak": True,
  "camera_alerts": True,
  "double_demerits": True,
  "zero_offset_dd": True,
  "honor_holidays": True,
  "dashboard_confirm": True,
  "camera_distance_m": 250,
}

_DATA = None


def _data():
  global _DATA
  if _DATA is None:
    _DATA = core.load_data(os.path.dirname(os.path.abspath(__file__)))
  return _DATA


def _current_way(sm):
  """Best-effort current OSM way id from mapdOut (subscribed by plannerd); None otherwise."""
  try:
    road = sm["mapdOut"]
    for path in ("wayId", "currentWayId"):
      if hasattr(road, path):
        return int(getattr(road, path))
    if hasattr(road, "road") and hasattr(road.road, "wayId"):
      return int(road.road.wayId)
  except Exception:
    return None
  return None


def _location(sm):
  """Best-effort (lat, lon); (None, None) when unavailable. gpsLocationExternal is added to
  the SLC runtime's subscriptions precisely for this fallback when mapdOut has no wayId."""
  for key in ("gpsLocationExternal", "gpsLocation", "liveLocationKalman"):
    try:
      msg = sm[key]
      if hasattr(msg, "latitude") and hasattr(msg, "longitude"):
        lat, lon = float(msg.latitude), float(msg.longitude)
        if lat or lon:
          return lat, lon
      pos = getattr(msg, "positionGeodetic", None)  # liveLocationKalman
      val = getattr(pos, "value", None) if pos is not None else None
      if val and len(val) >= 2:
        return float(val[0]), float(val[1])
    except Exception:
      continue
  return None, None


def _dashboard_40(observations, acc, Source):
  """True when the already-computed DASHBOARD observation reads ~40 (the Volvo cluster TSR).
  A corroboration signal only: never injects on its own, only confirms a fixture zone.
  Uses the observation dict in hand (plannerd publishes slcState, it does not subscribe it)."""
  try:
    obs = observations.get(Source.DASHBOARD)
    cand = getattr(obs, "candidate", None) if obs is not None else None
    if obs is not None and obs.kind is acc.ObservationKind.VALID and cand is not None:
      return abs(float(cand.speed_mps) - core.SCHOOL_MPS) < 0.6
  except Exception:
    return False
  return False


def _unknown(acc):
  return acc.Observation(acc.ObservationKind.UNKNOWN)


def _school(acc, source, identity, mps):
  return acc.Observation(acc.ObservationKind.VALID, acc.Candidate(
    source.value, acc.ObservationIdentity(acc.IdentityKind.GEOGRAPHIC, value=identity), float(mps)))


def apply_observations(sm, observations, settings=None):
  """Inject school-zone 40 (mapped way in hours, or a GPS zone corroborated by the dashboard
  40) and suppress a stray ~40 outside school hours. Returns the (possibly modified) dict."""
  settings = settings or DEFAULT_SETTINGS
  try:
    from openpilot.starpilot.speed_limits import acceptance as acc
    from openpilot.starpilot.speed_limits.selection import Source
    way_id = _current_way(sm)
    if way_id is not None:
      decision = core.decide_slc(time.time(), way_id, _data(), settings)
    else:
      lat, lon = _location(sm)
      decision = core.decide_slc_gps(time.time(), lat, lon, _data(), settings, _dashboard_40(observations, acc, Source))
    if decision["inject"] and decision["identity"]:
      # Force 40 into every slot so the school limit wins under any selection mode.
      return {s: _school(acc, s, decision["identity"], decision["limit_mps"]) for s in Source}
    if decision["suppress"]:
      out = dict(observations)
      for src, obs in observations.items():
        cand = getattr(obs, "candidate", None)
        if (obs.kind is acc.ObservationKind.VALID and cand is not None and
            abs(float(cand.speed_mps) - core.SCHOOL_MPS) < 0.6):
          out[src] = _unknown(acc)
      return out
  except Exception:
    return observations
  return observations


def clamp_offset(result, posted_mps, settings=None):
  """During a gazetted double-demerit window, clamp the offset-adjusted limit to no more than
  the posted limit (zeroes a positive +km/h offset). Fails open to `result`."""
  settings = settings or DEFAULT_SETTINGS
  try:
    if result is None or not settings.get("zero_offset_dd", True):
      return result
    if core.double_demerits(time.time(), _data())["active"]:
      return min(float(result), float(posted_mps))
  except Exception:
    return result
  return result


def headline_state(lat, lon, heading, now_epoch=None, settings=None):
  """UI badge state: (primary_text, double_demerits_active). primary is 'SCHOOL 40' / 'CAM <n>'
  / '' ; double-demerits is time-based so it is reliable even with no GPS fix."""
  settings = settings or DEFAULT_SETTINGS
  try:
    now = time.time() if now_epoch is None else now_epoch
    h = core.headline(lat, lon, heading, now, _data(), settings)
    return str(h.get("primary", "")), bool(h.get("double_demerits", False))
  except Exception:
    return "", False
