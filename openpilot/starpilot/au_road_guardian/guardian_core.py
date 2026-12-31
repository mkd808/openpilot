"""Pure decision logic for AU Road Guardian.

No StarPilot/openpilot imports, so this module is importable and unit-testable on
its own. The service (extension/service.py) uses it to build the Road HUD; the
hooks (extension/hooks.py) use its SLC + double-demerit decisions. All times are
seconds since the epoch (UTC); local time is resolved against the bundled
calendar's timezone.
"""
import hashlib
import json
import math
import os
from datetime import datetime, timedelta, timezone

SCHOOL_MPS = 40.0 / 3.6            # 11.111...
_DATASETS = ("nsw_zones", "nsw_calendar", "nsw_cameras", "nsw_double_demerits")


def load_data(dirpath):
  """Read the bundled fixtures from <dirpath>/data/*.json. Missing files are {}."""
  out = {}
  for name in _DATASETS:
    try:
      with open(os.path.join(dirpath, "data", name + ".json")) as handle:
        out[name] = json.load(handle)
    except (OSError, ValueError):
      out[name] = {}
  return out


# --- geometry -------------------------------------------------------------

def haversine_m(lat1, lon1, lat2, lon2):
  r = 6371000.0
  p1, p2 = math.radians(lat1), math.radians(lat2)
  dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
  a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
  return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def bearing_to(lat1, lon1, lat2, lon2):
  dl = math.radians(lon2 - lon1)
  y = math.sin(dl) * math.cos(math.radians(lat2))
  x = (math.cos(math.radians(lat1)) * math.sin(math.radians(lat2)) -
       math.sin(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.cos(dl))
  return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _heading_match(heading, target, tol=70.0):
  if heading is None:
    return True
  diff = abs((heading - target + 180.0) % 360.0 - 180.0)
  return diff <= tol


# --- time / calendar ------------------------------------------------------

def local_dt(now_epoch, calendar):
  tzname = (calendar or {}).get("timezone", "Australia/Sydney")
  try:
    from zoneinfo import ZoneInfo
    return datetime.fromtimestamp(now_epoch, ZoneInfo(tzname))
  except Exception:
    # No tzdata on the device: fall back to the AEST/AEDT rule (NSW observes DST
    # from the first Sunday in October to the first Sunday in April).
    guess = datetime.fromtimestamp(now_epoch, timezone.utc)
    off = 11 if guess.month >= 10 or guess.month <= 3 else 10
    return datetime.fromtimestamp(now_epoch, timezone(timedelta(hours=off)))


def _hm(text):
  h, _, m = text.partition(":")
  return int(h) * 60 + int(m)


def _in_term(day, calendar):
  for start, end in (calendar.get("terms", {}) or {}).get(str(day.year), []):
    if start <= day.isoformat() <= end:
      return True
  return False


def is_school_day(ldt, calendar, honor_holidays=True):
  if ldt.weekday() >= 5:
    return False
  if not _in_term(ldt.date(), calendar):
    return False
  day = ldt.date().isoformat()
  if honor_holidays and (day in set(calendar.get("public_holidays", [])) or
                         day in set(calendar.get("development_days", []))):
    return False
  return True


def window_phase(ldt, calendar, schedule="standard"):
  """Return 'AM'/'PM' (or the configured label) if the local time is in a window."""
  cur = ldt.hour * 60 + ldt.minute
  for row in (calendar.get("windows", {}) or {}).get(schedule, []):
    label, start, end = row
    if _hm(start) <= cur < _hm(end):
      return label
  return None


def school_hours_active(now_epoch, data, settings):
  """School-day AND inside a school-hours window (position independent)."""
  cal = data.get("nsw_calendar", {})
  ldt = local_dt(now_epoch, cal)
  if not is_school_day(ldt, cal, honor_holidays=bool(settings.get("honor_holidays", True))):
    return None
  return window_phase(ldt, cal)


# --- lookups --------------------------------------------------------------

def zone_at(lat, lon, data):
  best = None
  for zone in data.get("nsw_zones", {}).get("zones", []):
    dist = haversine_m(lat, lon, zone["lat"], zone["lon"])
    if dist <= zone.get("radius_m", 150) and (best is None or dist < best[0]):
      best = (dist, zone)
  return best[1] if best else None


def school_way_ids(data):
  return {z["way_id"] for z in data.get("nsw_zones", {}).get("zones", []) if "way_id" in z}


def nearest_camera(lat, lon, heading, data, max_m):
  found = None
  for cam in data.get("nsw_cameras", {}).get("cameras", []):
    dist = haversine_m(lat, lon, cam["lat"], cam["lon"])
    if dist > max_m:
      continue
    toward = bearing_to(lat, lon, cam["lat"], cam["lon"])
    if not cam.get("bidir", False) and not _heading_match(heading, toward):
      continue
    if found is None or dist < found["dist_m"]:
      found = {"name": cam.get("name", "Camera"), "dist_m": round(dist),
               "limit_kph": cam.get("limit_kph"), "type": cam.get("type", "speed")}
  return found


def double_demerits(now_epoch, data):
  cal = data.get("nsw_calendar", {})
  day = local_dt(now_epoch, cal).date().isoformat()
  for win in data.get("nsw_double_demerits", {}).get("windows", []):
    if win["start"] <= day <= win["end"]:
      return {"active": True, "name": win.get("name", "Double demerits")}
  return {"active": False, "name": None}


# --- decisions ------------------------------------------------------------

def zone_identity(way_id):
  return hashlib.sha256(("au-road-guardian:zone:%d" % int(way_id)).encode()).hexdigest()


def decide_slc(now_epoch, way_id, data, settings):
  """SLC decision for the _observations hook (needs only time + current wayId).

  inject   -> force the school limit (we are on a mapped school-zone way in hours)
  suppress -> drop any stray ~40 candidate because it is not school hours
  """
  phase = school_hours_active(now_epoch, data, settings)
  in_school_way = int(way_id) in school_way_ids(data) if way_id is not None else False
  inject = bool(settings.get("enforce", True)) and in_school_way and phase is not None
  suppress = bool(settings.get("suppress_offpeak", True)) and phase is None
  return {"inject": inject, "suppress": suppress, "phase": phase,
          "limit_mps": SCHOOL_MPS,
          "identity": zone_identity(way_id) if way_id is not None else None}


def decide_slc_gps(now_epoch, lat, lon, data, settings, dashboard_40=False):
  """SLC decision WITHOUT a mapd way id, for the fallback path when mapdOut emits no
  wayId (observed on the V40). Injection comes from the GPS point-in-zone test (same
  fixtures the service already uses) in school hours, optionally corroborated by a
  dashboard/slcState 40 reading (the Volvo cluster TSR). Suppression stays purely
  time-based, so it works on-device even with no mapd and no GPS fix.

  dashboard_40 -> the cluster/slcState currently reads ~40 (a confirmation, never the
  sole authority: a dashboard 40 can be a non-school 40, so it only corroborates a
  fixture zone, it never injects on its own). Gated by the `dashboard_confirm` setting.
  """
  phase = school_hours_active(now_epoch, data, settings)
  zone = zone_at(lat, lon, data) if (lat is not None and lon is not None) else None
  in_zone = zone is not None
  confirm = bool(dashboard_40)
  need_confirm = bool(settings.get("dashboard_confirm", True))
  inject = (bool(settings.get("enforce", True)) and in_zone and phase is not None and
            (confirm or not need_confirm))
  suppress = bool(settings.get("suppress_offpeak", True)) and phase is None
  way_id = zone.get("way_id") if zone else None
  return {"inject": inject, "suppress": suppress, "phase": phase,
          "limit_mps": SCHOOL_MPS, "in_zone": in_zone, "dashboard_confirms": confirm,
          "identity": zone_identity(way_id) if way_id is not None else None}


def headline(lat, lon, heading, now_epoch, data, settings):
  """Road HUD state as two short cards that fit the 254x72 road card with no ellipsis:
  `primary` (amber, left) = enforcement/limit (SCHOOL 40 > CAM <limit>); `secondary`
  (red, right) = the passive double-demerits badge (2x DEMERITS). Both can show at once.
  """
  out = {"primary": "", "secondary": "", "limit_kph": 0, "school": False, "camera": False,
         "double_demerits": False, "zero_offset": False}
  dd = double_demerits(now_epoch, data)
  out["double_demerits"] = bool(dd["active"] and settings.get("double_demerits", True))
  out["zero_offset"] = bool(dd["active"] and settings.get("zero_offset_dd", True))
  if out["double_demerits"]:
    out["secondary"] = "2x DEMERITS"   # red card, independent of the limit card

  phase = school_hours_active(now_epoch, data, settings)
  zone = zone_at(lat, lon, data) if (lat is not None and lon is not None) else None

  # Primary card: active school zone (40), else a camera's posted limit.
  if zone is not None and phase is not None:
    out.update(primary="SCHOOL 40", limit_kph=40, school=True)
    return out
  if settings.get("camera_alerts", True) and lat is not None:
    cam = nearest_camera(lat, lon, heading, data, int(settings.get("camera_distance_m", 250)))
    if cam is not None:
      limit = cam.get("limit_kph")
      out.update(primary=("CAM %d" % limit if limit else "CAMERA"), camera=True, limit_kph=limit or 0)
      return out

  return out
