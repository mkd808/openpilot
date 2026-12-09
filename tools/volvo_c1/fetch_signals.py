#!/usr/bin/env python3
"""Fetch OpenStreetMap traffic lights for an area into the file the V40's light finder reads on the device.

  python tools/volvo_c1/fetch_signals.py SOUTH WEST NORTH EAST [-o volvo_c1_signals.json]
  scp volvo_c1_signals.json comma@<comma ip>:/data/volvo_c1_signals.json

The list stays off the repository (it maps the driver's area). openpilot reloads it within RELOAD_S, no restart needed.
"""
import argparse
import datetime
import json
import time
import urllib.parse
import urllib.request

ENDPOINTS = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
             "https://overpass.private.coffee/api/interpreter")


def fetch(south, west, north, east):
  query = f'[out:json][timeout:60];node["highway"="traffic_signals"]({south},{west},{north},{east});out body;'
  data = urllib.parse.urlencode({"data": query}).encode()
  last = None
  for attempt in range(6):
    url = ENDPOINTS[attempt % len(ENDPOINTS)]
    try:
      req = urllib.request.Request(url, data=data, headers={"User-Agent": "openpilot-v40-signals/1.0"})
      with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)["elements"]
    except (OSError, ValueError, KeyError) as e:
      last = e
      time.sleep(2 ** attempt)
  raise SystemExit(f"Overpass unavailable: {last}")


def main():
  ap = argparse.ArgumentParser()
  for name in ("south", "west", "north", "east"):
    ap.add_argument(name, type=float)
  ap.add_argument("-o", "--out", default="volvo_c1_signals.json")
  a = ap.parse_args()
  nodes = fetch(a.south, a.west, a.north, a.east)
  signals = sorted({(round(n["lat"], 6), round(n["lon"], 6)) for n in nodes})
  with open(a.out, "w") as f:
    json.dump({"signals": signals, "bbox": [a.south, a.west, a.north, a.east],
               "fetched": datetime.date.today().isoformat(), "source": "OpenStreetMap contributors (ODbL)"}, f)
  print(f"{len(signals)} traffic lights -> {a.out}")


if __name__ == "__main__":
  main()
