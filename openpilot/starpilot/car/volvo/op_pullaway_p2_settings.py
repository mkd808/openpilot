"""Parked preference: pull-away bench stage P2 (up to 5 km/h) without a laptop (v40_pullaway_spec.md §4.2). Needs the
pull-away test on; the P3 toggle wins over this one. See op_pullaway_stage."""

from opendbc.car.volvo.values import CarControllerParams
from openpilot.starpilot.car.volvo import op_pullaway_stage

KEY = 'VolvoC1PullAwayP2'
LABEL = 'Pull-away stage P2 — 5 km/h (test)'
DESCRIPTION = ("Test. With the pull-away test on, OP accelerates gently after the hold releases, up to 5 km/h, then hands "
               "back. The P3 toggle wins when both are on. Can be changed while parked during a drive.")
FLAG = CarControllerParams.C1_OP_PULLAWAY_P2_FLAG
capability = op_pullaway_stage.capability


def enabled(path: str = FLAG) -> bool:
  return op_pullaway_stage.enabled(path)


def row(owner, parked: bool, cap):
  return op_pullaway_stage.row(owner, parked, cap, key=KEY, label=LABEL, description=DESCRIPTION, on=enabled())


def apply(owner, request, path: str = FLAG) -> bool:
  return op_pullaway_stage.apply(owner, request, path)
