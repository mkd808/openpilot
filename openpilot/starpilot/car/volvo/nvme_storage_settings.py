"""Parked preference: record drives to the NVMe drive (V40 comma).

The nvme-media.service mount (AGNOS root) only runs without /data/no-nvme, so this toggle removes (On) or creates (Off)
that file; it takes effect at the next reboot, when the NVMe is mounted at /data/media before openpilot starts. Off is
the way back after the drive drops out onroad (2026-11-15/18: /data/media went read-only 1-2 s after going onroad,
loggerd crashed and OP wouldn't engage; the drive's SMART log showed no media errors but many unsafe shutdowns, so
power dropouts). Both ways only while parked, since storage changes at the reboot anyway."""

import os

from opendbc.car.volvo.values import CAR
from openpilot.starpilot.ui.feature_settings_state import FeatureRow
from openpilot.starpilot.vehicle_selection import read_selection

KEY = 'VolvoNvmeStorage'
LABEL = 'Record drives to NVMe'
DESCRIPTION = ("Saves drives to the NVMe drive instead of internal storage. Takes effect after the next reboot. Turn it off " +
               "if openpilot reports loggerd not running or won't engage right after going onroad: the drive has dropped " +
               "out before (power), and internal storage always works.")
FLAG = '/data/no-nvme'
DEVICE = '/dev/nvme0n1'
UNIT = '/etc/systemd/system/nvme-media.service'


def enabled(path: str = FLAG) -> bool:
  return not os.path.exists(path)


def capability(owner, device: str = DEVICE, unit: str = UNIT):
  cp = owner.vehicle_params()
  if cp is None or cp.brand != 'volvo' or cp.carFingerprint != CAR.VOLVO_V40:
    return None
  if not (os.path.exists(device) and os.path.exists(unit)):
    return None
  selection = read_selection(owner.params)
  return (str(cp.carFingerprint), str(cp.brand), selection.raw) if selection.readable and selection.valid else None


def row(owner, parked: bool, cap) -> FeatureRow:
  on = enabled()
  allowed = parked and owner.authority('parked_preferences')
  return FeatureRow(KEY, LABEL, 'On' if on else 'Off', b'1' if on else b'0', ('Off', 'On'), available=allowed,
                    default_value='Off', capability=cap,
                    reason=DESCRIPTION if allowed else 'Can be changed only while parked')


def apply(owner, request, path: str = FLAG, device: str = DEVICE, unit: str = UNIT) -> bool:
  if not request.confirmation or request.value not in ('Off', 'On') or request.dependencies:
    return False
  if (request.capability is None or request.capability != capability(owner, device, unit) or
      request.vehicle_fingerprint != owner.vehicle_fingerprint() or
      request.expected not in (None, b'0', b'1') or (request.expected is not None and request.expected != (b'1' if enabled(path) else b'0'))):
    return False
  if not owner.authority('parked_preferences'):
    return False
  turning_on = request.value == 'On'
  try:
    if turning_on:
      try:
        os.remove(path)
      except FileNotFoundError:
        pass
    else:
      with open(path, 'a'):
        pass
  except OSError:
    return False
  return enabled(path) == turning_on
