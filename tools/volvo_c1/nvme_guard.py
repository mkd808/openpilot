#!/usr/bin/env python3
"""NVMe guard for the V40 comma (runs as root from nvme-guard.service).

1. Power cap: the Samsung 980 draws up to 5.24 W in PS0 and has dropped out onroad (2026-11-15/18, 2026-12-07; SMART:
   no media errors, 683 unsafe shutdowns in 2643 power cycles). PS2 is its lowest operational state (2.19 W). The
   setting isn't saveable, so it is applied at start and re-applied whenever the drive comes back in another state.
2. Fallback: if /data/media on the NVMe turns read-only or stops taking writes, it is lazily unmounted so /data/media is
   internal storage again; openpilot's manager then restarts loggerd and navtilesd (RESTART_IF_DEAD) on it. The kernel
   log at that moment goes to /data/nvme_guard.log, since dmesg doesn't survive a reboot.
"""
import ctypes
import datetime
import errno
import fcntl
import os
import subprocess
import time

DEV = "/dev/nvme0"
MOUNT = "/data/media"
LOG = "/data/nvme_guard.log"
LOG_MAX = 1_000_000
CAP_STATE = 2  # PS2, 2.19 W
CHECK_S = 1.0
CAP_CHECK_S = 10.0
PROBE = os.path.join(MOUNT, ".nvme_guard")


class Cmd(ctypes.Structure):
  _fields_ = [("opcode", ctypes.c_uint8), ("flags", ctypes.c_uint8), ("rsvd1", ctypes.c_uint16), ("nsid", ctypes.c_uint32),
              ("cdw2", ctypes.c_uint32), ("cdw3", ctypes.c_uint32), ("metadata", ctypes.c_uint64), ("addr", ctypes.c_uint64),
              ("metadata_len", ctypes.c_uint32), ("data_len", ctypes.c_uint32), ("cdw10", ctypes.c_uint32),
              ("cdw11", ctypes.c_uint32), ("cdw12", ctypes.c_uint32), ("cdw13", ctypes.c_uint32), ("cdw14", ctypes.c_uint32),
              ("cdw15", ctypes.c_uint32), ("timeout_ms", ctypes.c_uint32), ("result", ctypes.c_uint32)]


def log(msg):
  try:
    if os.path.exists(LOG) and os.path.getsize(LOG) > LOG_MAX:
      os.replace(LOG, LOG + ".old")
    with open(LOG, "a") as f:
      f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}\n")
  except OSError:
    pass


def admin(opcode, cdw10=0, cdw11=0):
  cmd = Cmd(opcode=opcode, cdw10=cdw10, cdw11=cdw11, timeout_ms=2000)
  with open(DEV, "rb") as f:
    fcntl.ioctl(f, 0xC0484E41, cmd)
  return cmd.result


def power_state():
  return admin(0x0A, cdw10=0x02) & 0x1F  # Get Features: power management


def cap_power():
  try:
    if power_state() != CAP_STATE:
      admin(0x09, cdw10=0x02, cdw11=CAP_STATE)  # Set Features: power management
      log(f"power capped: PS{power_state()}")
  except OSError as e:
    log(f"power cap failed: {e}")


def nvme_mounted():
  try:
    with open("/proc/mounts") as f:
      for line in f:
        dev, mnt, _fs, opts = line.split()[:4]
        if mnt == MOUNT and dev.startswith("/dev/nvme"):
          return "ro" in opts.split(",") and "ro" or "rw"
  except OSError:
    pass
  return None


def probe():
  """None if a small write works, else the error."""
  try:
    fd = os.open(PROBE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
      os.write(fd, b"1")
    finally:
      os.close(fd)
    os.unlink(PROBE)
    return None
  except OSError as e:
    return e


def fall_back(reason):
  dmesg = subprocess.run(["dmesg"], capture_output=True, text=True).stdout.splitlines()
  log(f"NVMe failed ({reason}); falling back to internal storage. Kernel log:\n  " +
      "\n  ".join(line for line in dmesg[-80:] if any(k in line.lower() for k in ("nvme", "ext4", "i/o", "pci", "aer", "link"))))
  subprocess.run(["umount", "-l", MOUNT])
  state = nvme_mounted()
  log(f"after unmount: /data/media is {'still the NVMe (' + state + ')' if state else 'internal storage'}")


def main():
  for _ in range(30):
    if os.path.exists(DEV):
      break
    time.sleep(1)
  cap_power()
  last_cap = time.monotonic()
  failed = False
  while True:
    time.sleep(CHECK_S)
    state = nvme_mounted()
    if state is None:
      continue
    if not failed:
      if state == "ro":
        fall_back("mounted read-only")
        failed = True
        continue
      err = probe()
      if err is not None and err.errno in (errno.EROFS, errno.EIO, errno.ENODEV, errno.ENXIO, errno.ENOSPC):
        fall_back(f"write failed: {err}")
        failed = True
        continue
    if time.monotonic() - last_cap > CAP_CHECK_S:
      cap_power()
      last_cap = time.monotonic()


if __name__ == "__main__":
  main()
