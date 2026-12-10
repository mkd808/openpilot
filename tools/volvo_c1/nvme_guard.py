#!/usr/bin/env python3
"""NVMe guard for the V40 comma (runs as root from nvme-guard.service).

1. Power cap: the Samsung 980 draws up to 5.24 W in PS0 and has dropped out onroad (2026-11-15/18, 2026-12-07; SMART:
   no media errors, 683 unsafe shutdowns in 2643 power cycles). PS2 is its lowest operational state (2.19 W). The
   setting isn't saveable, so it is applied at start and re-applied whenever the drive comes back in another state.
2. Fallback: if /data/media on the NVMe turns read-only or stops taking writes, it is lazily unmounted so /data/media is
   internal storage again; openpilot's manager then restarts loggerd and navtilesd (RESTART_IF_DEAD) on it. The kernel
   log at that moment goes to /data/nvme_guard.log, since dmesg doesn't survive a reboot.
3. Offroad flush: the comma's power can be cut abruptly once the car is off. As soon as it goes offroad (IsOnroad
   gone), and every OFFROAD_SYNC_S while offroad, the NVMe's filesystem is synced (ext4 then flushes the drive's cache
   too), so a power cut finds next to nothing unwritten. (A read-only remount after 90 s offroad was dropped
   2026-12-08: the uploader couldn't mark files uploaded and re-sent one 74 times instead of moving on to the drive.)
4. At each start the drive's SMART power cycles and unsafe shutdowns go to the log, with the change since the last
   start (the counters can't be reset; baseline 2026-12-08: 2643 cycles, 683 unsafe).
"""
import ctypes
import datetime
import errno
import fcntl
import json
import os
import subprocess
import time

DEV = "/dev/nvme0"
MOUNT = "/data/media"
LOG = "/data/nvme_guard.log"
LOG_MAX = 1_000_000
CAP_STATE = 2  # re-enabled 2026-12-10: the reseat held a 90s bench shake (85 cycles / 43.5 GB, 0 errors) yet the drive still dropped on the road - so it's not purely the M.2 contact. Cap the operational power state (PS2 ~2.19W) to test the peak-power-draw theory. Applies when the guard manages the active drive (NVMe recording on). Guard still does fallback + offroad sync.
CHECK_S = 1.0
CAP_CHECK_S = 10.0
PROBE = os.path.join(MOUNT, ".nvme_guard")
ONROAD_PARAM = "/data/params/d/IsOnroad"
SMART_STATE = "/data/nvme_guard_smart.json"
OFFROAD_SYNC_S = 10.0
OFFROAD_RO_S = float("inf")  # read-only while parked: off (see 3.)
PARKED_CHECK_S = 0.2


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


def admin(opcode, cdw10=0, cdw11=0, size=0, nsid=0):
  buf = ctypes.create_string_buffer(size) if size else None
  cmd = Cmd(opcode=opcode, nsid=nsid, cdw10=cdw10, cdw11=cdw11, addr=ctypes.addressof(buf) if buf else 0, data_len=size,
            timeout_ms=2000)
  with open(DEV, "rb") as f:
    fcntl.ioctl(f, 0xC0484E41, cmd)
  return (cmd.result, buf.raw) if size else cmd.result


def log_smart():
  try:
    _, d = admin(0x02, cdw10=(127 << 16) | 0x02, size=512, nsid=0xFFFFFFFF)  # SMART / health log
    u128 = lambda o: int.from_bytes(d[o:o + 16], "little")  # noqa: E731
    now = {"power_cycles": u128(112), "unsafe_shutdowns": u128(144), "media_errors": u128(160), "critical": d[0]}
    try:
      with open(SMART_STATE) as f:
        last = json.load(f)
    except (OSError, ValueError):
      last = {}
    delta = {k: now[k] - last[k] for k in ("power_cycles", "unsafe_shutdowns") if k in last}
    log(f"boot SMART: {now}" + (f", since last boot {delta}" if delta else ""))
    with open(SMART_STATE, "w") as f:
      json.dump(now, f)
  except OSError as e:
    log(f"SMART read failed: {e}")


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


def onroad():
  try:
    with open(ONROAD_PARAM, "rb") as f:
      return f.read(1) == b"1"
  except OSError:
    return False


def sync_nvme():
  """syncfs on /data/media: writes everything out and, with ext4's barriers, flushes the drive's cache."""
  try:
    fd = os.open(MOUNT, os.O_RDONLY)
    try:
      return ctypes.CDLL(None, use_errno=True).syncfs(fd) == 0
    finally:
      os.close(fd)
  except OSError:
    return False


def fall_back(reason):
  dmesg = subprocess.run(["dmesg"], capture_output=True, text=True).stdout.splitlines()
  log(f"NVMe failed ({reason}); falling back to internal storage. Kernel log:\n  " +
      "\n  ".join(line for line in dmesg[-400:] if any(k in line.lower() for k in ("nvme", "ext4", "i/o", "pci", "aer", "link"))))  # -400 so the nvme/pcie ROOT lines (link down vs controller reset vs none) survive the EXT4 flood
  subprocess.run(["umount", "-l", MOUNT])
  state = nvme_mounted()
  log(f"after unmount: /data/media is {'still the NVMe (' + state + ')' if state else 'internal storage'}")


def remount(mode):
  return subprocess.run(["mount", "-o", f"remount,{mode}", MOUNT], capture_output=True).returncode == 0


def main():
  for _ in range(30):
    if os.path.exists(DEV):
      break
    time.sleep(1)
  log_smart()
  cap_power()
  last_cap = time.monotonic()
  failed = False
  parked_ro = False  # remounted read-only by us while parked
  was_onroad = onroad()
  offroad_since = None if was_onroad else time.monotonic()
  if nvme_mounted() == "ro" and not was_onroad:
    parked_ro = True  # restarted while parked: this read-only is ours, not a failure
  last_sync = 0.
  while True:
    time.sleep(PARKED_CHECK_S if parked_ro else CHECK_S)
    state = nvme_mounted()
    now_onroad = onroad()
    now = time.monotonic()

    if now_onroad:
      offroad_since = None
      if parked_ro:
        parked_ro = False
        if remount("rw"):
          log("onroad: NVMe read-write again")
          state = "rw"
        elif not failed:
          fall_back("remount read-write failed")
          failed = True
    elif offroad_since is None:
      offroad_since = now

    if state == "rw" and not failed and not now_onroad:
      if was_onroad:
        ok = sync_nvme()
        log(f"offroad: NVMe synced ({'ok' if ok else 'failed'}, {time.monotonic() - now:.2f} s)")
        last_sync = now
      elif now - offroad_since >= OFFROAD_RO_S:
        sync_nvme()
        if remount("ro"):
          parked_ro = True
          log(f"offroad {now - offroad_since:.0f} s: NVMe read-only until onroad (clean if power is cut)")
      elif now - last_sync > OFFROAD_SYNC_S:
        sync_nvme()
        last_sync = now
    was_onroad = now_onroad

    if state is None or parked_ro:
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
    if now - last_cap > CAP_CHECK_S:
      cap_power()
      last_cap = now


if __name__ == "__main__":
  main()
