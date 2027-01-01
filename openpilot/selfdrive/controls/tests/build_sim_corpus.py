"""Build /Users/aka/dev/rlogs/sim_corpus.npz from the archive (+ local) V40 rlogs.
Reads the external SSD READ-ONLY; writes ONLY the local npz. Stores compact event
records + delivery bins, not raw traces, so the SSD isn't needed at sim run time."""
import os, sys, glob, time, numpy as np, zstandard
from openpilot.cereal import log as capnp_log

ARCHIVE = "/Volumes/1TBSSD/dev_backup_2026-12-26/rlogs"
LOCAL = "/Users/aka/dev/rlogs"
OUT = "/Users/aka/dev/rlogs/sim_corpus.npz"
KPH = 3.6

WANT = {"carState", "carControl", "carOutput"}

def seg_arrays(path):
    """Stream one segment -> dict of per-carState-frame arrays (zero-order hold)."""
    data = zstandard.ZstdDecompressor().stream_reader(open(path, "rb")).read()
    cs_t, v, a, stand, gas = [], [], [], [], []
    cc_t, cc, lon = [], [], []
    co_t, co = [], []
    for ev in capnp_log.Event.read_multiple_bytes(data):
        w = ev.which()
        if w not in WANT:
            continue
        t = ev.logMonoTime * 1e-9
        if w == "carState":
            m = ev.carState
            cs_t.append(t); v.append(float(m.vEgo)); a.append(float(m.aEgo))
            stand.append(1.0 if m.standstill else 0.0); gas.append(1.0 if m.gasPressed else 0.0)
        elif w == "carControl":
            cc_t.append(t); cc.append(float(ev.carControl.actuators.accel))
            lon.append(1.0 if ev.carControl.longActive else 0.0)
        elif w == "carOutput":
            co_t.append(t); co.append(float(ev.carOutput.actuatorsOutput.accel))
    cs_t = np.array(cs_t)
    if len(cs_t) == 0:
        return None
    def hold(src_t, src_v):
        src_t = np.array(src_t); src_v = np.array(src_v)
        if len(src_t) == 0:
            return np.full_like(cs_t, np.nan)
        idx = np.clip(np.searchsorted(src_t, cs_t, side="right") - 1, 0, len(src_t) - 1)
        return src_v[idx]
    return dict(t=cs_t, v=np.array(v), a=np.array(a), stand=np.array(stand),
                gas=np.array(gas), cc=hold(cc_t, cc), lon=hold(cc_t, lon), co=hold(co_t, co))

def route_arrays(segs):
    parts = []
    t0 = None
    for s in segs:
        d = seg_arrays(os.path.join(s, "rlog.zst"))
        if d is None:
            continue
        if t0 is None:
            t0 = d["t"][0]
        d["t"] = d["t"] - t0
        parts.append(d)
    if not parts:
        return None
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

def extract(d, route):
    """Return (stop_events, launch_events, accel_bin_pts, brake_pts)."""
    t, v, a, stand, gas, lon, co = d["t"], d["v"], d["a"], d["stand"]>0.5, d["gas"]>0.5, d["lon"]>0.5, d["co"]
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.01
    n = len(t)
    stops, launches = [], []
    # --- braking-to-stop episodes (no gas, OP long, from >=25 km/h) ---
    i = 0
    while i < n - 1:
        if v[i] <= 0.3 and i > int(3/dt):
            back = slice(max(0, i-int(14/dt)), i)
            if np.mean(gas[back]) < 0.08 and np.mean(lon[back]) > 0.5:
                j = max(0, i-int(14/dt)) + int(np.argmax(v[max(0, i-int(14/dt)):i+1]))
                v0 = v[j]
                if v0 >= 25/KPH:
                    seg = slice(j, i+1)
                    dist = float(np.sum(np.maximum(v[seg], 0))*dt)
                    term = slice(max(j, i-int(2.5/dt)), i+1)  # last ~2.5 s
                    stops.append((v0*KPH, dist, v0**2/(2*max(dist, .1)),
                                  float(-np.min(a[seg])), float(-np.mean(a[term]))))
                    i = i + int(3/dt); continue
        i += 1
    # --- standstill->launch events (OP or driver), reach >=30 km/h ---
    stopped = (v < 0.3) | stand
    i = 0
    while i < n:
        if not stopped[i]:
            i += 1; continue
        k = i
        while k < n and stopped[k]:
            k += 1
        dwell = t[k-1]-t[i] if k > i else 0
        if dwell >= 1.5 and k < n:
            te = t[k] + 20
            w = (t >= t[k]) & (t <= te); wi = np.where(w)[0]
            if len(wi) > 5:
                ll = t30 = t50 = None
                for f in wi:
                    if ll is None and v[f] > 0.3: ll = t[f]-t[k]
                    if t30 is None and v[f] >= 30/KPH: t30 = t[f]-t[k]
                    if t50 is None and v[f] >= 50/KPH: t50 = t[f]-t[k]; break
                gwin = (t >= t[k]-0.2) & (t <= t[k]+2.5)
                opwin = (t >= t[k]) & (t <= t[k]+1.0)
                launches.append((dwell, ll if ll else np.nan, t30 if t30 else np.nan,
                                 t50 if t50 else np.nan,
                                 float(np.max(a[wi])), 1.0 if np.any(gas[gwin]) else 0.0,
                                 1.0 if np.mean(lon[opwin]) > 0.5 else 0.0))
        i = k + 1
    # --- delivery points (OP, no gas): accel bins + brake pairs ---
    m_acc = lon & ~gas & (co > 0.2)
    accel_pts = np.stack([v[m_acc]*KPH, co[m_acc], a[m_acc]], axis=1) if np.any(m_acc) else np.empty((0,3))
    m_brk = lon & ~gas & (co < -0.2) & (a < 0)
    brake_pts = np.stack([co[m_brk], a[m_brk], v[m_brk]*KPH], axis=1) if np.any(m_brk) else np.empty((0,3))
    return stops, launches, accel_pts, brake_pts

def routes_in(base):
    segs = glob.glob(os.path.join(base, "*--*"))
    routes = {}
    for s in segs:
        if not os.path.isfile(os.path.join(s, "rlog.zst")):
            continue
        key = os.path.basename(s).rsplit("--", 1)[0]
        routes.setdefault(key, []).append(s)
    for k in routes:
        routes[k] = sorted(routes[k], key=lambda p: int(os.path.basename(p).rsplit("--",1)[1]))
    return routes

def main(limit=None):
    all_stops, all_launch, all_accel, all_brake = [], [], [], []
    route_meta = []
    sources = [("archive", ARCHIVE), ("local", LOCAL)]
    tasks = []
    for src, base in sources:
        for rk, segs in sorted(routes_in(base).items()):
            tasks.append((src, rk, segs))
    if limit:
        tasks = tasks[:limit]
    t_start = time.time()
    for n_done, (src, rk, segs) in enumerate(tasks):
        d = route_arrays(segs)
        if d is None:
            continue
        stops, launch, acc, brk = extract(d, rk)
        all_stops += [(rk,)+s for s in stops]
        all_launch += [(rk,)+l for l in launch]
        if len(acc): all_accel.append(acc)
        if len(brk): all_brake.append(brk)
        dur = d["t"][-1]-d["t"][0]
        route_meta.append((src, rk, len(segs), round(dur), len(stops), len(launch)))
        if (n_done+1) % 10 == 0:
            print(f"  {n_done+1}/{len(tasks)} routes, {time.time()-t_start:.0f}s, "
                  f"stops={len(all_stops)} launches={len(all_launch)}", flush=True)
    stops_arr = np.array([s[1:] for s in all_stops], dtype=np.float64) if all_stops else np.empty((0,5))
    launch_arr = np.array([l[1:] for l in all_launch], dtype=np.float64) if all_launch else np.empty((0,7))
    np.savez_compressed(OUT,
        stop_events=stops_arr,                       # v0kph,dist,eff_dec,peak_dec,term_dec
        stop_routes=np.array([s[0] for s in all_stops]),
        launch_events=launch_arr,                    # dwell,lag,t30,t50,peakA,gas,op
        launch_routes=np.array([l[0] for l in all_launch]),
        accel_pts=np.concatenate(all_accel) if all_accel else np.empty((0,3)),   # vkph,cmd,aEgo
        brake_pts=np.concatenate(all_brake) if all_brake else np.empty((0,3)),   # cmd,aEgo,vkph
        route_meta=np.array(route_meta, dtype=object),
    )
    print(f"\nWROTE {OUT}  ({time.time()-t_start:.0f}s)")
    print(f"  routes={len(route_meta)} stop_events={len(stops_arr)} launch_events={len(launch_arr)} "
          f"accel_pts={sum(len(a) for a in all_accel)} brake_pts={sum(len(b) for b in all_brake)}")

if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(lim)
