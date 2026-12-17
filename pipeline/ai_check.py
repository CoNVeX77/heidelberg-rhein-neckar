"""Liegt die KI-Spur wirklich auf der Strecke?
. Nur lesend.

Prüft JEDEN n-ten Punkt aller Splines aus build/traffic_pilot/fast_lane.aip gegen die INSTALLIERTE Strecke
(Track-Ordner: Blöcke + tunnels.kn5 + übrige KN5 mit 1ROAD-Flächen):
  KEINE   – unter dem Punkt gibt es keine Fahrbahn (1ROAD/1PIT) innerhalb ±0,35 m der Spurhöhe
  HOEHE   – Fahrbahn vorhanden, aber > 0,35 m daneben (Angabe Δ)
  RAND    – Spurmitte ok, aber 0,9 m links oder rechts (halbe Wagenbreite) keine Fahrbahn auf gleicher Höhe
  WAND    – Kollisionswand (1WALL) näher als 0,9 m an der Spur, auf Wagenhöhe
-> build/ai_check.json + Kurzliste

python ai_check.py [prozesse] [jeder n-te Punkt, Standard 2]
"""
import json
import struct
import sys
import zipfile
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from audit_problemstellen import block_key, heights_at
from config import AC_ROOT, BUILD, ORIGIN_E, ORIGIN_N, TRACK_NAME

TRACK = AC_ROOT / "content" / "tracks" / TRACK_NAME
TOL = 0.35
HALF = 0.9
EXTRA = ("tunnels.kn5", "drift.kn5", "hockenheim_course.kn5", "sites.kn5")


def _road(name):
    return name.startswith(("1ROAD", "1PIT"))


def _load(files):
    from kn5_read import read
    R, W = [], []
    for f in files:
        if not f.exists():
            continue
        for m in read(f)[2]:
            V = np.asarray(m["v"])[:, :3]
            T = V[np.asarray(m["i"]).reshape(-1, 3)]
            if _road(m["name"]):
                R.append(T)
            elif m["name"].upper().startswith("1WALL"):
                W.append(T)
    cat = lambda L: np.vstack(L) if L else np.zeros((0, 3, 3), np.float32)
    return cat(R), cat(W)


_EXTRA = None


def work(job):
    global _EXTRA
    key, P = job                                   # P: (n, 7) spline, idx, x, y, z, nx, nz (Quer-Einheitsvektor)
    if _EXTRA is None:
        _EXTRA = _load([TRACK / n for n in EXTRA])
    ke, kn = key
    files = [TRACK / f"block_{ke + de}_{kn + dn}.kn5" for de in (0,) for dn in (0,)]
    # Nachbarblöcke nur, wenn Punkte näher als 40 m am Blockrand liegen
    E, N = P[:, 2] + ORIGIN_E, ORIGIN_N - P[:, 4]
    for de, dn, m in ((-2, 0, E - ke * 1000 < 40), (2, 0, (ke + 2) * 1000 - E < 40),
                      (0, -2, N - kn * 1000 < 40), (0, 2, (kn + 2) * 1000 - N < 40)):
        if m.any():
            files.append(TRACK / f"block_{ke + de}_{kn + dn}.kn5")
    R, W = _load(files)
    x0, x1, z0, z1 = P[:, 2].min() - 5, P[:, 2].max() + 5, P[:, 4].min() - 5, P[:, 4].max() + 5
    def clip(T):
        if not len(T):
            return T
        c = T.mean(1)
        return T[(c[:, 0] > x0 - 60) & (c[:, 0] < x1 + 60) & (c[:, 2] > z0 - 60) & (c[:, 2] < z1 + 60)]
    R = np.vstack([R, clip(_EXTRA[0])])
    W = np.vstack([W, clip(_EXTRA[1])])
    A = P[:, [2, 4]]
    hc = heights_at(R, A)
    hl = heights_at(R, A + P[:, 5:7] * HALF)
    hr = heights_at(R, A - P[:, 5:7] * HALF)
    # Wände: Dreiecksschwerpunkte als Punktwolke je Zelle
    wall = np.zeros(len(P), bool)
    if len(W):
        from scipy.spatial import cKDTree
        wc = W.reshape(-1, 3)
        tree = cKDTree(wc[:, [0, 2]])
        for j, near in enumerate(tree.query_ball_point(A, HALF)):
            if near:
                y = wc[near, 1]
                wall[j] = bool(((y > P[j, 3] + 0.25) & (y < P[j, 3] + 1.6)).any())
    out = []
    for j in range(len(P)):
        y = P[j, 3]
        def best(h):
            return None if not len(h) else float(h[np.argmin(np.abs(h - y))] - y)
        dc, dl, dr = best(hc[j]), best(hl[j]), best(hr[j])
        art = None
        if dc is None:
            art, info = "KEINE", None
        elif abs(dc) > TOL:
            art, info = "HOEHE", round(dc, 2)
        elif dl is None or dr is None or abs(dl) > TOL + 0.15 or abs(dr) > TOL + 0.15:
            art, info = "RAND", "links" if (dl is None or abs(dl) > TOL + 0.15) else "rechts"
        elif wall[j]:
            art, info = "WAND", None
        if art:
            out.append((int(P[j, 0]), int(P[j, 1]), art, info, float(P[j, 2] + ORIGIN_E), float(ORIGIN_N - P[j, 4]), float(y)))
    return len(P), out


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    every = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    z = zipfile.ZipFile(BUILD / "traffic_pilot" / "fast_lane.aip")
    names = sorted(n for n in z.namelist() if n.endswith(".ai"))
    jobs = defaultdict(list)
    total_len = 0.0
    for si, n in enumerate(names):
        b = z.read(n)
        c = struct.unpack("<ii", b[:8])[1]
        a = np.frombuffer(b[8:], "<f4").reshape(c, 5).astype(np.float64)
        t = np.gradient(a[:, [0, 2]], axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        nrm = np.column_stack([-t[:, 1], t[:, 0]])
        total_len += np.linalg.norm(np.diff(a[:, [0, 2]], axis=0), axis=1).sum()
        idx = np.arange(0, c, every)
        P = np.column_stack([np.full(len(idx), si), idx, a[idx, 0], a[idx, 1], a[idx, 2], nrm[idx]])
        keys = np.array([block_key(x + ORIGIN_E, ORIGIN_N - zz) for x, zz in P[:, [2, 4]]])
        for k in {tuple(k) for k in keys}:
            jobs[k].append(P[(keys[:, 0] == k[0]) & (keys[:, 1] == k[1])])
    jl = [(k, np.vstack(v)) for k, v in jobs.items()]
    print(f"{len(names)} Splines, {total_len / 1000:.0f} km, {sum(len(p) for _, p in jl)} Prüfpunkte in {len(jl)} Blöcken", flush=True)
    with Pool(procs) as pool:
        res = pool.map(work, jl, chunksize=1)
    n = sum(r[0] for r in res)
    bad = [b for r in res for b in r[1]]
    cnt = defaultdict(int)
    for b in bad:
        cnt[b[2]] += 1
    print(f"geprüft {n} Punkte: in Ordnung {n - len(bad)} ({(n - len(bad)) / n * 100:.2f} %), auffällig {dict(cnt)}")
    # Stellen bündeln (gleiche Art, 30 m)
    groups = []
    for si, i, art, info, e, nn, y in sorted(bad, key=lambda b: (b[2], b[4], b[5])):
        for g in groups:
            if g["art"] == art and abs(g["e"] - e) < 30 and abs(g["n"] - nn) < 30:
                g["punkte"] += 1
                g["splines"].add(names[si])
                break
        else:
            groups.append(dict(art=art, e=round(e, 1), n=round(nn, 1), y=round(y, 2), info=info, punkte=1, splines={names[si]}))
    for g in groups:
        g["splines"] = sorted(g["splines"])
        g["meter"] = round(g["punkte"] * every * 3.0)
    groups.sort(key=lambda g: -g["punkte"])
    (BUILD / "ai_check.json").write_text(json.dumps(groups, ensure_ascii=False, indent=1), encoding="utf-8")
    gc = defaultdict(int)
    for g in groups:
        gc[g["art"]] += 1
    print("Stellen:", dict(gc), "->", BUILD / "ai_check.json")


if __name__ == "__main__":
    main()
