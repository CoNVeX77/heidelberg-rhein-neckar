"""Hall in Tunneln und Unterführungen.

Die Strecke hatte keine Hallzonen – der Motor klang im Tunnel wie im Freien. AC kennt Hallzonen in `<layout>/data/audio_sources.ini`: `[REVERB_n]` mit NODE = Dummy-Knoten
(hier `AC_AUDIO_n` in `logic_<layout>.kn5`), voller Hall bis MINDISTANCE, ausgeblendet bis MAXDISTANCE (Kugel um den
Knoten, FMOD-3D-Hall). Werte im CUSTOM-Preset in FMOD-Einheiten (ms, Hz, %, dB).

Zonen:
  * Tunnel: Tunnelleuchten aus tunnels.kn5 (Material tunnel_light*, sitzen an der Decke) alle ~30 m, Knoten 3,5 m
    darunter.
  * Unterführungen: Straßen unter Straßen- oder Gleisbrücken (Schnittpunkt, nicht an den Brückenenden) und kurze
    Tunnelwege ohne Röhre (< tunnels.MIN_LEN, offene Durchfahrten). Höhe = DGM1 (Gelände unter der Brücke).

    python hall.py            Zonen zählen (Probe, schreibt nichts)
"""
import pickle

import numpy as np
import shapely
from shapely import STRtree

from config import BUILD

BASE_H = 100.0
SKIP_LOWER = {"service", "track", "path", "footway", "cycleway", "steps", "pedestrian"}
TUNNEL_STEP = 30.0
DEDUP = 12.0

PRESETS = {
    "tunnel": dict(DECAY_TIME=2200, EARLY_DELAY=15, LATE_DELAY=25, HF_REFERENCE=5000, HF_DECAY_RATIO=70,
                   DIFFUSION=100, DENSITY=100, LOW_SHELF_FREQUENCY=250, LOW_SHELF_GAIN=0, HIGH_CUT=9000,
                   EARLY_LATE_MIX=60, WET_LEVEL=-4),
    "unter": dict(DECAY_TIME=1100, EARLY_DELAY=8, LATE_DELAY=12, HF_REFERENCE=5000, HF_DECAY_RATIO=60,
                  DIFFUSION=90, DENSITY=90, LOW_SHELF_FREQUENCY=250, LOW_SHELF_GAIN=0, HIGH_CUT=8000,
                  EARLY_LATE_MIX=50, WET_LEVEL=-7),
}


def _tunnel_nodes(kn5_path):
    """Knoten aus den Tunnelleuchten: (E, N, H) Welt."""
    import kn5_read
    from config import ORIGIN_E, ORIGIN_N
    if not kn5_path.exists():
        return np.zeros((0, 3))
    _, mats, meshes, _ = kn5_read.read(kn5_path)
    names = [m["name"] for m in mats]
    P = [m["v"][:, :3] for m in meshes if names[m["mat"]].startswith("tunnel_light")]
    if not P:
        return np.zeros((0, 3))
    P = np.concatenate(P).astype(np.float64)
    W = np.stack([P[:, 0] + ORIGIN_E, ORIGIN_N - P[:, 2], P[:, 1] + BASE_H - 3.5], 1)
    # ausdünnen: Gitter mit TUNNEL_STEP
    key = np.floor(W[:, :2] / TUNNEL_STEP).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    return W[np.sort(first)]


def zones(roads, tunnels_kn5):
    """[(E, N, H, min, max, art)] für die ganze Karte."""
    from geo import sample
    import tunnels
    out = []
    tn = _tunnel_nodes(tunnels_kn5)
    for e, n, h in tn:
        out.append((e, n, h, 12.0, 20.0, "tunnel"))
    ttree = STRtree(shapely.points(tn[:, :2])) if len(tn) else None

    # Brücken oben: Straßenbrücken + Gleisbrücken
    upper = [(r["line"], r["w"]) for r in roads if r["bridge"]]
    rp = BUILD.parent / "data" / "osm" / "rail.pkl"
    if rp.exists():
        for r in pickle.load(open(rp, "rb"))["rails"]:
            if r["bridge"] and len(r["xy"]) >= 2:
                upper.append((shapely.LineString(r["xy"]), 4.5))
    lower = [r for r in roads if not r["bridge"] and not r["tunnel"] and r["hw"] not in SKIP_LOWER]
    ltree = STRtree([r["line"] for r in lower])
    cand = []
    for line, w in upper:
        ends = shapely.MultiPoint([line.coords[0], line.coords[-1]])
        for j in ltree.query(line, predicate="intersects"):
            x = lower[int(j)]["line"].intersection(line)
            for p in getattr(x, "geoms", [x]):
                if p.geom_type != "Point" or p.distance(ends) < 6.0:
                    continue
                cand.append((p.x, p.y, float(np.clip(w / 2.0, 3.0, 10.0))))
    # kurze Tunnelwege ohne Röhre = offene Unterführungen
    for r in roads:
        if not r["tunnel"] or r["hw"] in SKIP_LOWER:
            continue
        L = r["line"]
        s = np.arange(L.length / 2.0 % TUNNEL_STEP, L.length, TUNNEL_STEP) if L.length > TUNNEL_STEP else [L.length / 2]
        for v in s:
            p = L.interpolate(v)
            if ttree is not None and len(ttree.query(p.buffer(25.0))):
                continue                                         # liegt in einer Röhre mit Leuchten
            cand.append((p.x, p.y, float(np.clip(r["w"] / 2.0 + 2.0, 4.0, 10.0)), r))
    if cand:
        xy = np.array([c[:2] for c in cand])
        z = np.asarray(sample(xy[:, 0], xy[:, 1]), float)
        for k, c in enumerate(cand):
            if len(c) == 4:                                       # Tunnelweg: Höhe zwischen den Portalen
                r = c[3]
                za, zb = sample(np.array([r["xy"][0][0], r["xy"][-1][0]]), np.array([r["xy"][0][1], r["xy"][-1][1]]))
                f = r["line"].project(shapely.Point(c[0], c[1])) / max(r["line"].length, 1e-6)
                z[k] = za + (zb - za) * f
            out.append((c[0], c[1], float(z[k]) + 0.5, c[2], c[2] + 3.0, "unter"))
    # doppelte zusammenfassen (Richtungsfahrbahnen, mehrgleisige Brücken)
    keep, pts = [], []
    for z_ in sorted(out, key=lambda q: (q[5] != "tunnel", -q[3])):
        if pts and np.min(np.hypot(np.array(pts)[:, 0] - z_[0], np.array(pts)[:, 1] - z_[1])
                          + 3.0 * np.abs(np.array(pts)[:, 2] - z_[2])) < DEDUP:
            continue
        keep.append(z_)
        pts.append(z_[:3])
    return keep


def in_blocks(zs, blocks):
    def blk(e, n):
        ke, kn = int(e // 1000), int(n // 1000)
        return ke - (ke + 1) % 2, kn - kn % 2
    return [z for z in zs if blk(z[0], z[1]) in blocks]


def dummies(zs):
    """[(Name, (x, y, z) AC)] für write_spawn_kn5."""
    from config import ORIGIN_E, ORIGIN_N
    return [(f"AC_AUDIO_{i}", (e - ORIGIN_E, h - BASE_H, ORIGIN_N - n)) for i, (e, n, h, *_ ) in enumerate(zs)]


def audio_sources_ini(zs):
    out = ["; Hall in Tunneln/Unterführungen (pipeline/hall.py)\n"]
    for i, (e, n, h, mn, mx, art) in enumerate(zs):
        out.append(f"[REVERB_{i}]\nENABLED=1\nNODE=AC_AUDIO_{i}\nMINDISTANCE={mn:.0f}\nMAXDISTANCE={mx:.0f}\nPRESET=CUSTOM\n"
                   + "".join(f"{k}={v}\n" for k, v in PRESETS[art].items()) + "\n")
    return "".join(out)


if __name__ == "__main__":
    import io
    import sys
    from collections import Counter
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    from roads import load_roads
    zs = zones(load_roads(), BUILD / "tunnels.kn5")
    print(len(zs), "Zonen", Counter(z[5] for z in zs))
    if "-v" in sys.argv:
        for z in zs[:: max(1, len(zs) // 40)]:
            print(f"  E{z[0]:.0f} N{z[1]:.0f} H{z[2]:.1f} {z[3]:.0f}/{z[4]:.0f} {z[5]}")
