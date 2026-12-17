"""KI-Fahrspuren für AssettoServer -> build/traffic_pilot/fast_lane.aip

Enthält
  - A5 bei Heidelberg (unverändert über build_a5_traffic.lane)
  - A656 Mannheim–Heidelberg, beide Richtungen auf ganzer Länge (~11,5 km je Richtung)

Die Spur folgt der Mitte des rechten Fahrstreifens. Die Höhe stammt von den gebauten Fahrbahndreiecken (1ROAD) der
installierten Blöcke; bei mehreren Ebenen (Brücken) zählt die, die dem Straßenprofil am nächsten liegt.
Format wie build_a5_traffic.py (im AssettoServer 0.0.54 geprüft): je Spline '<ii' (-1, n) und n
Datensätze x, y, z, Kurvenradius, 0 als float32; config.yml listet die Splines.

python build_ai_traffic.py           -> Paket schreiben + Prüfbericht
"""
import struct
import zipfile
from collections import defaultdict

import numpy as np
import shapely
from scipy.ndimage import uniform_filter1d

from config import AC_ROOT, BUILD, ORIGIN_E, ORIGIN_N, TRACK_NAME
from kn5_read import read
from roads import load_roads, road_profile

STEP = 2.0               # m zwischen Splinepunkten (wie A5-Pilot)
LANE_W = 3.75
TRACK = AC_ROOT / "content" / "tracks" / TRACK_NAME


def chain(roads, ref):
    """-> Liste von Wegketten (je Fahrtrichtung) der Autobahn ref, geradeaus verkettet."""
    A = [r for r in roads if r["hw"] == "motorway" and ref in [q.strip() for q in r["ref"].split(";")]]
    out = defaultdict(list)
    for r in A:
        out[r["nodes"][0]].append(r)
    ends = {r["nodes"][-1] for r in A}
    res = []
    for h in [r for r in A if r["nodes"][0] not in ends]:
        c, seen = [h], {h["id"]}
        while True:
            nxt = [r for r in out[c[-1]["nodes"][-1]] if r["id"] not in seen]
            if not nxt:
                break
            a = c[-1]["xy"][-1] - c[-1]["xy"][-2]
            a = a / np.linalg.norm(a)
            nxt.sort(key=lambda r: -float(a @ ((r["xy"][1] - r["xy"][0]) / np.linalg.norm(r["xy"][1] - r["xy"][0]))))
            c.append(nxt[0])
            seen.add(nxt[0]["id"])
        res.append(c)
    return res


def lane_points(c):
    """Wegkette -> (xy der Spurmitte rechts alle STEP m, Profilhöhe-Schätzung, Weg-Index)."""
    xy, zz, off, idx = [], [], [], []
    for k, r in enumerate(c):
        pxy, pz = road_profile(r)
        st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pxy, axis=0), axis=1))]
        s = np.arange(0.0 if k == 0 else STEP / 2, st[-1], STEP)
        xy.append(np.column_stack([np.interp(s, st, pxy[:, 0]), np.interp(s, st, pxy[:, 1])]))
        zz.append(np.interp(s, st, pz))
        off.append(np.full(len(s), max(0.0, r["w"] / 2 - LANE_W / 2)))
        idx.append(np.full(len(s), k))
    xy, zz, off, idx = np.vstack(xy), np.concatenate(zz), np.concatenate(off), np.concatenate(idx)
    # gleichmäßig nachparametrieren (Wegübergänge)
    st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    s = np.arange(0, st[-1], STEP)
    xy = np.column_stack([np.interp(s, st, xy[:, 0]), np.interp(s, st, xy[:, 1])])
    zz, off, idx = np.interp(s, st, zz), np.interp(s, st, off), np.interp(s, st, idx).round().astype(int)
    off = uniform_filter1d(off, 41, mode="nearest")             # Spurwechsel bei Fahrstreifenzahl über ~80 m
    t = np.gradient(uniform_filter1d(xy, 5, axis=0, mode="nearest"), axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    right = np.column_stack([t[:, 1], -t[:, 0]])
    return xy + right * off[:, None], zz, idx


_TRIS = {}


def _tris(e, n):
    if (e, n) not in _TRIS:
        if not (TRACK / f"block_{e}_{n}.kn5").exists():                   # außerhalb der Karte
            _TRIS[(e, n)] = (np.zeros((0, 3, 3)), shapely.STRtree([]))
            return _TRIS[(e, n)]
        _, _, meshes, _ = read(TRACK / f"block_{e}_{n}.kn5")
        T = [np.asarray(m["v"])[:, :3][np.asarray(m["i"]).reshape(-1, 3)] for m in meshes if m["name"].startswith("1ROAD")]
        T = np.vstack(T) if T else np.zeros((0, 3, 3))
        _TRIS[(e, n)] = (T, shapely.STRtree([shapely.box(*t[:, [0, 2]].min(0), *t[:, [0, 2]].max(0)) for t in T]))
    return _TRIS[(e, n)]


def heights(xy, guess):
    """AC-y der gebauten Fahrbahn je Punkt, NaN ohne Treffer. Bei mehreren Ebenen (Brücke über/unter der Spur)
    entscheidet die Stetigkeit zur vorigen Höhe; das Straßenprofil gibt nur den Startwert (auf Brücken ist es
    nicht die Deckhöhe)."""
    out = np.full(len(xy), np.nan)
    prev = None
    for i, (E, N) in enumerate(xy):
        ke, kn = int(E // 1000), int(N // 1000)
        T, tree = _tris(ke - (0 if ke % 2 else 1), kn - (kn % 2))
        x, z = E - ORIGIN_E, -(N - ORIGIN_N)
        hits = []
        for a, b, c in T[tree.query(shapely.Point(x, z))]:
            v0, v1 = b - a, c - a
            d = v0[0] * v1[2] - v1[0] * v0[2]
            if abs(d) < 1e-9:
                continue
            u = ((x - a[0]) * v1[2] - v1[0] * (z - a[2])) / d
            w = (v0[0] * (z - a[2]) - (x - a[0]) * v0[2]) / d
            if u >= -1e-6 and w >= -1e-6 and u + w <= 1 + 1e-6:
                hits.append(float(a[1] + u * v0[1] + w * v1[1]))
        if not hits:
            continue
        ref = prev if prev is not None else guess[i] - 100
        out[i] = prev = min(hits, key=lambda h: abs(h - ref))
    return out


_ORT = None
_MS = None
G_CORNER = 9.80665 * 0.65        # AssettoServer: v_max² = g · CorneringSpeedFactor · Radius (AiState.SplineLookahead)


def speed_limits(ways, fwds, mids):
    """Tempolimit km/h je Abschnitt: OSM maxspeed (Fahrtrichtung), sonst innerorts 50, außerorts 100; 'none' -> 130."""
    import pickle
    global _ORT, _MS
    from config import DATA, OSM_DIR
    if _ORT is None:
        _ORT = shapely.from_wkb((DATA / "bdlm" / "ortslage.wkb").read_bytes())
        shapely.prepare(_ORT)
        p = OSM_DIR / "maxspeed.pkl"
        _MS = pickle.load(open(p, "rb")) if p.exists() else {}
    out = []
    for r, f, m in zip(ways, fwds, mids):
        v = _MS.get(r["id"])
        v = v[0 if f else 1] if v else None
        if v is None:
            v = 130 if r["hw"].startswith("motorway") else 50 if shapely.contains_xy(_ORT, m[0], m[1]) else 100
        out.append(130 if v == "none" else float(v))
    return np.array(out)


def route_lane(segs):
    """Wegsegmente (ai_routes) -> (xy rechte Spurmitte alle STEP m, Profilschätzung, Tempolimit je Punkt)."""
    import ai_routes
    xy, ways, fwds = ai_routes.polyline(segs)
    mids = (xy[:-1] + xy[1:]) / 2
    off = np.array([max(0.0, r["w"] / 2 - LANE_W / 2) if r["oneway"] in ("yes", "1", "-1") else r["w"] / 4 for r in ways])
    vlim = speed_limits(ways, fwds, mids)
    st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    s = np.arange(0, st[-1], STEP)
    k = np.clip(np.searchsorted(st, s, side="right") - 1, 0, len(ways) - 1)
    P = np.column_stack([np.interp(s, st, xy[:, 0]), np.interp(s, st, xy[:, 1])])
    o = uniform_filter1d(off[k], 21, mode="nearest")
    v = vlim[k]
    t = np.gradient(uniform_filter1d(P, 5, axis=0, mode="nearest"), axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    right = np.column_stack([t[:, 1], -t[:, 0]])
    guess = np.zeros(len(P))
    for j, r in enumerate(ways):
        sel = k == j
        if sel.any():
            pxy, pz = road_profile(r)
            from scipy.spatial import cKDTree
            guess[sel] = pz[cKDTree(pxy).query(P[sel])[1]]
    return P + right * o[:, None], guess, v


def spline(xy, y, vlim=None):
    pts = np.column_stack([xy[:, 0] - ORIGIN_E, y, ORIGIN_N - xy[:, 1]])
    hz = pts[:, [0, 2]]
    left, right = hz[5:-5] - hz[:-10], hz[10:] - hz[5:-5]
    cross = left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0]
    rad = np.prod([np.linalg.norm(v, axis=1) for v in (left, right, left + right)], axis=0)
    rad = np.pad(np.minimum(10000, rad / (2 * np.maximum(abs(cross), 1e-8))), 5, mode="edge")
    if vlim is not None:                       # Tempolimit über den Kurvenradius (AssettoServer kennt kein Limit je Spline)
        rad = np.minimum(rad, (np.asarray(vlim) / 3.6) ** 2 / G_CORNER)
    rec = np.column_stack((pts, rad, np.zeros(len(pts)))).astype("<f4")
    return struct.pack("<ii", -1, len(pts)) + rec.tobytes(), pts, rad


def check(pts, walls):
    step = np.diff(pts, axis=0)
    planar = np.linalg.norm(step[:, [0, 2]], axis=1)
    grade = np.abs(step[:, 1]) / np.maximum(planar, 1e-6)
    dw = walls.query(pts[:, [0, 2]])[0] if walls is not None else np.full(len(pts), np.inf)
    return dict(punkte=len(pts), laenge_m=round(float(planar.sum())), schritt=(round(float(planar.min()), 2), round(float(planar.max()), 2)),
                max_steigung=round(float(grade.max()), 3), sprung_cm=round(float(np.abs(step[:, 1]).max() * 100), 1),
                wand_min_m=round(float(dw.min()), 2), wand_unter_1_2m=int((dw < 1.2).sum()))


def main():
    from scipy.spatial import cKDTree
    import build_a5_traffic as a5
    roads = load_roads()
    byid = {r["id"]: r for r in roads}
    # Leitplanken-Kollision der Autobahn als Abstandsprüfung
    _, _, md, _ = read(TRACK / "motorway_details.kn5")
    W = [np.asarray(m["v"])[:, :3] for m in md if m["name"].startswith("1WALL_hwrail")]
    walls = cKDTree(np.vstack(W)[:, [0, 2]]) if W else None

    entries, report = [], []
    for name, wid in [("a5_nord", 306704163), ("a5_sued", 97483076)]:
        payload, length, count = a5.lane(byid[wid], TRACK)
        entries.append((f"fast_lane_{name}.ai", payload))
        report.append((name, dict(punkte=count, laenge_m=round(length))))
    for c in chain(roads, "A 656"):
        xy, guess, wi = lane_points(c)
        vl = speed_limits([c[i] for i in wi], [True] * len(wi), xy)      # Autobahn: Einbahn in Wegrichtung
        y = heights(xy, guess)
        miss = np.isnan(y)
        if miss.mean() > 0.01:
            raise ValueError(f"A656: {miss.sum()} von {len(y)} Punkten ohne Fahrbahn")
        if miss.any():                                                         # Einzelpunkte (Dreieckskanten) füllen
            k = np.arange(len(y))
            y[miss] = np.interp(k[miss], k[~miss], y[~miss])
        name = "a656_heidelberg" if xy[-1, 0] > xy[0, 0] else "a656_mannheim"
        payload, pts, rad = spline(xy, y, vl)
        r = check(pts, walls)
        r["ohne_treffer"] = int(miss.sum())
        r["radius_min"] = round(float(rad.min()))
        if r["max_steigung"] > 0.09 or r["sprung_cm"] > 40 or r["schritt"][1] > 2.5:
            raise ValueError(f"{name}: auffällige Spur {r}")
        entries.append((f"fast_lane_{name}.ai", payload))
        report.append((name, r))
    # B 3: beide Richtungen, Nord (Heidelberg–Schriesheim) und Süd (Leimen–Wiesloch)
    import ai_routes
    for part, (lo, hi) in (("nord", (5471800, 5486100)), ("sued", (5452500, 5468700))):
        for segs, d in zip(ai_routes.routes(roads, "B 3", nmin=lo, nmax=hi), ("s", "n")):
            xy, guess, vl = route_lane(segs)
            y = heights(xy, guess)
            ok = np.where(~np.isnan(y))[0]                                    # Enden außerhalb der Karte abschneiden
            a0, a1 = ok[0], ok[-1] + 1
            xy, guess, vl, y = xy[a0:a1], guess[a0:a1], vl[a0:a1], y[a0:a1]
            miss = np.isnan(y)
            if miss.mean() > 0.02:
                raise ValueError(f"B3 {part}/{d}: {miss.sum()} von {len(y)} Punkten ohne Fahrbahn")
            if miss.any():
                k = np.arange(len(y))
                y[miss] = np.interp(k[miss], k[~miss], y[~miss])
            from scipy.ndimage import median_filter                         # Einzelausreißer (Fugen) glätten
            med = median_filter(y, 5, mode="nearest")
            spike = np.abs(y - med) > 0.3
            y[spike] = med[spike]
            name = f"b3_{part}_{'richtung_sued' if d == 's' else 'richtung_nord'}"
            payload, pts, rad = spline(xy, y, vl)
            r = check(pts, None)
            r["ohne_treffer"] = int(miss.sum())
            r["tempo_kmh"] = {int(v): int((vl == v).sum()) for v in np.unique(vl)}
            r["geglaettet"] = int(spike.sum())
            if r["sprung_cm"] > 40 or r["schritt"][1] > 3.0:
                raise ValueError(f"{name}: auffällige Spur {r}")
            entries.append((f"fast_lane_{name}.ai", payload))
            report.append((name, r))
    out = BUILD / "traffic_pilot" / "fast_lane.aip"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n, p in entries:
            z.writestr(n, p)
        z.writestr("config.yml", "Author: Heidelberg\nVersion: 3\nSplines:\n" + "".join(f"- Name: {n}\n" for n, _ in entries))
    tmp.replace(out)
    for n, r in report:
        print(n, r)
    print("->", out, out.stat().st_size, "Bytes")


if __name__ == "__main__":
    main()
