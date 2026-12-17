"""Große Runde optisch von den übrigen Straßen absetzen.

  * Belag: Fahrbahndreiecke der Runde (Wegstücke aus build/rundkurs/runde.json, kanten + kanten_r) bekommen das
    dunklere Material „road_rk“ (gleiche Textur, weniger Diffus-/mehr Glanzanteil). Physik bleibt ROAD (Meshname 1ROAD_…).
  * Curbs: rot-weiße Randstreifen (nur Optik, 4 cm über der Fahrbahn wie die Markierung) in Kurven außerorts:
    innen ab Radius < CURB_R_IN, zusätzlich außen ab Radius < CURB_R_OUT; nicht an Kreuzungen, Brücken, Tunneln.

build.py: init() im Worker, poly_mask() beim Aufteilen der Fahrbahn, add_kerbs() nach den Markierungen.
"""
import json

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.ops import substring

from config import BUILD

FILE = BUILD / "rundkurs" / "runde.json"
CURB_R_IN = 160.0      # m: Kurveninnenseite
CURB_R_OUT = 70.0      # m: auch Außenseite
CURB_MIN_RUN = 10.0    # m
CURB_LIFT = 0.04       # m über Fahrbahn (Markierung 0,03)
CURB_PIECE = 40.0      # m je Stück (Mittelpunkt bestimmt die Kachel)
JUNC_GAP = 6.0         # m zusätzlich zum Knotenradius frei lassen

POLY = None            # vereinigte Fläche der Runde (prepared)
IDS = set()            # Weg-IDs mit Rundenanteil
BRIDGE_IDS = set()     # Brückenwege, die überwiegend zur Runde gehören
PIECES = []            # (xy (n,2), u (n,), off_a (n,), off_b (n,), way)


def _intervals():
    import runden                                         # alle aktiven Runden (runden.py)
    iv = {}
    for k in runden.kanten():
        a, b = sorted((float(k[1]), float(k[2])))
        if b - a > 0.5:
            iv.setdefault(int(k[0]), []).append([a, b])
    out = {}
    for wid, lst in iv.items():
        lst.sort()
        m = [lst[0]]
        for a, b in lst[1:]:
            if a <= m[-1][1] + 1.0:
                m[-1][1] = max(m[-1][1], b)
            else:
                m.append([a, b])
        out[wid] = m
    return out


def init(roads, ort, junc):
    global POLY
    import runden
    if not runden.aktive():
        return
    by = {r["id"]: r for r in roads}
    iv = _intervals()
    polys = []
    jk = cKDTree(np.array([(v[0], v[1]) for v in junc.values()])) if junc else None
    jr = np.array([v[2] for v in junc.values()]) if junc else None
    for wid, lst in iv.items():
        r = by.get(wid)
        if r is None:
            continue
        IDS.add(wid)
        L = r["line"].length
        if r["bridge"] and sum(b - a for a, b in lst) > 0.5 * L:
            BRIDGE_IDS.add(wid)
        for a, b in lst:
            g = substring(r["line"], a, b)
            if g.geom_type != "LineString" or g.length < 0.5:
                continue
            polys.append(g.buffer(r["w"] / 2 + 0.25, cap_style="round"))
            if not (r["bridge"] or r.get("tunnel")):
                _kerbs(r, g, ort, jk, jr)
    if polys:
        POLY = shapely.union_all(polys)
        shapely.prepare(POLY)


def _runs(mask, ds):
    """Zusammenhängende True-Abschnitte (Lücken < 4 m geschlossen, kürzer als CURB_MIN_RUN verworfen)."""
    m = mask.copy()
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return []
    gaps = np.flatnonzero(np.diff(idx) > 1)
    for g in gaps:
        if (idx[g + 1] - idx[g]) * ds < 4.0:
            m[idx[g]:idx[g + 1]] = True
    edges = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if (b - a) * ds >= CURB_MIN_RUN]


def _kerbs(r, g, ort, jk, jr):
    ds = 1.0
    n = max(int(g.length / ds) + 1, 2)
    s = np.linspace(0.0, g.length, n)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(g, s))
    if len(xy) < 12:
        return
    d = np.gradient(xy, axis=0)
    th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    h = 5                                                 # ±5 m -> Krümmung über 10 m
    kap = np.zeros(n)
    kap[h:-h] = (th[2 * h:] - th[:-2 * h]) / (s[2 * h:] - s[:-2 * h])
    kap = np.convolve(kap, np.ones(5) / 5, mode="same")
    ok = np.ones(n, bool)
    ok[:3] = ok[-3:] = False
    if ort is not None and not ort.is_empty:
        ok &= ~shapely.contains_xy(ort, xy[:, 0], xy[:, 1])
    if jk is not None:
        for i, near in enumerate(jk.query_ball_point(xy, r=40.0)):
            if near and (np.linalg.norm(jk.data[near] - xy[i], axis=1) < jr[near] + JUNC_GAP).any():
                ok[i] = False
    w = r["w"]
    if w < 4.5:
        return
    kw = 0.6 if w >= 6.0 else 0.45
    e = w / 2 - 0.05
    for side in (1, -1):                                  # +1 links, −1 rechts
        inner = (np.sign(kap) == side) & (np.abs(kap) > 1 / CURB_R_IN)
        outer = (np.sign(kap) == -side) & (np.abs(kap) > 1 / CURB_R_OUT)
        for a, b in _runs((inner | outer) & ok, ds):
            a0, b0 = max(a - 3, 0), min(b + 3, n)
            for p0 in range(a0, b0 - 1, int(CURB_PIECE / ds)):
                p1 = min(p0 + int(CURB_PIECE / ds) + 1, b0)
                if p1 - p0 < 3:
                    continue
                k = slice(p0, p1)
                PIECES.append((xy[k], s[k] - s[a0], side * (e - kw), side * e, r))


def poly_mask(cen):
    """Dreieckmittelpunkte (n,2) -> True, wenn auf der Runde."""
    if POLY is None or len(cen) == 0:
        return np.zeros(len(cen), bool)
    return shapely.contains_xy(POLY, cen[:, 0], cen[:, 1])


def _nrm(xy):
    t = np.gradient(xy, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.column_stack([-t[:, 1], t[:, 0]])


def add_kerbs(ke, kn, roadf, k, to_ac):
    e0, n0 = ke * 1000, kn * 1000
    V, UV, T = [], [], []
    base = 0
    for xy, u, oa, ob, r in PIECES:
        m = xy[len(xy) // 2]
        if not (e0 <= m[0] < e0 + 1000 and n0 <= m[1] < n0 + 1000):
            continue
        nr = _nrm(xy)
        A, B = xy + nr * oa, xy + nr * ob
        n = len(xy)
        v = np.empty((2 * n, 2))
        v[0::2], v[1::2] = A, B
        uv = np.empty((2 * n, 2))
        uv[0::2, 0] = uv[1::2, 0] = u / 2.0               # 1 m rot, 1 m weiß
        uv[0::2, 1], uv[1::2, 1] = 0.0, 1.0
        i = base + 2 * np.arange(n - 1)[:, None]
        tri = np.concatenate([i + [0, 1, 3], i + [0, 3, 2]])
        if oa > 0:                                        # linke Seite: Umlaufsinn umkehren (Normale nach oben)
            tri = tri[:, ::-1]
        V.append(v), UV.append(uv), T.append(tri)
        base += 2 * n
    if not V:
        return 0
    V, UV, T = np.vstack(V), np.vstack(UV), np.vstack(T)
    z = roadf(V[:, 0], V[:, 1]) + CURB_LIFT
    P = to_ac(V[:, 0], V[:, 1], z)
    up = np.tile(np.float32([0, 1, 0]), (len(P), 1))
    k.add_mesh(f"kerbs_{ke}_{kn}", P, T, "kerb_rk", normals=up, uv=UV.astype(np.float32), cast_shadows=False,
               lod_out=400.0, group=f"kerbs_{k.root_name}")
    return len(T) // 2


def kerb_dds():
    from PIL import Image
    from dds import dds_bc1
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[:, :32] = (196, 28, 26)
    rgb[:, 32:] = (236, 236, 230)
    rgb[:, 30:34] = (150, 150, 146)                       # feine Fuge zwischen den Feldern
    rgb[:, :2] = rgb[:, 62:] = (150, 150, 146)
    return dds_bc1(Image.fromarray(rgb))


def add_materials(k, imp):
    nm = (imp / "asphalt_nm.dds").exists()
    tex = {"txDiffuse": "asphalt.dds", "txNormal": "asphalt_nm.dds"} if nm else {"txDiffuse": "asphalt.dds"}
    k.add_material("road_rk", "ksPerPixelNM" if nm else "ksPerPixel",
                   {"ksAmbient": 0.27, "ksDiffuse": 0.27, "ksSpecular": 0.14, "ksSpecularEXP": 30.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, tex)
    k.add_texture("kerb_rk.dds", kerb_dds())
    k.add_material("kerb_rk", "ksPerPixel",
                   {"ksAmbient": 0.5, "ksDiffuse": 0.55, "ksSpecular": 0.15, "ksSpecularEXP": 15.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                   {"txDiffuse": "kerb_rk.dds"})


if __name__ == "__main__":
    import time
    from roads import load_roads
    import markings
    t = time.time()
    rl = load_roads()
    p = BUILD.parent / "data" / "bdlm" / "ortslage.wkb"
    ort = shapely.from_wkb(p.read_bytes()) if p.exists() else None
    if ort is not None:
        shapely.prepare(ort)
    init(rl, ort, markings.junctions(rl))
    km = sum(np.linalg.norm(np.diff(x, axis=0), axis=1).sum() for x, *_ in PIECES) / 1000
    print(f"{len(IDS)} Wege, Fläche {POLY.area / 1e6:.2f} km², {len(BRIDGE_IDS)} Brücken, "
          f"{len(PIECES)} Curb-Stücke {km:.1f} km  ({time.time() - t:.0f} s)")
    blks = sorted({(int(x[len(x) // 2, 0] // 1000), int(x[len(x) // 2, 1] // 1000)) for x, *_ in PIECES})
    print(len(blks), "Kacheln mit Curbs")
