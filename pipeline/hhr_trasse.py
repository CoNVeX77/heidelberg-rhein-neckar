"""Gelände entlang der alten Hockenheim-Waldschleife auf ein ruhiges Längsprofil legen.

Für den alten langen Hockenheimring als zusätzliches Layout (hockenheim_alt.py). Der Waldboden auf der früheren
Trasse ist heute dünig (DGM ±2,5 m quer, Erdwall an der Nordkurven-Ausfahrt 5 m) – die Rennstrecke lag eben.
hockenheim_alt.py profil schreibt build/hockenheim/alt/profil.npz (Stationen, Sollhöhe, Breite, Gradiermaske);
build.build_tile ruft apply() nach flat_areas: Gelände (z) und Wege (zr) innerhalb Fahrbahn + 4 m auf Sollhöhe − 6 cm,
außen über BANK m übergeblendet. Nicht im GP-Gelände (Fußabdruck hockenheim_baumfrei_vor_alt.wkb) und nicht im Motodrom.
In allen Layouts sichtbar als ebene Schneise (wie real die ehemalige Trasse).
"""
import numpy as np
import shapely

from config import BUILD

FILE = BUILD / "hockenheim" / "alt" / "profil.npz"
INNER = 4.0          # m hinter dem Fahrbahnrand voll auf Sollhöhe (Raster dort 4 m, points())
BANK = 8.0           # m Böschung
DROP = 0.06          # m unter der Fahrbahn (Kursband liegt +3,5 cm darüber)
_P = None


def _load():
    global _P
    if _P is None:
        if not FILE.exists():
            _P = False
            return _P
        from scipy.spatial import cKDTree
        d = np.load(FILE)
        lines = []
        for key in ("a", "b"):
            xy = d[f"xy_{key}"]
            lines.append(dict(xy=xy, z=d[f"z_{key}"], half=d[f"half_{key}"], g=d[f"g_{key}"].astype(float),
                              tree=cKDTree(xy)))
        foot = shapely.from_wkb((BUILD / "hockenheim_baumfrei_vor_alt.wkb").read_bytes())
        shapely.prepare(foot)
        allxy = np.vstack([ln["xy"] for ln in lines])
        _P = dict(lines=lines, foot=foot, box=(allxy.min(0) - 40, allxy.max(0) + 40))
    return _P


def far_cap(x, y, grid):
    """Die Fernstufe der Blöcke (build.add_far_block, 25-m-Raster + Waldkronen-Anhebung bis ~16 m) kannte die Schneise nicht -> ab 450 m von der
    Blockmitte lag der Wald-„Hügel“ über der Fahrbahn. -> (Maske im Korridor, Höchsthöhe dort = Sollhöhe)."""
    P = _load()
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.zeros(len(x), bool)
    cap = np.full(len(x), np.inf)
    if not P:
        return m, cap
    p = np.column_stack([x, y])
    for ln in P["lines"]:
        d, i = ln["tree"].query(p, distance_upper_bound=ln["half"].max() + 1.5 * grid + 2)
        ok = np.isfinite(d)
        i = np.where(ok, i, 0)
        ok &= d < ln["half"][i] + 1.5 * grid
        m |= ok
        cap = np.where(ok, np.minimum(cap, ln["z"][i]), cap)
    return m, cap


def apply(xy, z, zr):
    P = _load()
    if not P:
        return z, zr
    lo, hi = P["box"]
    m = (xy[:, 0] >= lo[0]) & (xy[:, 0] <= hi[0]) & (xy[:, 1] >= lo[1]) & (xy[:, 1] <= hi[1])
    if not m.any():
        return z, zr
    z, zr = np.asarray(z, float).copy(), np.asarray(zr, float).copy()
    idx = np.flatnonzero(m)
    p = xy[idx]
    W = np.zeros(len(idx))
    ZT = np.zeros(len(idx))
    for ln in P["lines"]:
        dist, i = ln["tree"].query(p, distance_upper_bound=ln["half"].max() + INNER + BANK + 5)
        ok = np.isfinite(dist)
        i = np.where(ok, i, 0)
        n = len(ln["xy"])
        t = ln["xy"][(i + 1) % n] - ln["xy"][(i - 1) % n]
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        q = p - ln["xy"][i]
        lat = np.abs(q[:, 0] * t[:, 1] - q[:, 1] * t[:, 0])
        along = np.abs(q[:, 0] * t[:, 0] + q[:, 1] * t[:, 1])
        ok &= along < 3.0
        e = ln["half"][i] + INNER
        w = np.clip(1.0 - (lat - e) / BANK, 0.0, 1.0)
        w = w * w * (3 - 2 * w) * ln["g"][i]
        w[~ok] = 0.0
        better = w > W
        W[better] = w[better]
        ZT[better] = ln["z"][i][better] - DROP
    if not (W > 0).any():
        return z, zr
    W[shapely.contains_xy(P["foot"], p[:, 0], p[:, 1])] = 0.0
    z[idx] = z[idx] + (ZT - z[idx]) * W
    zr[idx] = zr[idx] + (ZT - zr[idx]) * W
    return z, zr


CAP_FILE = BUILD / "hockenheim" / "komplett" / "cap.npz"
CAP_R = 2.0          # m neben Fahrbahn/Schulter noch voll gedeckelt
CAP_SLOPE = 0.5      # danach darf das Gelände so steil ansteigen (1:2)
_C = None


def _cap():
    global _C
    if _C is None:
        if not CAP_FILE.exists():
            _C = False
            return _C
        from scipy.spatial import cKDTree
        d = np.load(CAP_FILE)
        _C = dict(tree=cKDTree(d["xy"]), z=d["z"], box=(d["xy"].min(0) - 30, d["xy"].max(0) + 30))
    return _C


def cap(xy, z, zr):
    """Im GP-Gelände (foot) und im Motodrom wird nicht
    gradiert; dort lag das Blockgelände an beiden Gabelungen bis 21 cm ÜBER der alten Fahrbahn (Gras auf der Strecke,
    Schlag). Deckel: Gelände und Wege höchstens Fahrbahn/Schulter des alten Kurses − DROP (hockenheim_komplett schreibt
    die Punktwolke cap.npz aus den gebauten Netzen), außen 1:2 ansteigend. Senkt nur ab, hebt nie an."""
    C = _cap()
    if not C:
        return z, zr
    lo, hi = C["box"]
    m = (xy[:, 0] >= lo[0]) & (xy[:, 0] <= hi[0]) & (xy[:, 1] >= lo[1]) & (xy[:, 1] <= hi[1])
    if not m.any():
        return z, zr
    z, zr = np.asarray(z, float).copy(), np.asarray(zr, float).copy()
    idx = np.flatnonzero(m)
    # niedrigste Grenze aus allen Wolkenpunkten im Umkreis (nicht nur dem nächsten): an der Naht neigt sich die Fahrbahn
    # quer, der nächste Punkt (Schulter) lag bis 40 cm höher als die Fahrbahn unter demselben Geländedreieck
    dist, i = C["tree"].query(xy[idx], k=96, distance_upper_bound=CAP_R + 12.0)
    ok = np.isfinite(dist[:, 0])
    idx, dist, i = idx[ok], dist[ok], i[ok]
    zc = np.where(np.isfinite(dist), C["z"][np.minimum(i, len(C["z"]) - 1)], np.inf)
    lim = (zc - DROP + CAP_SLOPE * np.maximum(0.0, np.where(np.isfinite(dist), dist, 0.0) - CAP_R)).min(1)
    z[idx] = np.minimum(z[idx], lim)
    zr[idx] = np.minimum(zr[idx], lim)
    return z, zr


def cap_points(e0, n0, mask, step=4.0):
    """4-m-Raster um die gedeckelten Flächen (auch im GP-Gelände), sonst ziehen 16-m-Dreiecke das Gelände wieder hoch."""
    C = _cap()
    if not C:
        return np.zeros((0, 2))
    lo, hi = C["box"]
    if e0 + 1000 < lo[0] or e0 > hi[0] or n0 + 1000 < lo[1] or n0 > hi[1]:
        return np.zeros((0, 2))
    from scipy import ndimage
    c = np.arange(step / 2 + 1.0, 999.0, step)
    cc, rr = np.meshgrid(c, c)
    p = np.column_stack([e0 + cc.ravel(), n0 + 1000 - rr.ravel()])
    dist, _ = C["tree"].query(p, distance_upper_bound=CAP_R + 8.0)
    keep = np.isfinite(dist)
    if mask is not None and mask.any():
        near = ndimage.binary_dilation(mask, iterations=2)
        keep &= ~near[np.clip(rr.ravel().astype(int), 0, 999), np.clip(cc.ravel().astype(int), 0, 999)]
    return p[keep]


def points(e0, n0, mask, step=4.0):
    """Zusätzliche Geländepunkte (4-m-Raster) im Korridor – das Grundraster ist im flachen Wald 16 m, große Dreiecke
    würden ungradierte Ecken (Erdwall) bis in die Fahrbahn ziehen. mask: (1000,1000) Belag-Raster der Kachel."""
    P = _load()
    if not P:
        return np.zeros((0, 2))
    lo, hi = P["box"]
    if e0 + 1000 < lo[0] or e0 > hi[0] or n0 + 1000 < lo[1] or n0 > hi[1]:
        return np.zeros((0, 2))
    from scipy import ndimage
    c = np.arange(step / 2 + 1.0, 999.0, step)       # ungerade Meter: keine Doppelpunkte mit den 16/8/4-m-Rastern
    cc, rr = np.meshgrid(c, c)
    p = np.column_stack([e0 + cc.ravel(), n0 + 1000 - rr.ravel()])
    keep = np.zeros(len(p), bool)
    for ln in P["lines"]:
        dist, i = ln["tree"].query(p, distance_upper_bound=ln["half"].max() + INNER + BANK + 4)
        ok = np.isfinite(dist)
        i = np.where(ok, i, 0)
        keep |= ok & (dist < ln["half"][i] + INNER + BANK + 2) & (ln["g"][i] > 0)
    if mask is not None and mask.any():
        near = ndimage.binary_dilation(mask, iterations=2)
        ri = np.clip(rr.ravel().astype(int), 0, 999)
        ci = np.clip(cc.ravel().astype(int), 0, 999)
        keep &= ~near[ri, ci]
    keep &= ~shapely.contains_xy(P["foot"], p[:, 0], p[:, 1])
    return p[keep]
