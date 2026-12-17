"""Mittelstreifen zwischen zwei Richtungsfahrbahnen glätten
.

Geländepunkte im Mittelstreifen bekamen die DGM-Höhe, die Fahrbahnen ihr geglättetes Längsprofil -> ±0,5 m Unterschied,
sichtbar als Erdspitzen/Gruben zwischen den Fahrbahnen auf allen Autobahnen. Im schmalen Mittelstreifen (Abstand der
Fahrbahnränder < GAP_FULL, auslaufend bis GAP_MAX) folgt das Gelände jetzt der Fahrbahn-Höhenfunktion (Mischung beider
Fahrbahnprofile) plus 2 cm.

  weight(xy, cand, eligible) -> Gewicht 0..1 je Punkt (0 = Gelände bleibt)
"""
import numpy as np
import shapely

HW = ("motorway", "trunk")
GAP_FULL = 7.0        # m zwischen den Fahrbahnrändern: bis hier volle Wirkung
GAP_MAX = 11.0        # m: ab hier keine Wirkung (breiter Mittelstreifen behält sein Gelände)
SEARCH = 14.0         # m: Suchabstand von der Fahrbahnachse aus gesehen (Rand + GAP_MAX)
RAISE = 0.02


def carriageways(cand):
    return [r for r in cand if r["hw"] in HW and not r.get("tunnel") and not r.get("bridge")
            and (r["oneway"] in ("yes", "1", "-1") or r["hw"] == "motorway")]


LINEAR = True         # Zielhöhe = lineare Verbindung der beiden Fahrbahnränder (False = road_z + RAISE)
EDGE_IN = 0.10        # m: Randhöhe so weit innerhalb der Fahrbahn abgreifen


def _edges(xy, cand, eligible):
    """-> Gewicht je Punkt und für gewichtete Punkte: Index, Randpunkte a/b (innen), Randabstände da/db."""
    out = np.zeros(len(xy))
    empty = (out, np.zeros(0, int), np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0))
    mw = carriageways(cand)
    if len(mw) < 2:
        return empty
    idx = np.flatnonzero(eligible)
    if not len(idx):
        return empty
    lines = np.array([r["line"] for r in mw])
    half = np.array([r["w"] / 2 for r in mw])
    tree = shapely.STRtree(lines)
    pts = shapely.points(xy[idx])
    pi, ri = tree.query(pts, predicate="dwithin", distance=float(half.max()) + SEARCH)
    if not len(pi):
        return empty
    P = xy[idx][pi]
    near = shapely.get_coordinates(shapely.line_interpolate_point(lines[ri], shapely.line_locate_point(lines[ri], pts[pi])))
    vec = near - P
    dist = np.linalg.norm(vec, axis=1)
    d_edge = dist - half[ri]
    vec /= np.maximum(dist, 1e-9)[:, None]
    edge_in = near - vec * (half[ri] - EDGE_IN)[:, None]
    order = np.lexsort((d_edge, pi))                       # je Punkt nach Randabstand sortiert
    pi, ri, d_edge, vec, edge_in = pi[order], ri[order], d_edge[order], vec[order], edge_in[order]
    start = np.flatnonzero(np.r_[True, pi[1:] != pi[:-1]])
    end = np.r_[start[1:], len(pi)]
    K, EA, EB, DA, DB = [], [], [], [], []
    for a, b in zip(start, end):
        if b - a < 2 or d_edge[a] <= 0.0:
            continue
        opp = np.flatnonzero((vec[a + 1:b] @ vec[a] < -0.5) & (d_edge[a + 1:b] > 0.0))
        if not len(opp):
            continue
        o = a + 1 + opp[0]
        gap = d_edge[a] + d_edge[o]
        if gap < GAP_MAX:
            out[idx[pi[a]]] = min(1.0, (GAP_MAX - gap) / (GAP_MAX - GAP_FULL))
            K.append(idx[pi[a]]); EA.append(edge_in[a]); EB.append(edge_in[o]); DA.append(d_edge[a]); DB.append(d_edge[o])
    return out, np.array(K, int), np.array(EA).reshape(-1, 2), np.array(EB).reshape(-1, 2), np.array(DA), np.array(DB)


def weight(xy, cand, eligible):
    return _edges(xy, cand, eligible)[0]


def apply(xy, z, zr, cand, eligible, road_z=None):
    """z: Geländehöhen, zr: Fahrbahn-Höhenfunktion an denselben Punkten -> neue Höhen.
    Mit road_z (und LINEAR): Ziel = lineare Verbindung der Randhöhen beider Fahrbahnen + RAISE."""
    if LINEAR and road_z is not None:
        w, K, EA, EB, DA, DB = _edges(xy, cand, eligible)
        target = zr + RAISE
        if len(K):
            ha = np.asarray(road_z(EA[:, 0], EA[:, 1]), float)
            hb = np.asarray(road_z(EB[:, 0], EB[:, 1]), float)
            t = target.copy()
            t[K] = (ha * DB + hb * DA) / np.maximum(DA + DB, 1e-6) + RAISE
            target = t
        return np.where(w > 0, z + w * (target - z), z)
    w = weight(xy, cand, eligible)
    return np.where(w > 0, z + w * (zr + RAISE - z), z)
