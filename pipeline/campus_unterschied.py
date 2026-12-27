"""Unterschied der Campus-Blöcke ohne und mit neuen Straßen als Zusatzmodell. Verfahren: emmertsgrund_unterschied.py.

    python campus_unterschied.py KARTENORDNER BAU ZIEL    -> ZIEL/campus_strassen.kn5, ZIEL/weg.pkl
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

import emmertsgrund_unterschied as U
from campus_netz import BLOECKE, BOX
from kn5 import KN5


class _KN5(KN5):
    """Netznamen des Campus statt Emmertsgrund"""

    @staticmethod
    def _mesh_bytes(name, *a, **k):
        return KN5._mesh_bytes(name.replace("_emmertsgrund_", "_campus_"), *a, **k)


def merkmal(t):
    """Wie U.merkmal, dazu dritte Momente. Schwerpunkt und Seitenlängen allein unterscheiden ein Dreieck nicht von dem um seinen
    Schwerpunkt um 180 Grad gedrehten: Im Raster der Fahrbahn galt so ein neues Dreieck als altes und fehlte (Löcher im Belag, 24.12.)."""
    t = np.asarray(t, float)
    d = t - t.mean(1, keepdims=True)
    q = np.maximum((d ** 2).sum(-1).max(1), 1e-12)[:, None]
    x, y, z = d[:, :, 0], d[:, :, 1], d[:, :, 2]
    return np.c_[_merkmal(t), np.stack([(a * b * c).sum(1) for a, b, c in ((x, x, x), (x, x, z), (x, z, z), (z, z, z), (y, y, y))], 1) / q]


_merkmal = U.merkmal


def unterschied(a, b):
    """U.unterschied mit dem eindeutigen Merkmal"""
    U.merkmal = merkmal
    try:
        return U.unterschied(a, b)
    finally:
        U.merkmal = _merkmal


def schreiben(neu, koepfe, ziel, wurzel, zelle=U.ZELLE, sicht=U.SICHT, **k):
    alt = U.KN5, U.ZELLE, U.SICHT
    U.KN5, U.ZELLE, U.SICHT = _KN5, zelle, sicht
    try:
        return U.schreiben(neu, koepfe, ziel, wurzel, **k)
    finally:
        U.KN5, U.ZELLE, U.SICHT = alt


def flaechen(t):
    """Grundrisse der Dreiecke (AC x, z), auch senkrechte; 5 cm Zugabe verbindet Nachbarn"""
    p = t[:, :, [0, 2]].astype(float)
    return shapely.buffer(shapely.convex_hull(shapely.multipoints(p)), .05, quad_segs=1)


def nur_campus(alt, neu, block):
    """Die Höhenangleichung wirkt bis in ferne Straßen. Zusammenhängende Änderungsflächen, die den Campus nicht berühren, bleiben wie sie sind.
    Alte und neue Dreiecke einer Fläche haben denselben Rand, deshalb entsteht dabei keine Lücke."""
    t = [v[0] for d in (alt, neu) for v in d.values()]
    f = shapely.union_all(np.concatenate([flaechen(x) for x in t]), grid_size=.01)
    teile = np.array(shapely.get_parts(f))
    feld = shapely.box(BOX[0] - 476000, 5469000 - BOX[3], BOX[2] - 476000, 5469000 - BOX[1])
    weg = teile[~shapely.intersects(teile, feld)]
    print(block, len(teile), "Änderungsflächen, ohne Verbindung zum Campus", len(weg), "mit", round(shapely.area(weg).sum()), "m²")
    b = shapely.STRtree(weg)

    def sieb(d):
        r = {}
        for k, (a, m) in d.items():
            j = np.ones(len(a), bool)
            if len(weg):
                j[b.query(shapely.points(a[:, :, [0, 2]].astype(float).mean(1)), predicate="intersects")[0]] = False
            if j.any():
                r[k] = a[j], m
        return r
    return sieb(alt), sieb(neu), shapely.union_all(weg)


def _grundriss(t):
    return shapely.polygons(np.asarray(t[:, :, [0, 2]], float))


def _teilen(t, g, mat):
    """Teil des Dreiecks (3, 11) im Grundriss g als Dreiecke in derselben Ebene; mat road: Textur der Fahrbahn"""
    p = t[:, [0, 2]].astype(float)
    d = np.linalg.det(np.c_[p[1] - p[0], p[2] - p[0]])
    aus = []
    for q in shapely.get_parts(g):
        if q.geom_type != "Polygon" or q.area < 1e-6:
            continue
        for x in shapely.get_parts(shapely.constrained_delaunay_triangles(q)):
            c = shapely.get_coordinates(x)[:3]
            e = np.linalg.det(np.c_[c[1] - c[0], c[2] - c[0]])
            if abs(e) < 1e-7:
                continue
            c = c if e * d > 0 else c[::-1]
            uv = np.linalg.solve(np.c_[p[1] - p[0], p[2] - p[0]], (c - p[0]).T).T
            z = (np.c_[1 - uv.sum(1), uv] @ t.astype(float)).astype(t.dtype)
            z[:, [0, 2]] = c
            if mat == "road":
                w = np.c_[c[:, 0], -c[:, 1]] * .2
                z[:, 6:8] = w - np.floor(w.min(0))
            aus.append(z)
    return aus


def naht_schliessen(karte, neu, weg):
    """Wo der Neubau an Einmündungen einen Geländestreifen (0,4 m) lässt, der vorher Fahrbahn war, bekommt der Streifen wieder Fahrbahnbelag.
    Die Geländedreiecke werden am Rand geteilt, Höhen und Ebenen bleiben."""
    boden = ("1GRASS", "1DIRT")
    for e, n in BLOECKE:
        d = f"block_{e}_{n}.kn5"
        live = U.netze(karte / d)
        fort = weg[d]
        rest = []
        for k, (t, _) in live.items():
            if k[0].startswith("1ROAD"):
                f = np.concatenate([v for q, v in fort.items() if q[1:] == k[1:]] or [np.zeros((0, 3, 3))])
                rest.append(t[cKDTree(merkmal(f)).query(merkmal(t[:, :, :3]))[0] > U.TOL] if len(f) else t)
        a = shapely.union_all(_grundriss(np.concatenate([t[:, :, :3] for k, (t, _) in live.items() if k[0].startswith("1ROAD")])), grid_size=.0005)
        b = shapely.union_all(shapely.buffer(_grundriss(np.concatenate([t[:, :, :3] for t in rest] + [q[3][:, :, :3] for q in neu if q[0].startswith("1ROAD")])), .002, join_style="mitre"), grid_size=.0005)
        s = a.difference(b).buffer(-.002).buffer(.006, join_style="mitre")
        s = shapely.union_all([g for g in shapely.get_parts(s) if g.area > 1e-3])
        if s.is_empty:
            continue
        shapely.prepare(s)
        band, netz = [], next(q[4] for q in neu if q[0] == "1ROAD" and q[1] == "road")
        for i, (art, mat, sicht, t, m) in enumerate(neu):
            if not art.startswith(boden):
                continue
            g = _grundriss(t)
            j = np.flatnonzero(shapely.intersects(s, g))
            j = j[shapely.area(shapely.intersection(g[j], s)) > 1e-6]
            if len(j):
                behalten = [x for q in j for x in _teilen(t[q], g[q].difference(s), mat)]
                band += [x for q in j for x in _teilen(t[q], g[q].intersection(s), "road")]
                neu[i] = art, mat, sicht, np.concatenate([np.delete(t, j, 0), *([np.stack(behalten)] if behalten else [])]), m
        f = shapely.union_all(_grundriss(np.stack(band)), grid_size=.0005) if band else shapely.Polygon()
        offen = [g for g in shapely.get_parts(s.difference(f.buffer(.008))) if g.area > 1e-3]
        print(d, "Nahtstreifen", len(shapely.get_parts(s)), "mit", round(s.area, 2), "m² als Fahrbahn,", len(band), "Dreiecke, noch offen", [np.round(g.centroid.coords[0], 1).tolist() for g in offen])
        if band:
            neu.append(("1ROAD", "road", True, np.stack(band), netz))


def main(karte, bau, ziel):
    ziel.mkdir(parents=True, exist_ok=True)
    neu, weg, fremd = [], {}, []
    for e, n in BLOECKE:
        d = f"block_{e}_{n}.kn5"
        alt, dazu = unterschied(U.netze(bau / "ohne" / d), U.netze(bau / "mit" / d))
        alt, dazu, f = nur_campus(alt, dazu, d)
        fremd.append(f)
        weg[d] = {k: v[0][:, :, :3].astype(np.float32) for k, v in alt.items()}
        neu += [(*k, *v) for k, v in dazu.items()]
        fa, fn, m = U.ferngelaende(karte / d, bau / "ohne" / d, bau / "mit" / d, d)
        mat = f"far_{e}_{n}"
        if len(fa):
            weg[d]["far", mat, True] = fa[:, :, :3].astype(np.float32)
        if len(fn):
            neu.append((mat, mat, True, fn, m))
        print(d, "Ferngelände weg", len(fa), "neu", len(fn))
        print(d, "weg", {k[0] + ":" + k[1]: len(v) for k, v in weg[d].items()})
        print(d, "neu", {k[0] + ":" + k[1]: len(v[0]) for k, v in dazu.items()})
    naht_schliessen(karte, neu, weg)
    k = [karte / f"block_{e}_{n}.kn5" for e, n in BLOECKE] + [bau / "mit" / f"block_{e}_{n}.kn5" for e, n in BLOECKE]
    print(schreiben(neu, k, ziel / "campus_strassen.kn5", "campus_strassen"), "Netze")
    pickle.dump(weg, open(ziel / "weg.pkl", "wb"), 4)
    (ziel / "fremd.wkb").write_bytes(shapely.to_wkb(shapely.union_all(fremd)))      # AC x, z: hier bleibt alles beim Alten


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
