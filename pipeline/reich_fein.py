"""Örtlich feineres Fahrbahnnetz an den Einmündungen der Ortsstraßen."""
import numpy as np
import shapely

FLAECHE, RADIUS = .8, 26.            # m² größtes Dreieck, m um den Knoten
KNOTEN = []


def feinnetz(V, T, belag, R):
    """Fahrbahnnetz um die Knoten örtlich feiner vernetzen; alle Kanten am Rand des Bereichs und des Belags bleiben. -> (V, T) oder None"""
    import triangle
    lo, hi = V.min(0), V.max(0)
    ganz = None
    for K in KNOTEN:
        o, r = np.asarray(K, float), RADIUS
        if (o < lo - r).any() or (o > hi + r).any():
            continue
        zone = R.intersection(shapely.Point(o).buffer(r))
        c = V[T].mean(1)
        n = np.flatnonzero(np.hypot(*(c - o).T) < r + 5)
        n = n[belag[n] if len(belag) == len(T) else np.zeros(len(n), bool)]
        n = n[shapely.contains_xy(zone, c[n, 0], c[n, 1])]
        if len(n) < 4:
            continue
        k = np.sort(np.concatenate([T[n][:, [0, 1]], T[n][:, [1, 2]], T[n][:, [2, 0]]]), 1)
        k, zahl = np.unique(k, axis=0, return_counts=True)
        k = k[zahl == 1]
        rand = np.unique(k)
        platz = np.full(len(V), -1)
        platz[rand] = np.arange(len(rand))
        loch = shapely.union_all(shapely.polygons(V[T[n]]))
        m = V[rand].mean(0)                                             # kleine Zahlen für Triangle
        ein = dict(vertices=V[rand] - m, segments=platz[k])
        lb = [np.asarray(g.representative_point().coords[0]) - m for g in (shapely.get_parts(loch)) for g in [g]]
        loecher = [np.asarray(shapely.Polygon(i).representative_point().coords[0]) - m for g in shapely.get_parts(loch) for i in g.interiors]
        if loecher:
            ein["holes"] = np.array(loecher)
        del lb
        t = triangle.triangulate(ein, "pq25YYa%.3f" % FLAECHE)
        v, f = t["vertices"] + m, t["triangles"]
        cc = v[f].mean(1)
        f = f[shapely.contains_xy(loch, cc[:, 0], cc[:, 1])]
        nr = np.r_[rand, len(V) + np.arange(len(v) - len(rand))]
        if len(v) < len(rand) or np.abs(v[:len(rand)] - V[rand]).max() > 1e-6:
            raise ValueError("Feinnetz: Randecken verschoben")
        d = v[f]
        d = (d[:, 1, 0] - d[:, 0, 0]) * (d[:, 2, 1] - d[:, 0, 1]) - (d[:, 2, 0] - d[:, 0, 0]) * (d[:, 1, 1] - d[:, 0, 1])
        if abs(d.sum() / 2 - loch.area) > .01 or (len(d) and d.min() <= 0):
            print("Ort: Feinnetz am Knoten", K, "deckt nicht (%.3f m²), altes Netz bleibt" % (d.sum() / 2 - loch.area))
            continue
        V = np.vstack([V, v[len(rand):]])
        T = np.vstack([np.delete(T, n, 0), nr[f]])
        belag = np.r_[np.delete(belag, n), np.ones(len(f), bool)]
        ganz = V, T
        print("Ort: Feinnetz", K, len(n), "->", len(f), "Dreiecke")
    return ganz


def einbau(knoten):
    """Nur für den laufenden Prozess"""
    import build
    KNOTEN[:] = knoten
    dichter, dreiecke, tile = build._refine_dev, build.triangulate_robust, build.build_tile
    zu = dict(n=0, letzte=None, fein=None, fertig=False)

    def _tile(*a, **k):
        zu.update(n=0, letzte=None, fein=None, fertig=False)
        return tile(*a, **k)

    def _dreiecke(*q):
        if zu["fein"] is not None:
            t, zu["fein"] = zu["fein"], None
            return t
        zu["letzte"] = q
        return dreiecke(*q)

    def _dichter(V, T, R, road_z):
        """Nachverdichtung wie immer, zuletzt das örtliche Feinnetz"""
        if zu["fertig"]:
            return np.zeros((0, 2))
        zu["n"] += 1
        p = dichter(V, T, R, road_z)
        if len(p) and zu["n"] < 3:
            return p
        if len(p):
            lv, segs, pts, reg = zu["letzte"]
            t = dreiecke(lv, segs, np.vstack([pts, p]) if len(pts) else p, reg)
            V, T = t["vertices"], t["triangles"]
        c = V[T].mean(1)
        f = feinnetz(V, T, shapely.contains_xy(zu["R"], c[:, 0], c[:, 1]), zu["R"]) if zu.get("R") is not None else None
        if f is None:
            return p
        zu["fertig"] = True
        zu["fein"] = dict(vertices=f[0], triangles=f[1])
        return p if len(p) else V[:1] * 1.0
    # die Fahrbahnfläche der Kachel steht in _refine_zone(cand, R)
    zone = build._refine_zone

    def _zone(cand, R):
        shapely.prepare(R)
        zu["R"] = R if not R.is_empty else None
        return zone(cand, R)
    build._refine_zone = _zone
    build._refine_dev, build.triangulate_robust, build.build_tile = _dichter, _dreiecke, _tile
