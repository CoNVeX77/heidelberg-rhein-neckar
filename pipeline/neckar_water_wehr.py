"""Neckar-Überlagerung (neckar_water.kn5) am Wehr Guttenbach nachführen
. Vorher (neckar_water_gesamt2.py): Eckpunkte im Guttenbach-Korridor bekamen den Pegel ihres Teilstücks;
Dreiecke über der Wehr-/Schleusenschnittlinie wurden schräg (Ecken oben/unten) und lagen bis 4,9 m unter dem Blockwasser.
Jetzt: Im Korridor (neckar_pegel._achse()['k']) werden Dreiecke an den Schnittlinien zerteilt (konvexe Teile, Fächer),
jedes Teil bekommt den Pegel seines Teilstücks (pegel_an am Teil-Innenpunkt) + UEBER; übrige Eckpunkte im Korridor wie
gehabt pegel_an + UEBER (neuer Pegel UNTEN 127,86). Meshes ohne Punkte im Korridor bleiben Byte für Byte.
Auch Dreiecke über den Schleusenkammern Guttenbach (schleuse_guttenbach.KAMMERN) werden am
Kammerumriss zerteilt; die Teile in den Kammern bekommen deren Pegel (Unterwasser). Vorher lag die Überlagerung mit
133,48 m (Oberwasser) über der ganzen Nordkammer, das Blockwasser darunter auf 127,86. Nicht konvexe Teile (Stemmtor-
Knick) werden mit shapely trianguliert statt als Fächer.
python neckar_water_wehr.py EIN.kn5 AUS.kn5"""
import sys

import numpy as np
import shapely
from shapely.ops import split

import neckar_pegel as NP
import neckar_water_gesamt as NWG
from config import ORIGIN_E, ORIGIN_N
from kn5 import KN5
from kn5_read import read

UEBER = NWG.UEBER


def pegel_max(x, y):
    """Wie neckar_pegel.pegel_an, aber bei sich überlappenden DLM-Wasserflächen der HÖCHSTE Pegel (= sichtbares
    Blockwasser, im Block liegen beide Flächen übereinander), sonst nächstes Teilstück bis 60 m."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = NP.pegel_an(x, y)
    st = NP.stuecke_rahmen()
    polys = [q for q, _ in st]
    lv = np.array([v for _, v in st])
    tree = shapely.STRtree(polys)
    i_pt, i_q = tree.query(shapely.points(x, y), predicate="intersects")
    if len(i_pt):
        zz = np.full(len(x), -np.inf)
        np.maximum.at(zz, i_pt, lv[i_q])
        z = np.where(np.isfinite(zz), zz, z)
    import schleuse_guttenbach as SG          # in den Kammern immer Unterwasser (auch zwischen Tor und
    if SG.AKTIV and len(x):                   # DLM-Kammerfläche, wo sonst das nächste Oberwasser-Stück galt)
        z = np.where(shapely.contains_xy(SG.flaeche(), x, y), NP.UNTEN, z)
    return z


def _bary(a, b, c, p):
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-12:
        return np.array([1.0, 0.0, 0.0])
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.array([1.0 - v - w, v, w])


def _dreiecke(q):
    """Teilfläche -> Liste Dreiecke (je 3 Punkte, 2D); konvex: Fächer, sonst shapely-Triangulation."""
    ring = np.asarray(q.exterior.coords)[:-1]
    if q.convex_hull.area - q.area < 1e-6 * max(q.area, 1.0) and not q.interiors:
        return [np.array([ring[0], ring[j], ring[j + 1]]) for j in range(1, len(ring) - 1)]
    f = getattr(shapely, "constrained_delaunay_triangles", None)
    if f is not None:
        tri = shapely.get_parts(f(q))
    else:
        tri = [t for t in shapely.get_parts(shapely.delaunay_triangles(q)) if q.contains(t.centroid)]
    return [np.asarray(t.exterior.coords)[:3] for t in tri if t.area > 1e-6]


def nachfuehren(m, korr, cut, kam=None):
    v = np.array(m["v"], np.float64)
    I = np.asarray(m["i"]).reshape(-1, 3)
    E, N = v[:, 0] + ORIGIN_E, ORIGIN_N - v[:, 2]
    kk = shapely.contains_xy(korr, E, N)
    if not kk.any():
        return None, 0, 0
    zp = pegel_max(E, N)
    neu = np.where(kk & np.isfinite(zp), zp + UEBER - 100.0, v[:, 1])
    V = v.copy()
    V[:, 1] = neu
    # Dreiecke mit Eckpunkten verschiedenen Pegels (im Korridor) zerteilen
    lv = np.where(kk & np.isfinite(zp), zp, np.nan)
    tl = lv[I]
    schraeg = np.isfinite(tl).all(1) & (np.nanmax(tl, 1) - np.nanmin(tl, 1) > 0.5)
    if kam is not None and not kam.is_empty:          # Dreiecke über den Schleusenkammern
        ik = np.nonzero(kk[I].any(1) & ~schraeg)[0]
        if len(ik):
            tp = shapely.polygons(np.stack([E[I[ik]], N[I[ik]]], -1))
            hit = shapely.intersection(tp, kam)
            schraeg[ik[shapely.area(hit) > 1e-3]] = True
    keep = I[~schraeg]
    extra_v, extra_i = [], []
    n0 = len(V)
    for t in I[schraeg]:
        P2 = np.column_stack([E[t], N[t]])
        poly = shapely.Polygon(P2)
        teile = [poly]
        for ln in shapely.get_parts(cut):
            teile = [q for st in teile for q in (shapely.get_parts(split(st, ln)) if st.intersects(ln) else [st])]
        if kam is not None and not kam.is_empty and poly.intersects(kam):    # Kammerumriss
            teile = [g for st in teile for g in
                     list(shapely.get_parts(shapely.intersection(st, kam))) + list(shapely.get_parts(shapely.difference(st, kam)))]
        for q in teile:
            if q.geom_type != "Polygon" or q.area < 1e-4:
                continue
            r = q.representative_point()
            z = pegel_max([r.x], [r.y])[0]
            if not np.isfinite(z):
                z = float(np.nanmean(tl[np.isfinite(tl)])) if np.isfinite(tl).any() else NP.MITTE
            s_t = np.cross(P2[1] - P2[0], P2[2] - P2[0])
            ring = np.asarray(q.exterior.coords)[:-1]
            konvex = q.convex_hull.area - q.area < 1e-6 * max(q.area, 1.0) and not q.interiors
            gruppen = [(ring, [(0, j, j + 1) for j in range(1, len(ring) - 1)])] if konvex else \
                [(t3, [(0, 1, 2)]) for t3 in _dreiecke(q)]       # Fächer (konvex) wie bisher, sonst Triangulation
            for pts, fan in gruppen:
                base = n0 + len(extra_v)
                for p in pts:
                    b = _bary(P2[0], P2[1], P2[2], p)
                    row = (b[:, None] * v[t]).sum(0)
                    row[0], row[2] = p[0] - ORIGIN_E, ORIGIN_N - p[1]
                    row[1] = z + UEBER - 100.0
                    extra_v.append(row)
                for i0, i1, i2 in fan:
                    tri = [base + i0, base + i1, base + i2]
                    # Umlaufsinn wie das Ausgangsdreieck (von oben gesehen)
                    s_n = np.cross(pts[i1] - pts[i0], pts[i2] - pts[i0])
                    extra_i.append(tri if np.sign(s_t) == np.sign(s_n) else tri[::-1])
    if extra_v:
        V = np.vstack([V, np.array(extra_v)])
        keep = np.vstack([keep, np.array(extra_i)])
    m = dict(m)
    m["v"] = V.astype(np.float32)
    m["i"] = keep.astype(np.int64).ravel()
    return m, int(schraeg.sum()), int(kk.sum())


def main(ein, aus):
    tex, mats, mesh, _ = read(ein)
    c = NP._achse()
    korr, cut = c["k"], c["cut"]
    import schleuse_guttenbach as SG
    kam = SG.flaeche() if SG.AKTIV else None
    k = KN5("neckar_water")
    for nm, b in tex:
        k.add_texture(nm, b)
    k.add_material("water", "ksPerPixel", {"ksAmbient": .45, "ksDiffuse": .45, "ksSpecular": .08,
                                           "ksSpecularEXP": 20., "ksEmissive": (0., 0., 0.), "ksAlphaRef": 0.},
                   {"txDiffuse": "neckar_water.dds"})
    n_m = n_t = n_p = 0
    for m in mesh:
        mm, ns, np_ = nachfuehren(m, korr, cut, kam)
        if mm is not None:
            n_m += 1
            n_t += ns
            n_p += np_
            m = mm
        v = np.asarray(m["v"], np.float32)
        k.nodes.append(KN5._mesh_bytes(m["name"], v[:, 0:3], v[:, 3:6], v[:, 6:8], v[:, 8:11],
                                       np.asarray(m["i"]).astype(np.int64), 0, m["cast_shadows"], m["visible"],
                                       m["transparent"], 0, m["lod_in"], m["lod_out"], m["renderable"]))
    k.write(aus)
    print(f"{n_m} Meshes im Korridor, {n_p} Eckpunkte auf festen Pegel, {n_t} schräge Dreiecke zerteilt -> {aus}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
