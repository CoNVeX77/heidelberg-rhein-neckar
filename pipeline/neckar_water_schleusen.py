"""Neckar-Überlagerung (neckar_water.kn5) über den Schleusenkammern aus schleusen.py nachführen
. Läuft NACH neckar_water_wehr.py.
Vorher lag die Überlagerung in den Kammern Heidelberg, Neckargemünd und Rockenau auf eigenen Höhen (102,4–128,8), bis 3,8 m
über dem neuen Kammerwasser (schleusen.PEGEL). Jetzt: Dreiecke, die eine Kammer berühren, werden am Kammerumriss zerteilt;
Teile in der Kammer bekommen PEGEL + UEBER, Teile außerhalb behalten ihre Höhe (baryzentrisch). Meshes ohne Kammerberührung
bleiben Byte für Byte.
python neckar_water_schleusen.py EIN.kn5 AUS.kn5"""
import sys

import numpy as np
import shapely

import schleusen
from config import ORIGIN_E, ORIGIN_N
from kn5 import KN5
from kn5_read import read
from neckar_water_wehr import UEBER, _bary, _dreiecke


def nachfuehren(m, ka):
    v = np.array(m["v"], np.float64)
    I = np.asarray(m["i"]).reshape(-1, 3)
    if not len(I):
        return None, 0
    E, N = v[:, 0] + ORIGIN_E, ORIGIN_N - v[:, 2]
    kf = shapely.union_all([k for k, _ in ka])
    x0, y0, x1, y1 = kf.bounds
    tE, tN = E[I], N[I]
    vor = (tE.max(1) >= x0) & (tE.min(1) <= x1) & (tN.max(1) >= y0) & (tN.min(1) <= y1)
    if not vor.any():
        return None, 0
    ik = np.nonzero(vor)[0]
    tp = shapely.polygons(np.stack([tE[ik], tN[ik]], -1))
    hit = np.zeros(len(I), bool)
    hit[ik[shapely.area(shapely.intersection(tp, kf)) > 1e-3]] = True
    if not hit.any():
        return None, 0
    keep = I[~hit]
    extra_v, extra_i = [], []
    n0 = len(v)
    for t in I[hit]:
        P2 = np.column_stack([E[t], N[t]])
        poly = shapely.Polygon(P2)
        s_t = np.cross(P2[1] - P2[0], P2[2] - P2[0])
        teile = [(g, s["pegel"]) for k, s in ka for g in shapely.get_parts(shapely.intersection(poly, k))]
        teile += [(g, None) for g in shapely.get_parts(shapely.difference(poly, kf))]
        for q, pegel in teile:
            if q.geom_type != "Polygon" or q.area < 1e-4:
                continue
            ring = np.asarray(q.exterior.coords)[:-1]
            konvex = q.convex_hull.area - q.area < 1e-6 * max(q.area, 1.0) and not q.interiors
            gruppen = [(ring, [(0, j, j + 1) for j in range(1, len(ring) - 1)])] if konvex else \
                [(t3, [(0, 1, 2)]) for t3 in _dreiecke(q)]
            for pts, fan in gruppen:
                base = n0 + len(extra_v)
                for p in pts:
                    b = _bary(P2[0], P2[1], P2[2], p)
                    row = (b[:, None] * v[t]).sum(0)
                    row[0], row[2] = p[0] - ORIGIN_E, ORIGIN_N - p[1]
                    if pegel is not None:
                        row[1] = pegel + UEBER - 100.0
                    extra_v.append(row)
                for i0, i1, i2 in fan:
                    tri = [base + i0, base + i1, base + i2]
                    s_n = np.cross(pts[i1] - pts[i0], pts[i2] - pts[i0])
                    extra_i.append(tri if np.sign(s_t) == np.sign(s_n) else tri[::-1])
    V = v
    if extra_v:
        V = np.vstack([v, np.array(extra_v)])
        keep = np.vstack([keep, np.array(extra_i)]) if len(keep) else np.array(extra_i)
    m = dict(m)
    m["v"] = V.astype(np.float32)
    m["i"] = np.asarray(keep).astype(np.int64).ravel()
    return m, int(hit.sum())


def main(ein, aus):
    tex, mats, mesh, _ = read(ein)
    ka = schleusen._kammern()
    k = KN5("neckar_water")
    for nm, b in tex:
        k.add_texture(nm, b)
    k.add_material("water", "ksPerPixel", {"ksAmbient": .45, "ksDiffuse": .45, "ksSpecular": .08,
                                           "ksSpecularEXP": 20., "ksEmissive": (0., 0., 0.), "ksAlphaRef": 0.},
                   {"txDiffuse": "neckar_water.dds"})
    n_m = n_t = 0
    for m in mesh:
        mm, nt = nachfuehren(m, ka) if ka else (None, 0)
        if mm is not None:
            n_m += 1
            n_t += nt
            m = mm
        v = np.asarray(m["v"], np.float32)
        k.nodes.append(KN5._mesh_bytes(m["name"], v[:, 0:3], v[:, 3:6], v[:, 6:8], v[:, 8:11],
                                       np.asarray(m["i"]).astype(np.int64), 0, m["cast_shadows"], m["visible"],
                                       m["transparent"], 0, m["lod_in"], m["lod_out"], m["renderable"]))
    k.write(aus)
    print(f"{n_m} Meshes über Schleusenkammern, {n_t} Dreiecke zerteilt -> {aus}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
