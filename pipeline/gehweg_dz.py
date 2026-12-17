"""Höhenänderung durch ebene Gehwege.

build.build_tile legt je Kachel die Dreiecke ab, deren Höhe sich durch das Ebnen der Gehwege geändert hat
(build/gehweg_dz/KE_KN.npz: xy (n,3,2), dz (n,3)). Objekte, die auf DGM-Höhe stehen (Bäume, Bänke, Laternen),
holen sich hier die Änderung an ihrem Fußpunkt: lookup(x, y) -> dz (0 außerhalb).
"""
from pathlib import Path

import numpy as np
import shapely

DIR = Path(__file__).resolve().parent.parent / "build" / "gehweg_dz"
_CACHE = {}


def _tile(ke, kn):
    if (ke, kn) not in _CACHE:
        p = DIR / f"{ke}_{kn}.npz"
        if not p.exists():
            _CACHE[(ke, kn)] = None
        else:
            d = np.load(p)
            xy, dz = d["xy"], d["dz"].astype(float)
            tris = shapely.polygons(np.concatenate([xy, xy[:, :1]], 1)) if len(xy) else []
            _CACHE[(ke, kn)] = (xy, dz, shapely.STRtree(tris)) if len(xy) else None
    return _CACHE[(ke, kn)]


def lookup(x, y):
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    out = np.zeros(len(x))
    ke, kn = np.floor(x / 1000).astype(int), np.floor(y / 1000).astype(int)
    for key in set(zip(ke.tolist(), kn.tolist())):
        t = _tile(*key)
        if t is None:
            continue
        xy, dz, tree = t
        idx = np.nonzero((ke == key[0]) & (kn == key[1]))[0]
        pi, ti = tree.query(shapely.points(x[idx], y[idx]), predicate="intersects")
        if not len(pi):
            continue
        A, B, C = xy[ti, 0], xy[ti, 1], xy[ti, 2]
        px, py = x[idx[pi]], y[idx[pi]]
        den = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        w1 = ((B[:, 1] - C[:, 1]) * (px - C[:, 0]) + (C[:, 0] - B[:, 0]) * (py - C[:, 1])) / den
        w2 = ((C[:, 1] - A[:, 1]) * (px - C[:, 0]) + (A[:, 0] - C[:, 0]) * (py - C[:, 1])) / den
        w3 = 1 - w1 - w2
        val = w1 * dz[ti, 0] + w2 * dz[ti, 1] + w3 * dz[ti, 2]
        out[idx[pi]] = val                      # Gehweg/Gelände teilen Kanten -> Mehrfachtreffer gleichwertig
    return out
