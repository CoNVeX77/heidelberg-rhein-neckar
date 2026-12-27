"""Höhenänderung D(E, N) der Stufe L 590 als stetige Funktion: auf der Fahrbahn neue minus alte Höhe, daneben läuft sie
auf 5 bis 9 m aus. Alles, was auf dem Boden liegt oder steht, bekommt dieselbe Änderung, deshalb entsteht zwischen den Netzen keine Naht."""
import pickle

import numpy as np
import shapely
from scipy.spatial import cKDTree

import l590_basis as B
from l590_feld import ST, bilinear, glatt

VOLL, WEIT, WEIT1 = .4, 5., 9.          # m neben dem Rand: ganz / aus (kleine Änderung) / aus (ab 0,3 m Änderung)


class Zone:
    def __init__(s, f):
        s.zonen = np.array(f["zonen"], float)
        s.x0, s.y0, s.H, s.O = f["x0"], f["y0"], f["H"], f["O"]
        s.F = B.Flaeche(f["T"], f["sw"])
        S = s.F.T[~s.F.sw][:, :, [0, 2]]
        s.poly = shapely.union_all(shapely.polygons(np.stack([S[:, :, 0] + B.OX, B.OZ - S[:, :, 1]], -1)), grid_size=.001).buffer(.004).buffer(-.004)
        s.poly = s.poly.intersection(shapely.union_all([shapely.Point(z[0], z[1]).buffer(z[2] + 9) for z in s.zonen]))
        s.innen = s.poly.buffer(-.004)
        s.rand = s.poly.boundary
        for g in (s.poly, s.innen, s.rand):
            shapely.prepare(g)
        s.huelle = shapely.union_all([shapely.Point(z[0], z[1]).buffer(z[2] + 11) for z in s.zonen])
        shapely.prepare(s.huelle)
        Z = s.H - s.O
        s.Z = np.where(np.isfinite(Z), Z, 0.)
        s.g = np.isfinite(Z)
        # Randpunkte alle 0,5 m mit ihrer Änderung
        r = [shapely.get_coordinates(shapely.line_interpolate_point(l, np.arange(0, l.length, .5))) for l in shapely.get_parts(shapely.multilinestrings([q for q in shapely.get_parts(s.rand)]) if s.rand.geom_type != "LineString" else s.rand)]
        s.rp = np.concatenate(r)
        s.rd = s.strasse(s.rp)
        k = np.isfinite(s.rd)
        s.rp, s.rd = s.rp[k], s.rd[k]
        s.baum = cKDTree(s.rp)

    def strasse(s, p):
        """Änderung auf der Fahrbahn (p auf oder dicht an ihr)"""
        d = np.min([np.hypot(p[:, 0] - z[0], p[:, 1] - z[1]) - z[2] for z in s.zonen], axis=0)
        i, j, e4 = bilinear(p, s.x0, s.y0)
        i, j = np.clip(i, 0, s.H.shape[0] - 2), np.clip(j, 0, s.H.shape[1] - 2)
        dz, h, ge, lo, hi = np.zeros(len(p)), np.zeros(len(p)), np.zeros(len(p)), np.full(len(p), np.inf), np.full(len(p), -np.inf)
        for di, dj, w in e4:
            g = s.g[i + di, j + dj]
            dz += np.where(g, w * s.Z[i + di, j + dj], 0)
            h += np.where(g, w * np.nan_to_num(s.H[i + di, j + dj]), 0)
            ge += np.where(g, w, 0)
            o = s.O[i + di, j + dj]
            lo, hi = np.fmin(lo, o), np.fmax(hi, o)
        dz = np.where(ge > 1e-6, dz / np.maximum(ge, 1e-6), 0.)
        w = glatt((-d - 2) / 8) * (ge > .999) * glatt((.45 - (hi - lo)) / .15)
        k = (w > 0) & (d < 0)
        if k.any():
            alt = s.F.hoehe(B.ac(p[k]), weit=.006)
            u = np.isfinite(alt)
            n = np.flatnonzero(k)[u]
            dz[n] += (h[n] - alt[u] - dz[n]) * w[n]
        return np.where(d < 0, dz, 0.)

    def __call__(s, p):
        aus = np.zeros(len(p))
        n = np.flatnonzero(shapely.contains_xy(s.huelle, *p.T))
        if not len(n):
            return aus
        q = p[n]
        pt = shapely.points(q)
        d = shapely.distance(s.poly, pt)
        r = np.zeros(len(n))
        k = d <= .003
        if k.any():
            m = q[k].copy()
            a = ~shapely.contains_xy(s.innen, *m.T)
            if a.any():
                m[a] = shapely.get_coordinates(shapely.get_point(shapely.shortest_line(pt[k][a], s.innen), 1))
            r[k] = s.strasse(m)
        k = (d > .003) & (d < WEIT1)
        if k.any():
            m, dk = q[k], d[k]
            e = s.strasse(shapely.get_coordinates(shapely.get_point(shapely.shortest_line(pt[k], s.innen), 1)))
            dd, j = s.baum.query(m, k=min(60, len(s.rp)), distance_upper_bound=WEIT1 + 1)
            gi = np.isfinite(dd)
            w = np.where(gi, 1 / (np.where(gi, dd, 1) ** 2 + .02) ** 2, 0)
            v = (w * s.rd[np.where(gi, j, 0)]).sum(1) / np.maximum(w.sum(1), 1e-12)
            t = glatt(dk / 1.)                              # am Rand genau die Höhe des nächsten Randpunkts, weiter weg gemittelt
            v = e * (1 - t) + v * t
            wt = WEIT + (WEIT1 - WEIT) * glatt(np.abs(v) / .3)
            r[k] = v * (1 - glatt((dk - VOLL) / (wt - VOLL)))
        aus[n] = r
        return aus


class Boden:
    def __init__(s, datei):
        s.zonen = [Zone(f) for f in pickle.load(open(datei, "rb"))]
        s.kreise = np.concatenate([z.zonen for z in s.zonen])

    def nah(s, p, zu=11.):
        """liegt ein Punkt (n, 2) E/N in einer Zone samt Umfeld?"""
        r = np.zeros(len(p), bool)
        for e, n, w in s.kreise:
            r |= (p[:, 0] - e) ** 2 + (p[:, 1] - n) ** 2 < (w + zu) ** 2
        return r

    def __call__(s, p):
        p = np.asarray(p, float)
        aus = np.zeros(len(p))
        for z in s.zonen:                                   # die Zonengruppen überdecken sich nicht
            aus += z(p)
        return aus
