"""Durchgangsstraßen im Campus behalten ihr altes Längsprofil.

    python campus_glatt.py spuren NETZ.aip            -> campus/spuren.wkb (Verkehrsspuren im Gebiet, AC x, z)
    python campus_glatt.py heben BAU_ROH BAU          BAU/mit und BAU/w_mit aus BAU_ROH mit angeglichenen Höhen

Der Probebau "mit" richtet die alten Straßen an den Knoten der neuen Einmündungen aus. Dadurch lagen sie bis 25 cm neben der alten Höhe und hatten
Buckel an den Einmündungsflächen. Hier bekommt jeder Eckpunkt auf einer alten Straße mit Verkehr wieder die alte Höhe; Gelände, Einmündungen
und Mauern daneben gehen mit und laufen auf AUSLAUF m auf den Probebau aus. Nur Höhen und Normalen ändern sich, keine Dreiecke.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy import sparse
from scipy.optimize import lsq_linear
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

import campus_ki as K
import kn5_read
from campus_netz import BLOECKE, BOX, ORDNER

NAH = 4.                                                                             # Fahrbahn bis hier neben einer Spur gehört zur Straße
AUSLAUF = 12.
RAND = 3.
MUND, RASTER = 16., .4
HALTEN, STEIGUNG, FEIN = .3, 1., .04                                                         # Feinschliff: Gewicht der alten Eckhöhe und der Steigung
FEST = ("walls", "roof", "shops", "far", "water", "canopy", "1WALL_canopy", "rail")   # Häuser und Ferngelände bleiben


def spuren(netz):
    x0, z1, x1, z0 = BOX[0] - 476000 - 60, 5469000 - BOX[1] + 60, BOX[2] - 476000 + 60, 5469000 - BOX[3] - 60
    l = []
    for r in K.lesen(netz)[2].values():
        p = r[:, [0, 2]].astype(float)
        i = np.flatnonzero((p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > z0) & (p[:, 1] < z1))
        l += [shapely.LineString(p[j]) for j in np.split(i, np.flatnonzero(np.diff(i) > 1) + 1) if len(j) > 1]
    (ORDNER / "spuren.wkb").write_bytes(shapely.to_wkb(shapely.MultiLineString(l)))
    print(len(l), "Spuren", round(sum(q.length for q in l)), "m")


def boden(dateien, strasse):
    """strasse: True nur Fahrbahn, False Fahrbahn und Gelände, None nur Gelände"""
    t = []
    for d in dateien:
        _, M, B, _ = kn5_read.read(d)
        t += [m["v"][m["i"]][:, :, :3].astype(float) for m in B if len(m["i"]) and (
            m["name"].startswith("1ROAD") and M[m["mat"]]["name"] == "road" if strasse else m["name"].startswith(("1GRASS", "1DIRT") if strasse is None else ("1ROAD", "1GRASS", "1DIRT")))]
    return np.concatenate(t)


def hoechste(f, xz, um, fenster=1.5):
    """oberste Fläche nahe der Höhe um, sonst nan"""
    r = np.full(len(xz), np.nan)
    pi, h = f.treffer(xz)
    k = abs(h - um[pi]) < fenster
    np.fmax.at(r, pi[k], h[k])
    return r


class Hub:
    """Höhenänderung an AC-Punkten (x, z)"""
    def __init__(self, bau):
        sp = shapely.from_wkb((ORDNER / "spuren.wkb").read_bytes())
        d = [f"block_{e}_{n}.kn5" for e, n in BLOECKE]
        a = boden([bau / "ohne" / x for x in d], True)
        zone = sp.buffer(NAH)
        shapely.prepare(zone)
        a = a[shapely.intersects(zone, shapely.polygons(a[:, :, [0, 2]]))]
        self.alt = K.Flaeche(a)
        self.neu, self.grund = (K.Flaeche(boden([bau / "mit" / x for x in d], s)) for s in (True, False))
        g = shapely.polygons(a[:, :, [0, 2]])
        self.flaeche = shapely.union_all(shapely.buffer(g[shapely.area(g) > 1e-6], .002, join_style="mitre"), grid_size=.0005).intersection(zone)
        shapely.prepare(self.flaeche)
        g = self.neu.t
        g = shapely.polygons(g[shapely.distance(self.flaeche, shapely.points(g[:, :, [0, 2]].mean(1))) < MUND + 15][:, :, [0, 2]])
        n = shapely.union_all(shapely.buffer(g[shapely.area(g) > 1e-6], .002, join_style="mitre"), grid_size=.0005).difference(self.flaeche)
        n = [q for q in shapely.get_parts(n.intersection(self.flaeche.buffer(MUND)).buffer(-.05).buffer(.05)) if q.area > 1 and q.distance(self.flaeche) < .3]
        self.mund = shapely.union_all(n).buffer(.02).difference(self.flaeche)
        shapely.prepare(self.mund)
        self._muendungen()
        alles = shapely.union(self.flaeche, self.mund.buffer(.01)).buffer(.02).buffer(-.1)
        rand = np.concatenate([shapely.get_coordinates(shapely.segmentize(r, .25)) for p in shapely.get_parts(alles) for r in (p.exterior, *p.interiors)])
        h = self._kern(rand)
        k = np.isfinite(h)
        self.baum, self.wert = cKDTree(rand[k]), h[k]
        self.wiese = [K.Flaeche(boden([bau / w / x for x in d], None)) for w in ("ohne", "mit")]
        self.einmuendung = shapely.union_all(n).difference(self.flaeche.buffer(.3))
        shapely.prepare(self.einmuendung)
        self.fein = None
        self._feinschliff(sp, bau, d)

    def _feinschliff(self, sp, bau, d):
        """Die neuen Dreiecke liegen anders als die alten, einzelne Ecken an Einmündungen liegen neben der alten Fahrbahn. Ihre Höhen so
        nachstellen, dass die Fläche unter den Spuren der alten möglichst genau folgt (kleinste Quadrate)."""
        t = boden([bau / "mit" / x for x in d], True)
        x = []
        for l in shapely.get_parts(sp):
            q = shapely.get_coordinates(shapely.segmentize(l, .25))
            g = np.gradient(q, axis=0)
            g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
            x += [q + np.c_[-g[:, 1], g[:, 0]] * o for o in np.arange(-1.2, 1.21, .3)]
        x = np.concatenate(x)
        ziel = np.full(len(x), np.nan)
        pi, h = self.alt.treffer(x)
        np.fmax.at(ziel, pi, h)
        k = np.isfinite(ziel)
        nummer = np.flatnonzero(k)                                                   # Nachbarn auf derselben Linie haben Nachbarnummern
        x, ziel = x[k], ziel[k]
        f = self.neu
        pi, ti = f.baum.query(shapely.points(x + K.VERSATZ), predicate="intersects")
        k = np.unique(pi, return_index=True)[1]
        pi, ti = pi[k], ti[k]
        t = f.t[ti]
        ok = abs(t[:, :, 1].mean(1) - ziel[pi]) < 1.5
        pi, ti, t = pi[ok], ti[ok], t[ok]
        a, b, c = t[:, 0][:, [0, 2]], t[:, 1][:, [0, 2]], t[:, 2][:, [0, 2]]
        q, b, c = x[pi] + K.VERSATZ - a, b - a, c - a
        n = b[:, 0] * c[:, 1] - c[:, 0] * b[:, 1]
        u, v = (q[:, 0] * c[:, 1] - c[:, 0] * q[:, 1]) / n, (b[:, 0] * q[:, 1] - q[:, 0] * b[:, 1]) / n
        ecke, nr = np.unique(t[:, :, [0, 2]].reshape(-1, 2).round(3), axis=0, return_inverse=True)
        nr = nr.reshape(-1, 3)
        y = np.zeros(len(ecke))
        y[nr.ravel()] = t[:, :, 1].ravel()
        y += self(ecke)
        m = sparse.csr_matrix((np.c_[1 - u - v, u, v].ravel(), (np.repeat(np.arange(len(t)), 3), nr.ravel())), (len(t), len(ecke)))
        e = ziel[pi] - m @ y
        g = [m, HALTEN * sparse.identity(len(ecke))]
        w = [e, np.zeros(len(ecke))]
        for k in (1, 2):                                                             # auch die Steigung: Proben 0,25 und 0,5 m hintereinander
            i = np.flatnonzero((np.diff(nummer[pi], n=1)[:len(pi) - k] == 1) & (nummer[pi][k:] - nummer[pi][:-k] == k))
            g.append(STEIGUNG * (m[i + k] - m[i]))
            w.append(STEIGUNG * (e[i + k] - e[i]))
        z = lsq_linear(sparse.vstack(g).tocsr(), np.concatenate(w), (-FEIN, FEIN), lsmr_maxiter=2000, max_iter=60).x
        z[abs(z) < 1e-3] = 0.
        print("Feinschliff", len(ecke), "Ecken, über 1 cm", int((abs(z) > .01).sum()), "größte", round(100 * abs(z).max(), 1), "cm; Fläche gegen alt vorher", round(100 * abs(e).max(), 1), "nachher", round(100 * abs(e - m @ z).max(), 1), "cm")
        self.fein, self.dazu = cKDTree(ecke), z

    def _fein(self, xz):
        """Zusatz an den Ecken selbst genau, daneben auf 3 m auslaufend"""
        e, q = self.fein.query(xz, k=12)
        w = 1 / np.maximum(e, 1e-3) ** 4
        t = np.clip(e[:, 0] / 3., 0, 1)
        return np.where(e[:, 0] < .003, self.dazu[q[:, 0]], (w * self.dazu[q]).sum(1) / w.sum(1) * (1 - t * t * (3 - 2 * t)))

    def _muendungen(self):
        """Einmündende Wege: Die ersten MUND m so biegen, dass sie ohne Knick aus der Querneigung der alten Straße in ihr eigenes Profil laufen
        (kleinste Krümmung auf einem Raster; Rand: alte Straße innen, Probebau außen)"""
        z = self.mund.buffer(.75)
        x0, y0, x1, y1 = z.bounds
        self.ecke0, self.breite = np.array([x0, y0]) - 1, int((y1 - y0) / RASTER) + 6
        a, b = np.meshgrid(np.arange(int((x1 - x0) / RASTER) + 6), np.arange(self.breite), indexing="ij")
        q = np.c_[a.ravel(), b.ravel()] * RASTER + self.ecke0
        shapely.prepare(z)
        d = np.flatnonzero(shapely.contains_xy(z, *q.T))
        nahe = shapely.intersection(self.flaeche, self.mund.buffer(2.))
        shapely.prepare(nahe)
        d = np.union1d(d, np.flatnonzero(shapely.contains_xy(nahe, *q.T)))
        q = q[d]
        alt = np.full(len(q), np.nan)
        i, h = self.alt.treffer(q)
        np.fmax.at(alt, i, h)
        alt[~shapely.contains_xy(self.flaeche, *q.T)] = np.nan
        ab = shapely.distance(self.flaeche, shapely.points(q))
        um = self.alt.t[cKDTree(self.alt.t[:, :, [0, 2]].mean(1)).query(q)[1]][:, :, 1].mean(1)
        roh = hoechste(self.neu, q, um, 4.)
        nr = np.full(a.size, -1)
        nr[d] = np.arange(len(d))
        zeilen, werte = [], []
        B = self.breite
        for v, w in (((-B, 0, B), (1, -2, 1)), ((-1, 0, 1), (1, -2, 1)), ((0, 1, B, B + 1), (1, -1, -1, 1))):      # zweite Ableitungen
            k = np.stack([nr[np.clip(d + o, 0, a.size - 1)] for o in v], 1)
            k = k[(k >= 0).all(1)]
            zeilen.append(sparse.csr_matrix((np.tile(np.array(w, float) * (1.4 if len(w) == 4 else 1), len(k)), (np.repeat(np.arange(len(k)), len(v)), k.ravel())), (len(k), len(d))))
            werte.append(np.zeros(len(k)))
        fest = np.isfinite(alt)
        ziel = np.where(fest, alt, roh)
        t = np.clip(ab / MUND, 0, 1)
        gew = np.where(fest, 30., np.where(t > .9, 3., .02 * t ** 2))
        k = np.flatnonzero(np.isfinite(ziel) & (gew > 0))
        zeilen.append(sparse.csr_matrix((gew[k], (np.arange(len(k)), k)), (len(k), len(d))))
        werte.append(gew[k] * ziel[k])
        m = sparse.vstack(zeilen).tocsc()
        self.gitter = np.full(a.size, np.nan)
        self.gitter[d] = spsolve((m.T @ m + 1e-9 * sparse.identity(len(d))).tocsc(), m.T @ np.concatenate(werte))
        o = np.isfinite(roh) & ~fest & (ab > 0)
        print("Einmündungen", len(shapely.get_parts(self.mund)), "mit", round(self.mund.area), "m², Änderung dort bis", round(100 * np.nanmax(abs(self.gitter[d][o] - roh[o]))), "cm")

    def _kern(self, xz):
        """Hub auf der alten Straße und in den Einmündungen, sonst nan"""
        r = np.full(len(xz), np.nan)
        i = np.flatnonzero(shapely.contains_xy(self.flaeche, *xz.T))
        r[i] = self._innen(xz[i])
        i = np.flatnonzero(np.isnan(r) & shapely.contains_xy(self.mund, *xz.T))
        if len(i):
            u = (xz[i] - self.ecke0) / RASTER
            c = u.astype(int)
            f = u - c
            n = c[:, 0] * self.breite + c[:, 1]
            g = self.gitter
            h = (1 - f[:, 0]) * ((1 - f[:, 1]) * g[n] + f[:, 1] * g[n + 1]) + f[:, 0] * ((1 - f[:, 1]) * g[n + self.breite] + f[:, 1] * g[n + self.breite + 1])
            a = hoechste(self.neu, xz[i], np.nan_to_num(h, nan=-1e9))
            r[i] = h - a
        return r

    def _innen(self, xz):
        r = np.full(len(xz), np.nan)
        pi, h = self.alt.treffer(xz)
        np.fmax.at(r, pi, h)
        k = np.flatnonzero(np.isfinite(r))
        n = hoechste(self.neu, xz[k], r[k])
        o = np.isnan(n)
        n[o] = hoechste(self.grund, xz[k][o], r[k][o])
        r[k] -= n
        return r

    def gelaende(self, xz):
        """Für Geländenetze: direkt am alten Fahrbahnrand gilt wieder die alte Geländehöhe, sonst bleiben neue Kanten am Rand stehen.
        Läuft auf RAND m und zu den neuen Einmündungen hin auf den Hub der Straße aus."""
        xz = np.asarray(xz, float)
        r = self(xz)
        k = np.flatnonzero(self.baum.query(xz, distance_upper_bound=RAND)[0] < RAND)
        if not len(k):
            return r
        s = []
        for v in ((0, 0), (.01, .01), (-.01, .01), (.01, -.01), (-.01, -.01), (.03, 0), (-.03, 0), (0, .03), (0, -.03)):      # Ecken genau auf dem Rand
            h = []
            for f in self.wiese:
                a = np.full(len(k), np.nan)
                pi, y = f.treffer(xz[k] + v)
                np.fmax.at(a, pi, y)
                h.append(a)
            s.append(h[0] - h[1])
        d = np.full(len(k), np.nan)
        for q in s:
            d = np.where(np.isnan(d), q, d)
        e = np.where(np.isfinite(d), np.clip(d - r[k], -.12, .12), 0.)
        t = np.clip(shapely.distance(self.flaeche, shapely.points(xz[k])) / RAND, 0, 1)
        n = np.clip(shapely.distance(self.einmuendung, shapely.points(xz[k])) / 1., 0, 1)
        r[k] += e * (1 - t * t * (3 - 2 * t)) * n * n * (3 - 2 * n)
        return r

    def __call__(self, xz):
        xz = np.asarray(xz, float)
        r = np.zeros(len(xz))
        d = self.baum.query(xz, distance_upper_bound=AUSLAUF)[0]
        i = np.flatnonzero(d < AUSLAUF)
        i = np.union1d(i, np.flatnonzero(shapely.contains_xy(self.flaeche, *xz.T)))
        r[i] = self._kern(xz[i])
        j = np.flatnonzero(np.isnan(r))
        e, q = self.baum.query(xz[j], k=64)
        w = 1 / np.maximum(e, 1e-3) ** 4
        t = np.clip(e[:, 0] / AUSLAUF, 0, 1)
        r[j] = (w * self.wert[q]).sum(1) / w.sum(1) * (1 - t * t * (3 - 2 * t))
        if self.fein is not None:
            r += self._fein(xz)
        r[abs(r) < 1e-3] = 0.
        return r


def setzen(quelle, ziel, hub, starr=None, nur=""):
    """Datei mit geänderten Höhen und Normalen schreiben. starr: Höhe je Gegenstand statt je Eckpunkt"""
    roh = bytearray(quelle.read_bytes())
    n, g = 0, 0.
    for m in kn5_read.read(quelle)[2]:
        if not len(m["i"]) or m["name"].startswith(FEST) or not m["name"].startswith(nur):
            continue
        v = m["v"].copy()
        h = starr(m, hub) if starr else (hub.gelaende if m["name"].startswith(("1GRASS", "1DIRT")) else hub)(v[:, [0, 2]])
        i = np.flatnonzero(h)
        if not len(i):
            continue
        v[i, 1] += h[i].astype(v.dtype)
        if not starr:
            p = v[i][:, [0, 2]].astype(float)
            s = [(hub(p + a) - hub(p - a)) / .5 for a in ((.25, 0), (0, .25))]
            q = v[i, 3:6].astype(float)
            auf = q[:, 1] > .5                                                        # Mauern behalten ihre Normalen
            q[auf, 0] -= np.clip(s[0][auf], -.1, .1) * q[auf, 1]
            q[auf, 2] -= np.clip(s[1][auf], -.1, .1) * q[auf, 1]
            v[i, 3:6] = q / np.linalg.norm(q, axis=1, keepdims=True)
        o = m["vertex_offset"]
        roh[o:o + len(v) * 44] = v.astype("<f4").tobytes()
        n += len(i)
        g = max(g, abs(h).max())
    ziel.parent.mkdir(parents=True, exist_ok=True)
    ziel.write_bytes(roh)
    print(quelle.name, "Eckpunkte gehoben", n, "bis", round(g * 100, 1), "cm", flush=True)


def heben(roh, bau):
    from campus_weg import OX, OZ, gruppen, stamm
    hub = Hub(roh)
    print("alte Fahrbahn", round(hub.flaeche.area), "m², Hub", (100 * np.percentile(hub.wert, [0, 1, 50, 99, 100])).round(1), "cm")
    d = [f"block_{e}_{n}.kn5" for e, n in BLOECKE]
    for x in d:
        setzen(roh / "mit" / x, bau / "mit" / x, hub, nur="1")
    neu = K.Flaeche(boden([bau / "mit" / x for x in d], False))

    def liegt(xz):                                                                   # was auf dem Boden liegt, folgt genau dem gebauten Netz
        xz = np.asarray(xz, float)
        r = hub(xz)
        nah = np.flatnonzero(hub.baum.query(xz, distance_upper_bound=AUSLAUF)[0] < AUSLAUF)
        nah = np.union1d(nah, np.flatnonzero(r))
        pi, h = hub.grund.treffer(xz[nah])
        a = np.full(len(nah), np.nan)
        np.fmax.at(a, pi, h)
        q = hoechste(neu, xz[nah], a + r[nah], .5) - a
        r[nah] = np.where(np.isfinite(q) & (abs(q) < .6), q, r[nah])
        return r

    for x in d:                                                                      # Markierungen liegen auf der Fahrbahn
        (bau / "mit" / x).replace(bau / "mit" / (x + ".tmp"))
        setzen(bau / "mit" / (x + ".tmp"), bau / "mit" / x, liegt, nur="markings")
        (bau / "mit" / (x + ".tmp")).unlink()

    def gegenstand(m, f):
        t = m["v"][m["i"]]
        l = gruppen(t, .1)
        z = m["v"][:, 1].astype(float)
        r = np.zeros(len(z))
        xz = m["v"][:, [0, 2]].astype(float)
        for g in np.unique(l):
            e = np.unique(m["i"][l == g])
            u = e[z[e] < z[e].min() + .15]
            r[e] = f(xz[u].mean(0)[None])[0]
        return r

    def baum(m, f):
        s = stamm(m["v"][m["i"]])
        r = np.zeros(len(m["v"]))
        r[m["i"]] = f(np.c_[s[:, 0] - OX, OZ - s[:, 1]])[:, None]
        return r
    for q in sorted((roh / "w_mit").rglob("*.kn5")):
        z = bau / "w_mit" / q.relative_to(roh / "w_mit")
        if q.parent.name == "kn5":
            continue
        setzen(q, z, liegt, baum if q.name == "trees.kn5" else gegenstand if q.name.startswith(("lamps", "parkautos")) else None)


if __name__ == "__main__":
    if sys.argv[1] == "spuren":
        spuren(sys.argv[2])
    else:
        heben(*map(Path, sys.argv[2:4]))
