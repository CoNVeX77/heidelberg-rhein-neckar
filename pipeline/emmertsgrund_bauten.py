"""Hochhäuser, Terrassenhäuser und Wohnblöcke in Emmertsgrund und Boxberg als Detailmodell.

Umriss, Stufen und Höhen kommen aus den LoD2-Körpern. Darauf setzt das Modell Geschosse: eingelassene Fenster, Balkone mit
farbiger Brüstung auf der Sonnenseite, Treppenhäuser mit Glasband, Eingang und Vordach, Sockel, Attika, Dachgeräte. Zwei
Straßen führen unter Hochhäusern hindurch (Jellinekstraße, Otto-Hahn-Straße), dort bleibt der Weg offen. Farben und
Balkonbänder folgen den Straßenbildern, soweit das Haus darauf zu sehen ist, sonst sind sie aus der Nachbarschaft
angenommen. Keine Schrift, keine Hausnummern, keine Logos.

    python emmertsgrund_bauten.py ids  ZIEL.json                  ersetzte LoD2-Körper [[ke, kn, Nummer], ...]
    python emmertsgrund_bauten.py bau  BLOCKORDNER ZIEL.kn5       Modell auf dem Gelände der Blöcke im Ordner

Daten: LoD2 (c) LGL BW, dl-de/by-2-0
"""
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import shapely

import lod2
from kn5 import KN5, _s

KACHELN = [(478, 5467), (478, 5468), (478, 5469)]
BOX = (478150.0, 5467230.0, 479000.0, 5469900.0)
E0, N0, H0 = 476000.0, 5469000.0, 100.0
ZELLE, NAH, FERN = 200.0, 420.0, 2600.0
GRENZE_N = 5468650.0                                    # südlich Emmertsgrund, nördlich Boxberg
DURCHFAHRT = {(478, 5467, 30): 347963546, (478, 5468, 36): 347963548}
LICHTE = 4.3                                            # m über der Fahrbahn

# Wand, Brüstung, Balkonart (band = durchlaufend, paar = zwei Achsen, keine), Fensterrahmen
STIL = {
    "hell_blau": ("weiss", "tuerkis", "band"), "hell": ("weiss", "weiss", "band"), "beton": ("beton", "beton", "band"),
    "beige": ("beige", "beton", "paar"), "ocker": ("ocker", "weiss", "keine"), "schiefer": ("schiefer", "weiss", "paar"),
    "orange": ("weiss", "orange", "paar"), "creme": ("creme", "weiss", "paar"), "gruen": ("gruen", "weiss", "paar"),
    "grau": ("grau", "beton", "paar"), "klinker": ("klinker", "beton", "keine"), "glas": ("blaugrau", "blaugrau", "keine"),
    "schule": ("beton", "beton", "fensterband")}
# auf den Straßenbildern erkennbare Häuser
FEST = {(478, 5467, 30): "hell_blau", (478, 5467, 27): "ocker", (478, 5467, 29): "ocker", (478, 5467, 36): "ocker", (478, 5467, 32): "ocker",
        (478, 5467, 24): "ocker", (478, 5467, 43): "hell", (478, 5467, 38): "hell_blau", (478, 5468, 68): "glas", (478, 5468, 173): "glas",
        (478, 5468, 109): "hell", (478, 5468, 36): "hell", (478, 5468, 489): "hell", (478, 5469, 200): "klinker", (478, 5469, 331): "klinker",
        (478, 5469, 182): "klinker", (478, 5469, 99): "klinker", (478, 5467, 280): "schule", (478, 5469, 224): "schule", (478, 5468, 263): "schule",
        (478, 5467, 353): "beton", (478, 5467, 349): "schule"}
PUTZ = {"weiss": (208, 206, 200), "beton": (164, 160, 151), "beige": (196, 186, 166), "creme": (206, 190, 150), "gruen": (172, 188, 168),
        "grau": (146, 147, 146), "tuerkis": (112, 160, 168), "orange": (188, 98, 48), "blaugrau": (120, 136, 150)}


# ---------------------------------------------------------------- Auswahl
def _neigung(r):
    n = np.cross(r[:, 1] - r[:, 0], r[:, 2] - r[:, 0])
    a = np.linalg.norm(n, axis=1)
    return float(np.degrees(np.arccos(np.clip((np.abs(n[:, 2]) / np.maximum(a, 1e-9) * a).sum() / max(a.sum(), 1e-9), 0, 1)))), float(np.abs(n[:, 2]).sum() / 2)


def auswahl():
    """Mehrgeschossige Häuser mit flachem Dach, dazu Hochhäuser und große Wohnblöcke mit Pult- und Staffeldach -> [(ke, kn, Nummer)]"""
    aus = []
    for ke, kn in KACHELN:
        b = lod2.parse(ke, kn)
        for i, (e, n) in enumerate(b["centers"]):
            if not (BOX[0] < e < BOX[2] and BOX[1] < n < BOX[3]):
                continue
            r, w = b["roofs"][b["roof_bid"] == i], b["walls"][b["wall_bid"] == i]
            if not len(r) or not len(w) or str(b["func"][i]).startswith("53001"):
                continue
            g, a = _neigung(r)
            h = r[:, :, 2].max() - w[:, :, 2].min()
            gross = h >= 17.5 or h >= 11 and a >= 390 or n < GRENZE_N and h >= 13 and a >= 180
            if g < 13 and h >= 8.5 and a >= 110 or gross and a >= 150 and g < 36 and str(b["func"][i])[6:8] != "32" or (ke, kn, i) in FEST:
                aus.append((ke, kn, i))
    return aus


def stil(k, e, n, h, func):
    if k in FEST:
        return FEST[k]
    if func[:5] in ("31001",) and func[6:10] in ("3021", "3041", "3044", "3065", "1123", "2020", "1610", "2112", "1020"):
        return "beton"
    if func[:5] == "51009":
        return "beton"
    z = zlib.crc32(b"%d %d" % (int(e // 75), int(n // 75)))         # Nachbarn sehen gleich aus
    if n < GRENZE_N:
        w = ("hell", "beige", "hell_blau", "beton") if h > 24 else ("beige", "schiefer", "hell", "beige", "grau", "schiefer", "creme")
    else:
        w = ("orange", "orange", "hell") if h > 19 else ("orange", "creme", "hell", "gruen", "grau", "orange")
    return w[z % len(w)]


# ---------------------------------------------------------------- Höhen
class Gelaende:
    """Höhe (NHN) der gebauten Oberfläche aus den Blockdateien"""

    def __init__(self, dateien, box=BOX):
        import kn5_read
        t = []
        for p in dateien:
            for m in kn5_read.read(p)[2]:
                if m["name"].startswith(("1GRASS", "1ROAD", "1DIRT")) and len(m["i"]):
                    q = m["v"][m["i"]][:, :, :3].astype(float)
                    c = q.mean(1)
                    k = (c[:, 0] > box[0] - E0 - 60) & (c[:, 0] < box[2] - E0 + 60) & (-c[:, 2] > box[1] - N0 - 60) & (-c[:, 2] < box[3] - N0 + 60)
                    t.append(q[k])
        q = np.concatenate(t)
        self.T = np.stack([q[:, :, 0] + E0, N0 - q[:, :, 2], q[:, :, 1] + H0], -1)
        self.baum = shapely.STRtree(shapely.polygons(self.T[:, :, :2]))

    def __call__(self, p):
        p = np.asarray(p, float).reshape(-1, 2)
        z = np.full(len(p), np.nan)
        i, j = self.baum.query(shapely.points(p), predicate="intersects")
        a, b, c = self.T[j, 0], self.T[j, 1], self.T[j, 2]
        x, y = p[i, 0], p[i, 1]
        d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        g = np.abs(d) > 1e-9
        d = np.where(g, d, 1)
        u = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / d
        v = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / d
        h = u * a[:, 2] + v * b[:, 2] + (1 - u - v) * c[:, 2]
        np.fmax.at(z, i[g], h[g])
        return z


class Koerper:
    """Dachhöhe über einem Punkt, zum Erkennen verdeckter Wandteile"""

    def __init__(self):
        R = np.concatenate([lod2.parse(*k)["roofs"] for k in KACHELN])
        c = R.mean(1)
        R = R[(c[:, 0] > BOX[0] - 80) & (c[:, 0] < BOX[2] + 80) & (c[:, 1] > BOX[1] - 80) & (c[:, 1] < BOX[3] + 80)]
        self.z = R[:, :, 2].mean(1)
        self.baum = shapely.STRtree(shapely.polygons(R[:, :, :2]))

    def __call__(self, p):
        z = np.full(len(p), -1e9)
        i, j = self.baum.query(shapely.points(np.asarray(p, float).reshape(-1, 2)), predicate="intersects")
        np.maximum.at(z, i, self.z[j])
        return z


# ---------------------------------------------------------------- Netz
class Netz:
    def __init__(self):
        self.t = {}

    def _an(self, ebene, mat, e, n):
        k = ebene, mat, int((e - E0) // ZELLE), int((n - N0) // ZELLE)
        return self.t.setdefault(k, ([], []))

    def viereck(self, ebene, mat, p, uv, nrm, ort):
        """p: vier Ecken (E, N, Höhe) gegen den Uhrzeigersinn von außen, nrm: Normale (E, N, oben), ort: Zelle"""
        v, t = self._an(ebene, mat, *ort)
        i = len(v)
        nx, ny, nz = nrm[0], nrm[2], -nrm[1]
        for (x, y, z), (a, b) in zip(p, uv):
            v.append((x - E0, z - H0, N0 - y, nx, ny, nz, a, b))
        t += ((i, i + 1, i + 2), (i, i + 2, i + 3)) if len(p) == 4 else ((i, i + 1, i + 2),)


class Wand:
    """Senkrechte Fläche mit örtlicher Achse u (von außen gesehen nach rechts), Höhe z und Abstand t nach außen"""

    def __init__(self, netz, p0, d, ort, ebene="nah"):
        self.m, self.p, self.d, self.n, self.ort, self.ebene = netz, p0, d, (d[1], -d[0]), ort, ebene

    def P(self, u, z, t=0.0):
        return self.p[0] + self.d[0] * u + self.n[0] * t, self.p[1] + self.d[1] * u + self.n[1] * t, z

    def tafel(self, mat, u0, u1, z0, z1, t=0.0, uv=None, k=4.0, z0b=None, z1b=None, ebene=None):
        """z0b/z1b: Höhen am Ende u1, wenn die Kante schräg läuft"""
        b0, b1 = z0 if z0b is None else z0b, z1 if z1b is None else z1b
        if u1 - u0 < 1e-3 or max(z1 - z0, b1 - b0) < 1e-3:
            return
        if uv is None:
            s = np.floor(u0 / k)
            w = [(u0 / k - s, -(z0 - H0) / k), (u1 / k - s, -(b0 - H0) / k), (u1 / k - s, -(b1 - H0) / k), (u0 / k - s, -(z1 - H0) / k)]
        else:
            w = [(uv[0], uv[3]), (uv[1], uv[3]), (uv[1], uv[2]), (uv[0], uv[2])]
        self.m.viereck(ebene or self.ebene, mat, (self.P(u0, z0, t), self.P(u1, b0, t), self.P(u1, b1, t), self.P(u0, z1, t)), w, (self.n[0], self.n[1], 0.0), self.ort)

    def platte(self, mat, u0, u1, t0, t1, z, auf=1, k=4.0):
        p = [self.P(u0, z, t1), self.P(u1, z, t1), self.P(u1, z, t0), self.P(u0, z, t0)]
        w = [(u0 / k, -t1 / k), (u1 / k, -t1 / k), (u1 / k, -t0 / k), (u0 / k, -t0 / k)]
        if auf < 0:
            p, w = p[::-1], w[::-1]
        self.m.viereck(self.ebene, mat, p, w, (0.0, 0.0, float(auf)), self.ort)

    def seite(self, mat, u, t0, t1, z0, z1, richt, k=4.0):
        """Fläche quer zur Wand bei u, zeigt nach richt * u-Achse"""
        p = [self.P(u, z0, t1), self.P(u, z0, t0), self.P(u, z1, t0), self.P(u, z1, t1)]
        w = [(t1 / k, -(z0 - H0) / k), (t0 / k, -(z0 - H0) / k), (t0 / k, -(z1 - H0) / k), (t1 / k, -(z1 - H0) / k)]
        if richt < 0:
            p, w = [p[1], p[0], p[3], p[2]], [w[1], w[0], w[3], w[2]]
        self.m.viereck(self.ebene, mat, p, w, (self.d[0] * richt, self.d[1] * richt, 0.0), self.ort)

    def kasten(self, mat, u0, u1, t0, t1, z0, z1, k=4.0, unten=True, hinten=False):
        self.tafel(mat, u0, u1, z0, z1, t1, k=k)
        self.seite(mat, u0, t0, t1, z0, z1, -1, k)
        self.seite(mat, u1, t0, t1, z0, z1, 1, k)
        self.platte(mat, u0, u1, t0, t1, z1, 1, k)
        if unten:
            self.platte(mat, u0, u1, t0, t1, z0, -1, k)
        if hinten:
            q = [self.P(u1, z0, t0), self.P(u0, z0, t0), self.P(u0, z1, t0), self.P(u1, z1, t0)]
            self.m.viereck(self.ebene, mat, q, [(u1 / k, 0), (u0 / k, 0), (u0 / k, -(z1 - z0) / k), (u1 / k, -(z1 - z0) / k)], (-self.n[0], -self.n[1], 0.0), self.ort)


# Felder im Fensteratlas 4 x 4: (Spalte, Reihe)
FENSTER, TUERFENSTER = [(0, 0), (1, 0), (2, 0), (3, 0)], [(0, 1), (1, 1), (2, 1), (3, 1)]
TREPPE, EINGANG, LADEN, BAND, KELLER, KLEIN = (0, 2), (1, 2), (2, 2), (3, 2), (0, 3), (1, 3)


def _uv(f):
    e = 1.5 / 1024
    return f[0] / 4 + e, (f[0] + 1) / 4 - e, f[1] / 4 + e, (f[1] + 1) / 4 - e


def felder(W):
    """Wanddreiecke eines Körpers -> [(p0, d, L, [(u0, u1, unten0, unten1, oben0, oben1)])], u von außen gesehen nach rechts"""
    n = np.cross(W[:, 1] - W[:, 0], W[:, 2] - W[:, 0])
    l = np.linalg.norm(n[:, :2], axis=1)
    k = (l > 1e-3) & (np.abs(n[:, 2]) < .2 * np.maximum(l, 1e-9))
    W, n = W[k], n[k, :2] / l[k][:, None]
    aus, frei = [], np.ones(len(W), bool)
    ab = np.einsum("ij,ij->i", W[:, 0, :2], n)
    for i in range(len(W)):
        if not frei[i]:
            continue
        g = frei & (n @ n[i] > .9995) & (np.abs(np.einsum("ijk,k->ij", W[:, :, :2] - W[i, 0, :2], n[i])).max(1) < .06)
        frei &= ~g
        d = np.array([-n[i][1], n[i][0]])
        o = W[i, 0, :2]
        t = W[g]
        u = (t[:, :, :2] - o) @ d
        f = shapely.union_all(shapely.make_valid(shapely.polygons(np.round(np.stack([u, t[:, :, 2]], -1), 2))), grid_size=.01)
        for q in shapely.get_parts(f):
            if q.geom_type != "Polygon" or q.area < .4:
                continue
            q = q.simplify(.03)
            us = np.unique(np.round(shapely.get_coordinates(q)[:, 0], 2))
            st = []
            for a, b in zip(us[:-1], us[1:]):
                if b - a < .02:
                    continue
                e = min(.005, (b - a) / 4)
                s = [[(y.bounds[1], y.bounds[3]) for y in shapely.get_parts(q.intersection(shapely.LineString([(x, -99), (x, 9999)]))) if y.length > .01] for x in (a + e, b - e)]
                if len(s[0]) != len(s[1]) or not s[0]:
                    s = [[(y.bounds[1], y.bounds[3]) for y in shapely.get_parts(q.intersection(shapely.LineString([((a + b) / 2, -99), ((a + b) / 2, 9999)]))) if y.length > .01]] * 2
                for (l0, h0), (l1, h1) in zip(sorted(s[0]), sorted(s[1])):
                    if st and abs(st[-1][1] - a) < .011 and max(abs(st[-1][2] - l0), abs(st[-1][3] - l1), abs(st[-1][4] - h0), abs(st[-1][5] - h1)) < .06:
                        st[-1][1] = b
                    else:
                        st.append([a, b, l0, l1, h0, h1])
            if st:
                aus.append((o, d, st))
    return aus


def ebnen(W, R, grenze=4.0):
    """Fast flache Dächer (im LoD2 aus Laserpunkten leicht geneigt) waagerecht legen, Wandkronen gehen mit. Zusammenhängende
    Dachflächen mit höchstens `grenze` m Höhenunterschied bekommen ihre mittlere Höhe."""
    n = np.cross(R[:, 1] - R[:, 0], R[:, 2] - R[:, 0])
    a = np.linalg.norm(n, axis=1)
    schraeg = np.degrees(np.arccos(np.clip(np.abs(n[:, 2]) / np.maximum(a, 1e-9), 0, 1))) < 16
    ecke = {}
    g = list(range(len(R)))

    def wurzel(i):
        while g[i] != i:
            i = g[i]
        return i
    for i in np.flatnonzero(schraeg):
        for q in R[i]:
            j = ecke.setdefault(tuple(np.round(q, 2)), i)
            g[wurzel(i)] = wurzel(j)
    neu = {}
    for w in {wurzel(i) for i in np.flatnonzero(schraeg)}:
        t = np.array([i for i in np.flatnonzero(schraeg) if wurzel(i) == w])
        z = R[t][:, :, 2]
        if np.ptp(z) > grenze or np.ptp(z) < .02:
            continue
        h = float(np.average(z.mean(1), weights=a[t] + 1e-9))
        neu.update({tuple(np.round(q, 2)): h for q in R[t].reshape(-1, 3)})
    W, R = W.copy(), R.copy()
    for X in (W, R):
        for t in X:
            for q in t:
                q[2] = neu.get(tuple(np.round(q, 2)), q[2])
    return W, R


def haus(m, k, W, R, art, boden, koerper, gang=None):
    ke, kn, nr = k
    wand, bruest, balkon = STIL[art]
    mitte = R[:, :, :2].mean((0, 1))
    a = np.abs(np.cross(R[:, 1] - R[:, 0], R[:, 2] - R[:, 0])[:, 2]) / 2
    zd = float(R[np.argmax(a)][:, 2].max())
    zd = float(np.average(R[:, :, 2].mean(1), weights=a * (np.abs(R[:, :, 2].mean(1) - zd) < 1.2) + 1e-9))      # Hauptdach
    F = felder(W)
    # Boden rings ums Haus
    pr = np.array([o + d * (s[0] + s[1]) / 2 + np.array([d[1], -d[0]]) * .6 for o, d, st in F for s in st if s[1] - s[0] > 2])
    zg = boden(pr) if len(pr) else np.array([W[:, :, 2].min()])
    zg = float(np.nanmedian(zg)) if np.isfinite(zg).any() else float(W[:, :, 2].min())
    ng = max(1, round((zd - .35 - zg) / 2.85))
    gh = float(np.clip((zd - .35 - zg) / ng, 2.6, 3.4 if art in ("schule", "beton", "klinker") else 3.0))
    ebenen = [zd - .35 - i * gh for i in range(-6, 26)]                             # Fußbodenhöhen
    zahl = dict(fenster=0, balkon=0)
    for o, d, st in F:
        nrm = np.array([d[1], -d[0]])
        az = np.degrees(np.arctan2(nrm[0], nrm[1])) % 360
        sonne = 115 < az < 305
        for u0, u1, l0, l1, h0, h1 in st:
            L = u1 - u0
            pm = o + d * (u0 + L / 2)
            w = Wand(m, (float(o[0] + d[0] * u0), float(o[1] + d[1] * u0)), (float(d[0]), float(d[1])), (float(mitte[0]), float(mitte[1])))
            us = np.linspace(0, L, max(2, int(L / 3) + 2))
            gz = boden(np.array([o + d * (u0 + u) + nrm * .35 for u in us]))
            unten = min(l0, l1)
            gz = np.where(np.isfinite(gz), gz, unten)
            auf_boden = unten < np.max(gz) + 1.0                                    # sonst Rücksprung auf einem tieferen Dach
            oben = min(h0, h1)
            zu = min(unten, float(gz.min())) - .5 if auf_boden else unten - .05
            tor = None
            if gang is not None:
                s = shapely.LineString([pm - d * L / 2, pm + d * L / 2]).intersection(gang[0])
                if s.length > 2 and auf_boden:
                    c = (shapely.get_coordinates(s) - (o + d * u0)) @ d
                    tor = float(c.min()), float(c.max()), gang[1]
            # Achsen
            n = int(max(0, round((L - .5) / 3.45)))
            if L < 2.3:
                n = 0
            tk = (L - .4) / n if n else 0
            mitten = [.2 + tk * (i + .5) for i in range(n)]
            probe = koerper(np.array([o + d * (u0 + u) + nrm * 1.6 for u in mitten])) if n else []
            z = zlib.crc32(b"%d %d %d" % (round(pm[0]), round(pm[1]), nr))
            treppe = {i for i in range(n) if not sonne and L > 9 and i % 7 == (3 if n > 4 else n // 2)} if auf_boden else set()
            oe = []                                                                 # (ua, ub, za, zb, Feld)
            balk = {}
            for i, u in enumerate(mitten):
                kl = (i + z) % 2 if not sonne else 0
                hat = sonne and L > 6 and (balkon == "band" or balkon == "paar" and (i % 4 in (1, 2) if n > 3 else True))
                for f in ebenen:
                    if f + 2.45 > oben - .15 or f < (np.interp(u, us, gz) + .15 if auf_boden else unten - .1):
                        if not (auf_boden and f + 2.45 <= oben - .15 and f + .9 > np.interp(u, us, gz) + .5):
                            continue
                    if probe[i] > f + 1.2:
                        continue
                    if tor and u + 1.7 > tor[0] and u - 1.7 < tor[1] and f + .4 < tor[2] + .5:
                        continue
                    q = zlib.crc32(b"%d %d %d %d" % (nr, i, round(f * 10), round(az)))
                    erd = auf_boden and f < np.interp(u, us, gz) + 1.6
                    if i in treppe:
                        if not erd:
                            oe.append((u - .55, u + .55, f - .9, f + .75, TREPPE))
                        continue
                    if art == "schule" or balkon == "fensterband":
                        oe.append((u - tk / 2 + .15, u + tk / 2 - .15, f + .95, f + 2.45, BAND))
                    elif art == "glas":
                        oe.append((u - tk / 2 + .08, u + tk / 2 - .08, f + .35, f + 2.6, BAND))
                    elif erd and art == "klinker" and f > np.interp(u, us, gz) - .4:
                        oe.append((u - tk / 2 + .2, u + tk / 2 - .2, max(f, np.interp(u, us, gz)) + .1, f + 2.6, LADEN))
                    elif hat and not (erd and f < np.interp(u, us, gz) + .15):
                        oe.append((u - 1.35, u + 1.35, f + .06, f + 2.32, TUERFENSTER[q % 4]))
                        if not erd or f > np.interp(u, us, gz) + .7:
                            balk.setdefault(round(f, 3), []).append(i)
                    elif not sonne and kl and tk < 4.2 and L > 9:
                        oe.append((u - .42, u + .42, f + 1.15, f + 2.2, KLEIN))
                    else:
                        oe.append((u - .85, u + .85, f + .92, f + 2.3, FENSTER[q % 4]))
            zahl["fenster"] += len(oe)
            wandflaeche(w, wand, L, zu, h0, h1, oe, tor)
            fernwand(w, wand, bruest if balkon in ("band", "paar") and sonne and L > 6 else None, L, zu, h0, h1, oben, ebenen, gz, us, auf_boden, tor, bool(n) and max(probe) < oben - 1, art)
            for u0_, u1_, za, zb, f in oe:
                fenster(w, u0_, u1_, za, zb, f, wand, nr)
            # Balkone: benachbarte Achsen bilden eine Platte
            for f, ii in balk.items():
                g = []
                for i in ii:
                    if g and i == g[-1][-1] + 1:
                        g[-1].append(i)
                    else:
                        g.append([i])
                for q in g:
                    balkone(w, mitten[q[0]] - tk / 2 + .12, mitten[q[-1]] + tk / 2 - .12, f, bruest, [mitten[i] - tk / 2 for i in q[1::1]] if balkon == "band" else [mitten[i] - tk / 2 for i in q[2::2]])
                    zahl["balkon"] += 1
            # Eingang unter dem Treppenhaus
            for i in treppe:
                u, g = mitten[i], float(np.interp(mitten[i], us, gz))
                if probe[i] > g + 2.5 or oben < g + 3 or tor and tor[0] - 2 < u < tor[1] + 2:
                    continue
                w.tafel("eg_fenster", u - .75, u + .75, g + .05, g + 2.3, .03, uv=_uv(EINGANG))
                w.kasten("eg_beton", u - 1.3, u + 1.3, 0, 1.3, g + 2.5, g + 2.68)
                w.kasten("eg_beton", u - 1.1, u + 1.1, 0, 1.2, g - .5, g + .06, unten=False)
            if auf_boden:                                                           # Sockel folgt dem Gelände
                for a, b, za, zb in zip(us[:-1], us[1:], gz[:-1], gz[1:]):
                    if tor and b > tor[0] and a < tor[1]:
                        continue
                    if min(h0, h1) > max(za, zb) + 1:
                        w.tafel("eg_beton", a, b, min(za, zb) - .5, za + .38, .04, z1b=zb + .38)
            attika(w, wand, L, h0, h1, .95 if oben < zd - 1.5 else .35)
            if auf_boden:                                                           # Kollision
                r = [(0, L)] if not tor else [(0, tor[0]), (tor[1], L)]
                for a, b in r:
                    w.tafel("eg_beton", a, b, zu, max(zu + 1, min(oben, zu + 9)), ebene="kollision")
    dach(m, R, mitte, zd, nr, art)
    return zahl


def wandflaeche(w, wand, L, zu, h0, h1, oe, tor):
    mat = "eg_" + wand
    k = 2.0 if wand in ("klinker",) else 4.0
    top = lambda u: h0 + (h1 - h0) * u / L
    o = list(oe) + ([(max(tor[0], 0), min(tor[1], L), zu, tor[2], None)] if tor else [])
    oben = min(h0, h1)
    zc = sorted({round(zu, 3), round(oben, 3), *(round(x, 3) for q in o for x in q[2:4] if zu < x < oben)})
    # Bänder gleicher Öffnungen senkrecht zusammenfassen
    letzte = {}
    for a, b in zip(zc[:-1], zc[1:]):
        if b - a < 1e-3:
            continue
        s, u = [], 0.0
        for q in sorted((q for q in o if q[2] <= a + 2e-3 and q[3] >= b - 2e-3), key=lambda q: q[0]):
            if q[0] > u:
                s.append((round(u, 3), round(q[0], 3)))
            u = max(u, q[1])
        if u < L:
            s.append((round(u, 3), round(L, 3)))
        neu = {}
        for x in s:
            neu[x] = letzte.pop(x)[0] if x in letzte else a, b
        for x, (y0, y1) in letzte.items():
            w.tafel(mat, *x, y0, y1, k=k)
        letzte = neu
    for x, (y0, y1) in letzte.items():
        w.tafel(mat, *x, y0, y1, k=k)
    if abs(h1 - h0) > .01:
        w.tafel(mat, 0, L, oben, h0, k=k, z0b=oben, z1b=h1)


def fernwand(w, wand, bruest, L, zu, h0, h1, oben, ebenen, gz, us, auf_boden, tor, hell, art):
    """Vereinfachte Wand für die Ferne: ein Streifen je Geschoss mit Fensterraster"""
    if tor:
        for a, b in ((0, tor[0]), (tor[1], L)):
            w.tafel("eg_" + wand, a, b, zu, tor[2], ebene="fern")
        zu = tor[2]
    reihe = FERNREIHE[(wand, bruest)] if (wand, bruest) in FERNREIHE else FERNREIHE[(wand, None)]
    f = [x for x in ebenen if x + 2.5 < oben and x > (gz.max() if auf_boden else zu) + .1] if hell and L > 2.3 else []
    lo, hi = (min(f), max(f)) if f else (oben, oben)
    gh = abs(ebenen[0] - ebenen[1])
    if f:
        hi = min(oben, hi + gh)
        w.tafel("eg_" + wand, 0, L, zu, lo, ebene="fern")
        n = max(1, round((L - .5) / 3.45))
        for x in f:
            z1 = min(x + gh, oben)
            w.tafel("eg_fern", 0, L, x, z1, uv=(0, n, (reihe + .02) / len(FERNREIHE), (reihe + .98) / len(FERNREIHE)), ebene="fern")
        w.tafel("eg_" + wand, 0, L, hi, h0, z0b=hi, z1b=h1, ebene="fern")
    else:
        w.tafel("eg_" + wand, 0, L, zu, h0, z0b=zu, z1b=h1, ebene="fern")


def fenster(w, a, b, za, zb, feld, wand, nr, tief=.14):
    mat = "eg_fenster"
    if feld in FENSTER or feld in TUERFENSTER:
        z = zlib.crc32(b"%d %d %d" % (round(w.p[0] * 4 + a * 4), round(w.p[1] * 4), round(za * 4))) % 100
        if z < 17:
            mat = "fl_b" if z % 4 == 0 else "fl_a" if z % 3 else "fl_c"
    if feld is BAND or feld is LADEN:
        n = max(1, round((b - a) / 3.2))
        for i in range(n):
            w.tafel(mat, a + (b - a) * i / n, a + (b - a) * (i + 1) / n, za, zb, -tief, uv=_uv(feld))
    else:
        w.tafel(mat, a, b, za, zb, -tief, uv=_uv(feld))
    m = "eg_" + wand
    w.seite(m, a, -tief, 0, za, zb, 1)
    w.seite(m, b, -tief, 0, za, zb, -1)
    w.platte(m, a, b, -tief, 0, zb, -1)
    if feld in TUERFENSTER:
        return
    w.platte("eg_metall", a - .04, b + .04, -tief, .05, za, 1)                       # Fensterblech
    w.tafel("eg_metall", a - .04, b + .04, za - .05, za, .05)


def balkone(w, a, b, f, bruest, trenn, tief=1.45):
    p = "eg_" + bruest
    w.platte("eg_beton", a, b, 0, tief, f, 1)
    w.platte("eg_beton", a, b, 0, tief, f - .2, -1)
    w.tafel("eg_beton", a, b, f - .2, f + .08, tief)
    for u, s in ((a, -1), (b, 1)):
        w.seite("eg_beton", u, 0, tief, f - .2, f, s)
        w.seite(p, u, 0, tief - .05, f, f + 1.0, s)
        w.seite(p, u - s * .06, 0, tief - .05, f, f + 1.0, -s)
    w.tafel(p, a, b, f + .1, f + 1.0, tief - .02)
    q = [w.P(b, f + .1, tief - .09), w.P(a, f + .1, tief - .09), w.P(a, f + 1.0, tief - .09), w.P(b, f + 1.0, tief - .09)]
    w.m.viereck(w.ebene, p, q, [(b / 4, 0), (a / 4, 0), (a / 4, -.22), (b / 4, -.22)], (-w.n[0], -w.n[1], 0.0), w.ort)
    w.platte("eg_metall", a, b, tief - .11, tief + .01, f + 1.02, 1)
    w.tafel("eg_metall", a, b, f + .97, f + 1.02, tief + .01)
    for u in trenn:                                                                 # Trennwände zwischen den Wohnungen
        w.kasten("eg_beton", u - .06, u + .06, 0, tief - .1, f, f + 2.4, unten=False)


def attika(w, wand, L, h0, h1, h):
    mat = "eg_" + wand
    if abs(h1 - h0) > .12 * L + .05:
        return
    w.tafel(mat, 0, L, h0, h0 + h, z0b=h1, z1b=h1 + h)
    a, b = -.02, L + .02
    p = [w.P(a, h0 + h, .05), w.P(b, h1 + h, .05), w.P(b, h1 + h, -.26), w.P(a, h0 + h, -.26)]
    for e in ("nah", "fern"):
        w.m.viereck(e, "eg_metall", p, [(0, 0)] * 4, (0., 0., 1.), w.ort)
    w.tafel("eg_metall", a, b, h0 + h - .1, h0 + h, .05, z0b=h1 + h - .1, z1b=h1 + h)
    w.tafel(mat, 0, L, h0, h0 + h, z0b=h1, z1b=h1 + h, ebene="fern")
    q = [w.P(b, h1 - .02, -.25), w.P(a, h0 - .02, -.25), w.P(a, h0 + h, -.25), w.P(b, h1 + h, -.25)]
    w.m.viereck("nah", "eg_beton", q, [(b / 4, 0), (a / 4, 0), (a / 4, -h / 4), (b / 4, -h / 4)], (-w.n[0], -w.n[1], 0.0), w.ort)


def dach(m, R, mitte, zd, nr, art):
    ort = float(mitte[0]), float(mitte[1])
    for t in R:
        n = np.cross(t[1] - t[0], t[2] - t[0])
        if n[2] < 0:
            t, n = t[::-1], -n
        l = np.linalg.norm(n)
        if l < 1e-4:
            continue
        for e in ("nah", "fern"):
            m.viereck(e, "eg_kies", [tuple(map(float, x)) for x in t], [(float(x[0] - E0) / 5 % 400, float(x[1] - N0) / 5 % 400) for x in t], tuple(map(float, n / l)), ort)
    # Dachgeräte: Aufzugskopf und Lüfter auf dem Hauptdach
    f = shapely.union_all([shapely.Polygon(t[:, :2]).buffer(.01) for t in R if abs(t[:, 2].mean() - zd) < .8])
    innen = f.buffer(-2.6)
    if innen.is_empty:
        return
    g = max(shapely.get_parts(innen), key=lambda q: q.area)
    r = np.random.default_rng(nr)
    x0, y0, x1, y1 = g.bounds
    e = shapely.get_coordinates(shapely.minimum_rotated_rectangle(f))
    d = max((e[1] - e[0], e[2] - e[1]), key=lambda q: np.hypot(*q))
    d = d / np.hypot(*d)
    s = np.array([d[1], -d[0]])
    p = [(np.array(g.representative_point().coords[0]), 2.6, 1.9, 2.3)] if g.area > 60 and art not in ("schule",) else []
    for q in r.uniform((x0, y0), (x1, y1), (60, 2)):
        if len(p) < 7 and g.contains(shapely.Point(q)) and all(np.hypot(*(q - x[0])) > 5 for x in p):
            p.append((q, *([.45, .45, 1.0] if len(p) % 3 else [1.1, .7, .8])))
    for c, a, b, h in p:
        o = c - d * a + s * b
        w = Wand(m, (float(o[0]), float(o[1])), (float(d[0]), float(d[1])), ort)
        mat = "eg_beton" if a > 2 else "eg_metall"
        w.kasten(mat, 0, 2 * a, -2 * b, 0, zd - .3, zd + h, unten=False, hinten=True)


def durchfahrt(m, R, gang, zdecke, boden):
    """Decke und Seitenwände des Durchgangs, dazu die Kollision der Seitenwände"""
    f = shapely.union_all([shapely.Polygon(t[:, :2]).buffer(.02) for t in R])
    g = max(shapely.get_parts(gang.intersection(f)), key=lambda q: q.area).simplify(.05)
    ort = tuple(map(float, g.centroid.coords[0]))
    for t in shapely.get_parts(shapely.constrained_delaunay_triangles(g)):
        c = shapely.get_coordinates(t)[:3]
        if (c[1] - c[0])[0] * (c[2] - c[0])[1] - (c[1] - c[0])[1] * (c[2] - c[0])[0] > 0:
            c = c[::-1]
        for e in ("nah", "fern"):
            m.viereck(e, "eg_decke", [(float(x), float(y), zdecke) for x, y in c], [((x - ort[0]) / 3, (y - ort[1]) / 3) for x, y in c], (0., 0., -1.), ort)
    rand = shapely.get_coordinates(shapely.orient_polygons(g).exterior)
    grenze = f.boundary.buffer(.35)
    for a, b in zip(rand[:-1], rand[1:]):                                           # Rand läuft gegen den Uhrzeigersinn, innen ist links
        L = float(np.hypot(*(b - a)))
        if L < .3 or grenze.contains(shapely.LineString([a, b])):
            continue
        d = (a - b) / L
        z = boden(np.linspace(b, a, 4))
        z0 = float(np.nanmin(z)) - .6 if np.isfinite(z).any() else zdecke - 6
        w = Wand(m, (float(b[0]), float(b[1])), (float(d[0]), float(d[1])), ort)
        for e in ("nah", "fern", "kollision"):
            w.tafel("eg_weiss", 0, L, z0, zdecke, ebene=e)


# ---------------------------------------------------------------- Texturen
def _putz(rgb, S=512, seed=3):
    import campbell
    a = campbell.tex_putz(rgb, S, seed)
    return a


def tex_beton(S=512):
    """Sichtbeton mit Schalungsstößen (4 x 4 m)"""
    from PIL import Image
    a = np.asarray(_putz(PUTZ["beton"], S, 21), np.float32).copy()
    for i in range(0, S, S // 4):
        a[i:i + 2] *= .86
    for j in range(0, S, S // 2):
        a[:, j:j + 2] *= .88
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def tex_platten(S=512):
    """Faserzementplatten ocker (4 x 4 m, Platten 1,0 x 0,5 m)"""
    from PIL import Image
    r = np.random.default_rng(5)
    a = np.empty((S, S, 3), np.float32)
    h, b = S // 8, S // 4
    for i in range(8):
        for j in range(4):
            a[i * h:(i + 1) * h, j * b:(j + 1) * b] = np.array((184, 132, 74)) * r.uniform(.94, 1.05)
    for i in range(0, S, h):
        a[i:i + 2] *= .7
    for j in range(0, S, b):
        a[:, j:j + 2] *= .75
    return Image.fromarray(np.clip(a + r.normal(0, 2.5, (S, S, 1)), 0, 255).astype(np.uint8))


def tex_kies(S=512):
    from PIL import Image
    r = np.random.default_rng(6)
    n = r.normal(0, 1, (S, S))
    f = np.fft.fft2(r.normal(0, 1, (S, S)))
    fy, fx = np.meshgrid(np.fft.fftfreq(S), np.fft.fftfreq(S), indexing="ij")
    w = np.real(np.fft.ifft2(f * np.exp(-((fx * 40) ** 2 + (fy * 40) ** 2))))
    a = np.array((122, 119, 112), np.float32) * (1 + .08 * n + .07 * w / w.std())[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def tex_fenster():
    """Atlas 4 x 4 zu 256 Punkten: Fenster, Balkontüren, Treppenhausglas, Eingang, Laden, Fensterband, Keller, Kleinfenster"""
    from PIL import Image
    S = 256
    r = np.random.default_rng(12)
    A = np.zeros((1024, 1024, 3), np.float32)
    yy, xx = np.mgrid[0:S, 0:S]

    def glas(hell=1.0):
        g = (yy / S)[..., None]
        a = np.array([112, 134, 154]) * (1 - g) + np.array([40, 48, 56]) * g
        return a * hell * (1 + .15 * (((xx * 1.1 + yy * .5) % 170) < 50))[..., None]

    def rahmen(a, xs, ys, b=9, f=(224, 223, 217)):
        for x in xs:
            q = int(np.clip(x - b // 2, 0, S - b))
            a[:, q:q + b] = f
            a[:, min(q + b, S - 2):min(q + b, S - 2) + 2] *= .75
        for y in ys:
            q = int(np.clip(y - b // 2, 0, S - b))
            a[q:q + b] = f
            a[min(q + b, S - 3):min(q + b, S - 3) + 3] *= .6
    for i in range(4):                                                  # Fenster
        a = glas((1, .92, .7, .95)[i])
        if i == 1:
            a[:, 14:70] = a[:, 186:242] = np.array([186, 182, 172]) * (.86 + .14 * np.sin(np.arange(56) * .7))[None, :, None]
        if i == 3:
            a[:118] = 204
            a[:118:8] = 170
        rahmen(a, (0, 160 if i % 2 else 128, S), (0, S))
        A[:S, i * S:(i + 1) * S] = a
        b = glas((.8, .7, .9, .62)[i])                                  # Balkontür links, Fenster rechts
        if i in (0, 2):
            b[:, 110:160] = np.array([192, 186, 172]) * (.86 + .14 * np.sin(np.arange(50) * .8))[None, :, None]
        b[164:, 92:] = (206, 205, 199)
        if i == 3:
            b[:70] = 196
            b[:70:7] = 165
        rahmen(b, (0, 88, 172, S), (0, S))
        b[160:167, 88:] = (190, 189, 184)
        A[S:2 * S, i * S:(i + 1) * S] = b
    t = glas(.95)
    rahmen(t, (0, 128, S), (0, 64, 128, 192, S), 8, (110, 114, 118))
    A[2 * S:3 * S, :S] = t
    e = glas(.6)
    e[:, 170:] = (96, 100, 104)
    e[40:120, 186:240] = (150, 152, 152)
    e[40:120:16, 186:240] = (90, 92, 94)
    rahmen(e, (0, 168, S), (0, 40, S), 10, (84, 90, 96))
    e[128:150, 146:152] = (210, 210, 208)
    A[2 * S:3 * S, S:2 * S] = e
    l = glas(.72)
    l[150:240, 30:226] = l[150:240, 30:226] * .5 + r.uniform(60, 150, (3, 7, 3)).repeat(30, 0).repeat(28, 1) * .5
    rahmen(l, (0, 128, S), (0, 44, S), 8, (92, 94, 96))
    A[2 * S:3 * S, 2 * S:3 * S] = l
    f = glas(.95)
    rahmen(f, (0, 86, 171, S), (0, 70, S), 7, (120, 126, 132))
    A[2 * S:3 * S, 3 * S:] = f
    k = glas(.5)
    rahmen(k, (0, S), (0, S), 14, (150, 150, 148))
    A[3 * S:, :S] = k
    k = glas(.85)
    rahmen(k, (0, S), (0, S), 18)
    A[3 * S:, S:2 * S] = k
    A[3 * S:, 2 * S:] = 128
    return Image.fromarray(np.clip(A + r.normal(0, 1.5, (1024, 1024, 1)), 0, 255).astype(np.uint8))


FERNREIHE = {k: i for i, k in enumerate(dict.fromkeys([(w, None) for w, _, _ in STIL.values()] + [(w, b) for w, b, a in STIL.values() if a in ("band", "paar")]))}


def _farbe(w):
    return PUTZ.get(w) or {"ocker": (184, 132, 74), "schiefer": (74, 62, 54), "klinker": (112, 66, 54)}[w]


def tex_fern():
    """Eine Fensterachse (3,45 m) mal ein Geschoss je Reihe"""
    from PIL import Image
    n, H, W = len(FERNREIHE), 64, 128
    a = np.zeros((n * H, W, 3), np.float32)
    for (w, b), i in FERNREIHE.items():
        q = a[i * H:(i + 1) * H]
        q[:] = _farbe(w)
        if w == "blaugrau":
            q[6:56, 3:125] = (74, 88, 100)
        elif b:
            q[:46, 14:114] = (70, 78, 86)
            q[:46, 58:62] = 150
            q[:6] *= .6
            q[38:60] = _farbe(b)
            q[60:] = np.array(PUTZ["beton"]) * .7
        else:
            q[11:42, 33:95] = 205
            q[14:39, 36:92] = (82, 94, 106)
            q[14:39, 62:66] = 205
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def bilder():
    import campbell
    b = {f"eg_{k}": (lambda c=c, i=i: _putz(c, 512, 30 + i)) for i, (k, c) in enumerate(PUTZ.items())}
    b.update(eg_beton=tex_beton, eg_ocker=tex_platten, eg_schiefer=lambda: campbell.tex_schiefer((78, 65, 56), seed=14), eg_klinker=lambda: campbell.tex_klinker((112, 66, 54), seed=15),
             eg_kies=tex_kies, eg_fenster=tex_fenster, eg_fern=tex_fern, eg_decke=lambda: campbell.tex_decke(), fl_a=tex_fenster, fl_b=tex_fenster, fl_c=tex_fenster)
    return b


GLANZ = {"eg_fenster": (.5, 90), "fl_a": (.5, 90), "fl_b": (.5, 90), "fl_c": (.5, 90), "eg_metall": (.12, 25), "eg_fern": (.12, 40)}


def netzbytes(name, v, t, mat, mitte, lin, lout, sicht, schatten):
    """Wie KN5._mesh_bytes, aber mit der Zellenmitte als Bezug: sonst wechseln die Netze einer Zelle nicht gleichzeitig"""
    b = KN5._mesh_bytes(name, v[:, :3], v[:, 3:6], v[:, 6:8], np.tile(np.float32([1, 0, 0]), (len(v), 1)), t, mat, schatten, True, False, 0, 0., 0., sicht)
    r = float(np.linalg.norm(v[:, :3] - mitte, axis=1).max()) + .1
    return b[:-25] + struct.pack("<ff3ff?", lin, lout, *map(float, mitte), r, sicht)


def schreiben(m, ziel):
    import textures
    from dds import dds_bc1
    from PIL import Image
    k, B = KN5("emmertsgrund"), bilder()
    teile = {}
    for (ebene, mat, x, y), (v, t) in m.t.items():
        teile.setdefault((x, y), {})[ebene, mat] = np.array(v, np.float32), np.array(t, np.int64)
    zahl, nr = {}, 0
    for (x, y), g in sorted(teile.items()):
        V = np.concatenate([v[:, :3] for v, _ in g.values()])
        mitte = (V.min(0) + V.max(0)) / 2
        nr += 1
        for (ebene, mat), (v, t) in sorted(g.items()):
            if mat not in k._mat_index:
                bild = f"eg_{mat}.dds" if mat.startswith("fl_") else f"{mat}.dds"
                k.add_texture(bild, dds_bc1(Image.fromarray(np.asarray(B[mat]()))) if mat in B else textures.flat_dds((92, 95, 98)))
                sp, ex = GLANZ.get(mat, (.03, 25.))
                k.add_material(mat, "ksPerPixel", {"ksAmbient": .24, "ksDiffuse": .52, "ksSpecular": sp, "ksSpecularEXP": float(ex), "ksEmissive": (0., 0., 0.), "ksAlphaRef": 0.}, {"txDiffuse": bild})
            q, i = np.unique(v, axis=0, return_inverse=True)
            t = i.reshape(-1)[t]
            t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
            koll = ebene == "kollision"
            for j in range(0, len(t), 21000):
                s = t[j:j + 21000]
                u, s = np.unique(s, return_inverse=True)
                name = ("1WALL_emmertsgrund" if koll else f"eg_{ebene}_{mat[3:]}") + f"_{nr}" + (f"_{j // 21000}" if len(t) > 21000 else "")
                lin, lout = (0., 0.) if koll else (0., NAH) if ebene == "nah" else (NAH, FERN)
                k.nodes.append(netzbytes(name, q[u], s.reshape(-1, 3), k._mat_index[mat], mitte, lin, lout, not koll, not koll))
            z = zahl.setdefault(ebene, [0, 0])
            z[0] += len(t)
            z[1] += 1
    k.write(ziel)
    print("Dreiecke, Netze:", zahl, f"{Path(ziel).stat().st_size / 1e6:.1f} MB")


def bau(block, ziel, nur=None):
    import emmertsgrund_netz as netz
    boden = Gelaende(sorted(Path(block).glob("block_477_546[68].kn5")))
    koerper, m = Koerper(), Netz()
    wege = {r["id"]: r for r in netz.wege()}
    arten, summe = {}, dict(fenster=0, balkon=0)
    for k in auswahl():
        if nur and k not in nur:
            continue
        b, cl = lod2.parse(*k[:2]), lod2.closures(*k[:2])
        W = np.concatenate([b["walls"][b["wall_bid"] == k[2]], cl["walls"][cl["wall_bid"] == k[2]]])
        R = b["roofs"][b["roof_bid"] == k[2]]
        W, R = ebnen(W, R)
        e, n = b["centers"][k[2]]
        art = stil(k, e, n, R[:, :, 2].max() - W[:, :, 2].min(), str(b["func"][k[2]]))
        arten[art] = arten.get(art, 0) + 1
        gang = None
        if k in DURCHFAHRT:
            l = shapely.LineString(wege[DURCHFAHRT[k]]["xy"])
            f = shapely.union_all([shapely.Polygon(t[:, :2]).buffer(.02) for t in R])
            c = shapely.get_coordinates(l)
            v0, v1 = (c[0] - c[1]) / np.hypot(*(c[0] - c[1])), (c[-1] - c[-2]) / np.hypot(*(c[-1] - c[-2]))
            l = shapely.LineString([c[0] + v0 * 6, *c, c[-1] + v1 * 6])
            g = l.buffer(GANG_HALB, cap_style="flat")
            zf = np.nanmax(boden(shapely.get_coordinates(shapely.line_interpolate_point(l.intersection(f.buffer(1)), np.linspace(0, 1, 30), normalized=True))))
            gang = g, float(zf) + LICHTE
            print("  Durchfahrt", k, "Fahrbahn bis", round(float(zf), 2), "Decke", round(gang[1], 2), "Breite", 2 * GANG_HALB)
        z = haus(m, k, W, R, art, boden, koerper, gang)
        if gang:
            durchfahrt(m, R, *gang, boden)
        for a in z:
            summe[a] += z[a]
    print(sum(arten.values()), "Häuser", arten, summe)
    schreiben(m, ziel)


GANG_HALB = 5.6

if __name__ == "__main__":
    if sys.argv[1] == "ids":
        w = auswahl()
        Path(sys.argv[2]).write_text(json.dumps([list(map(int, x)) for x in w]))
        print(len(w), "Körper")
    else:
        bau(sys.argv[2], sys.argv[3])
