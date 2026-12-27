"""Klinik Speyererhof, Max-Planck-Institut für Kernphysik und EMBL als Detailmodell.

Umriss, Stufen und Höhen kommen aus den LoD2-Körpern, bei neueren Häusern aus OSM-Grundriss und Oberflächenmodell. Eigene Formen haben
das runde Schulungszentrum mit den beiden Wendelbändern, der Altbau der Klinik (Putzstreifen, Läden, Ziegeldach, Gauben), die
Bogenbrücke darüber, die Parkhäuser und das befahrbare Parkdeck. Die Klinik folgt vorhandenen Straßenbildern, beim Institut und beim
EMBL sind Fassaden aus Bauzeit, Luftbild und Geschosshöhen angenommen. Keine Schrift, keine Logos.

    python campus_bauten.py ids  ZIEL.json                  ersetzte LoD2-Körper [[ke, kn, Nummer], ...]
    python campus_bauten.py bau  BLOCKORDNER ZIEL.kn5       Modell auf dem Gelände der Blöcke im Ordner

Daten: LoD2, DOM, DOP (c) LGL BW, dl-de/by-2-0; Grundrisse (c) OpenStreetMap-Mitwirkende, ODbL
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import shapely

import emmertsgrund_bauten as E
import lod2
from campus_netz import BLOECKE, BOX, KACHELN, ORDNER
from emmertsgrund_bauten import E0, H0, N0, Netz, Wand, ebnen, felder, netzbytes
from kn5 import KN5

NAH, FERN = 420.0, 2600.0
SEG = 5.0                                               # m, Fensterband je Textur

# Wand, Fensterband von/bis über Fußboden, Fenster, Rücksprung, Dach
STIL = {
    "band_weiss": ("weiss", .95, 2.65, "band", .16, "gruen"), "band_beton": ("beton", .95, 2.7, "band", .22, "kies"),
    "band_dunkel": ("anthrazit", .75, 2.75, "band", .12, "gruen"), "glas": ("weiss", .25, 3.35, "glas", .10, "gruen"),
    "holz": ("holz", .95, 2.6, "band", .12, "gruen"), "halle": ("blech", 1.1, 2.7, "band", .10, "membran"),
    "putz": ("weiss", .95, 2.3, "band", .14, "kies"), "parkhaus": ("lamelle", 1.15, 2.45, "dunkel", .45, "solar"),
    "werk": ("blech", 9., 9., "band", .1, "kies"), "stein": ("beton", .9, 2.8, "band", .3, "gruen"),
}
# (ke, kn, Nummer): (Stil, Geschosshöhe)
HAUS = {
    # EMBL
    (478, 5470, 7): ("band_beton", 3.8), (478, 5470, 2): ("band_beton", 3.8), (478, 5470, 1): ("band_beton", 3.8), (478, 5470, 37): ("band_dunkel", 3.7),
    (479, 5470, 3): ("band_beton", 3.8), (479, 5470, 6): ("band_weiss", 3.8), (478, 5470, 41): ("glas", 3.9), (478, 5470, 22): ("parkhaus", 2.9),
    (478, 5470, 72): ("band_weiss", 3.4), (478, 5470, 23): ("band_weiss", 3.4), (479, 5470, 13): ("holz", 3.2),
    # Max-Planck-Institut
    (478, 5470, 55): ("halle", 4.0), (478, 5470, 35): ("band_beton", 3.7), (478, 5470, 64): ("band_beton", 3.5), (478, 5470, 54): ("band_beton", 3.6),
    (478, 5470, 34): ("stein", 3.6), (478, 5470, 58): ("band_beton", 3.5), (478, 5470, 53): ("band_beton", 3.5), (478, 5470, 48): ("werk", 4.0),
    (478, 5470, 49): ("putz", 3.4), (478, 5470, 36): ("putz", 3.0), (478, 5470, 62): ("putz", 2.9), (478, 5470, 63): ("putz", 2.9),
    (478, 5470, 27): ("werk", 3.5), (478, 5470, 32): ("werk", 3.5),
    # Klinik
    (478, 5471, 5): ("klinik", 3.45), (478, 5471, 16): ("band_weiss", 3.45), (478, 5471, 15): ("holz", 3.4), (478, 5471, 13): ("alt", 3.55),
}
RUND = (478, 5470, 47)                                  # Schulungszentrum, eigene Form
DECK = (478, 5471, 14)                                  # Parkdeck der Klinik, befahrbar
NUR_WEG = [RUND, DECK, (478, 5470, 25), (478, 5470, 26), (478, 5470, 42), (478, 5471, 0)]      # 25, 26, 42: stehen im Oberflächenmodell nicht mehr
# Häuser, die im LoD2 fehlen: OSM-Nummer: (Stil, Geschosshöhe, Dachhöhe NHN oder None = nDOM über Gelände)
NEU = {52036379: ("parkhaus", 2.9, 294.5), 914122614: ("band_dunkel", 4.4, 306.8), 709876005: ("band_dunkel", 3.8, 314.5), 145384891: ("band_beton", 3.6, 312.6),
       145384915: ("holz", 3.2, 319.4), 1026448116: ("holz", 3.2, 322.1)}
BILD, WUERFEL = 787538454, [(478875.6, 5470330.6), (478903.6, 5470297.9), (478934.9, 5470325.2), (478906.4, 5470357.6)]     # Bildgebungszentrum: Terrasse 302,1, Kubus 306,8
GIEBEL = {(478, 5470, 7)}                               # geneigtes Dach: Attika läuft den Giebel mit hinauf, sonst steht ihr Ende an der Traufe als Spitze frei
STEG = [(478886.5, 5471356.8), (478913.1, 5471349.8)]   # Bogenbrücke vom Altbau zum Hang


def ids():
    return sorted([*HAUS, *NUR_WEG])


def grundrisse():
    """OSM-Grundrisse der fehlenden Häuser aus campus/grundrisse.json"""
    return {int(k): shapely.Polygon(v).buffer(0) for k, v in json.loads((ORDNER / "grundrisse.json").read_text()).items()}


def koerper(poly, zu, zo):
    """Prisma -> (Wanddreiecke, Dachdreiecke) wie im LoD2"""
    W, R = [], []
    for q in shapely.get_parts(poly.simplify(.05)):
        if q.area < 6:
            continue
        q = shapely.orient_polygons(q)
        for ring in (q.exterior, *q.interiors):         # außen gegen den Uhrzeigersinn, Höfe im Uhrzeigersinn: frei liegt rechts
            c = shapely.get_coordinates(ring)
            for a, b in zip(c[:-1], c[1:]):
                A, B, C, D = (*a, zu), (*b, zu), (*b, zo), (*a, zo)
                W += [(A, B, C), (A, C, D)]
        for t in shapely.get_parts(shapely.constrained_delaunay_triangles(q)):
            t = shapely.get_coordinates(t)[:3]
            if (t[1] - t[0])[0] * (t[2] - t[0])[1] - (t[1] - t[0])[1] * (t[2] - t[0])[0] < 0:
                t = t[::-1]
            R.append([(*p, zo) for p in t])
    return np.array(W, float), np.array(R, float)


class Daecher:
    """Dachhöhe über einem Punkt, zum Erkennen verdeckter Wandteile"""

    def __init__(self, R):
        self.z, self.baum = R[:, :, 2].mean(1), shapely.STRtree(shapely.polygons(R[:, :, :2]))

    def __call__(self, p):
        z = np.full(len(p), -1e9)
        i, j = self.baum.query(shapely.points(np.asarray(p, float).reshape(-1, 2)), predicate="intersects")
        np.maximum.at(z, i, self.z[j])
        return z


def _streu(*a):
    return zlib.crc32(" ".join(str(round(float(x))) for x in a).encode())


def fenstermat(f, *ort):
    """Ein Teil der Scheiben leuchtet nachts: Materialnamen fl_a bis fl_c wie bei den übrigen Häusern"""
    z = _streu(*ort) % 100
    if f == "band" and z < 24:
        return "fl_b" if z < 5 else "fl_c" if z < 10 else "fl_a"
    return "cp_" + f


def flaeche(m, mat, R, ort, k=5.0, ebenen=("nah", "fern"), dz=0.0, dreh=None):
    """Waagerechte oder geneigte Dreiecke von oben, dreh: Richtung der Textur (Einheitsvektor)"""
    c, s = dreh if dreh is not None else (1.0, 0.0)
    for t in R:
        n = np.cross(t[1] - t[0], t[2] - t[0])
        if n[2] < 0:
            t, n = t[::-1], -n
        l = np.linalg.norm(n)
        if l < 1e-4:
            continue
        o = t[:, :2] - ort
        uv = [(float((x * c + y * s) / k), float((-x * s + y * c) / k)) for x, y in o]
        for e in ebenen:
            m.viereck(e, mat, [(float(x), float(y), float(z) + dz) for x, y, z in t], uv, tuple(map(float, n / l)), ort)


def kante(w, L, h0, h1, wand, h=.45, steil=.12):
    """Attika mit Blechabdeckung, nah mit Innenseite"""
    mat = "cp_" + wand
    if abs(h1 - h0) > steil * L + .05:
        return
    for e in ("nah", "fern"):
        w.tafel(mat, 0, L, h0, h0 + h, z0b=h1, z1b=h1 + h, ebene=e)
        p = [w.P(-.02, h0 + h, .05), w.P(L + .02, h1 + h, .05), w.P(L + .02, h1 + h, -.3), w.P(-.02, h0 + h, -.3)]
        w.m.viereck(e, "cp_metall", p, [(0, 0)] * 4, (0., 0., 1.), w.ort)
    w.tafel("cp_metall", -.02, L + .02, h0 + h - .1, h0 + h, .05, z0b=h1 + h - .1, z1b=h1 + h)
    q = [w.P(L, h1 - .02, -.29), w.P(0, h0 - .02, -.29), w.P(0, h0 + h, -.29), w.P(L, h1 + h, -.29)]
    w.m.viereck("nah", "cp_beton", q, [(L / 4, 0), (0, 0), (0, -h / 4), (L / 4, -h / 4)], (-w.n[0], -w.n[1], 0.0), w.ort)


def klinikstil(p):
    """Neubau der Klinik: Bettenhaus mit weißen Bändern, Therapiebau davor mit ockerfarbenen Platten (Straßenbilder)"""
    return "holz" if p[0] > 478874 and p[1] < 5471432 else "band_weiss"


def wandfeld(w, art, L, zu, h0, h1, ebenen, gz, us, auf_boden, frei, gh):
    """Eine Wandfläche: Fensterbänder je Geschoss, abschnittsweise zu 5 m. frei(u, f): Fenster möglich?"""
    wand, s0, s1, fen, tief, _ = STIL[art]
    mat = "cp_" + wand
    n = max(1, round(L / SEG))
    zahl = 0
    top = lambda u: h0 + (h1 - h0) * u / L
    offen_alt = {}
    for i in range(n):
        a, b = L * i / n, L * (i + 1) / n
        g = float(np.interp([a, (a + b) / 2, b], us, gz).max()) if auf_boden else -1e9
        oben = min(top(a), top(b))
        z, offen = zu, {}
        if L >= .8:
            for f in ebenen:
                o = f + min(s1, gh - .3)
                if f + s0 < max(zu, g) + .25 or o > oben - .3 or not frei((a + b) / 2, f):
                    continue
                offen[round(f, 2)] = (f + s0, o)
        for q, (za, zb) in sorted(offen.items()):
            w.tafel(mat, a, b, z, za)
            w.tafel(mat, a, b, z, za, ebene="fern")
            m = fenstermat(fen, *w.P((a + b) / 2, za))
            hb = (b - a) / SEG
            uv = (0, max(1, round(hb * 4)) / 4 if hb > .12 else hb, 0, 1) if fen != "dunkel" else (0, hb, 0, 1)
            w.tafel(m, a, b, za, zb, -tief, uv=uv)
            w.tafel("cp_" + fen, a, b, za, zb, 0, uv=uv, ebene="fern")
            w.platte("cp_metall" if fen != "dunkel" else mat, a, b, -tief, .04, za, 1)
            w.platte(mat, a, b, -tief, 0, zb, -1)
            if i == 0 or q not in offen_alt:
                w.seite(mat, a, -tief, 0, za, zb, 1)
            if i == n - 1:
                w.seite(mat, b, -tief, 0, za, zb, -1)
            z = zb
            zahl += 1
        for q, (za, zb) in offen_alt.items():
            if q not in offen:
                w.seite(mat, a, -tief, 0, za, zb, -1)
        for e in ("nah", "fern"):
            w.tafel(mat, a, b, z, top(a), z0b=z, z1b=top(b), ebene=e)
        if fen == "dunkel":                             # Stützen vor der offenen Parkebene
            w.kasten("cp_beton", a - .15, a + .15, -.4, -.1, max(zu, g), oben - .2, unten=False)
        offen_alt = offen
    return zahl


def haus(m, name, W, R, art, gh, boden, dach):
    """Ein Körper -> Zahl der Fensterfelder"""
    ort = R[:, :, :2].mean((0, 1))
    ort = float(ort[0]), float(ort[1])
    F = felder(W)
    pr = np.array([o + d * (s[0] + s[1]) / 2 + np.array([d[1], -d[0]]) * .6 for o, d, st in F for s in st if s[1] - s[0] > 2] or [ort])
    zg = boden(pr)
    zg = float(np.nanmedian(zg)) if np.isfinite(zg).any() else float(W[:, :, 2].min())
    a = np.abs(np.cross(R[:, 1] - R[:, 0], R[:, 2] - R[:, 0])[:, 2]) / 2
    zd = float(np.average(R[:, :, 2].mean(1), weights=a + 1e-9))
    basis = zd - .35 - max(1, round((zd - .35 - zg) / gh)) * gh
    ebenen = [basis + i * gh for i in range(-6, 12)]
    zahl, ein = 0, []
    for o, d, st in F:
        nrm = np.array([d[1], -d[0]])
        for u0, u1, l0, l1, h0, h1 in st:
            L = u1 - u0
            w = Wand(m, (float(o[0] + d[0] * u0), float(o[1] + d[1] * u0)), (float(d[0]), float(d[1])), ort)
            us = np.linspace(0, L, max(2, int(L / 3) + 2))
            gz = boden(np.array([o + d * (u0 + u) + nrm * .35 for u in us]))
            unten = min(l0, l1)
            gz = np.where(np.isfinite(gz), gz, unten)
            auf_boden = unten < np.max(gz) + 1.0
            zu = min(unten, float(gz.min())) - .6 if auf_boden else unten - .05
            mitte = o + d * (u0 + L / 2)
            stil = klinikstil(mitte) if art == "klinik" else art

            def frei(u, f):
                return dach(o + d * (u0 + u) + nrm * 1.4)[0] < f + 1.5
            zahl += wandfeld(w, stil, L, zu, h0, h1, ebenen, gz, us, auf_boden, frei, gh)
            kante(w, L, h0, h1, STIL[stil][0], steil=.2 if name in GIEBEL else .12)
            if auf_boden:
                w.tafel("cp_beton", 0, L, zu, max(zu + 1, min(h0, h1, zu + 9)), ebene="kollision")
                for a_, b_, za, zb in zip(us[:-1], us[1:], gz[:-1], gz[1:]):
                    if min(h0, h1) > max(za, zb) + 1:
                        w.tafel("cp_beton", a_, b_, min(za, zb) - .5, za + .3, .04, z1b=zb + .3)
                if L > 6 and min(h0, h1) > gz.max() + 3 and np.ptp(gz) < 1.2 and dach(mitte + nrm * 3)[0] < 0:
                    ein.append((WEG.distance(shapely.Point(mitte + nrm)) - .08 * min(L, 30), w, L, us, gz, stil))
    if ein:
        eingang(*min(ein, key=lambda q: q[0])[1:])
    fl = STIL["band_weiss" if art == "klinik" else art][5]
    e = shapely.get_coordinates(shapely.minimum_rotated_rectangle(shapely.MultiPoint(R[:, :, :2].reshape(-1, 2))))
    e = max((e[1] - e[0], e[2] - e[1]), key=lambda q: np.hypot(*q))
    e = e / np.hypot(*e)
    k = {"solar": 6.0, "gruen": 9.0, "membran": 8.0}.get(fl, 5.0)
    flaeche(m, "cp_" + fl, R, ort, k, dreh=e)
    if art not in ("parkhaus", "holz"):
        dachgeraete(m, R, ort, e, _streu(*ort))
    return zahl


def eingang(w, L, us, gz, stil):
    """Verglaster Eingang mit Vordach, Mitte der Wand"""
    if STIL[stil][3] == "dunkel":
        for u in ((L / 2,) if L < 30 else (L / 2 - 4, L / 2 + 4)):
            g = float(np.interp(u, us, gz))
            w.tafel("cp_dunkel", u - 2.6, u + 2.6, g, g + 2.4, .03, uv=(0, 1, 0, 1))
            w.kasten("cp_weiss", u - 2.9, u + 2.9, 0, .25, g + 2.4, g + 2.75)
        return
    if stil in ("halle", "werk"):
        n = max(1, min(4, int(L // 14)))
        for i in range(n):
            u = L * (i + .5) / n
            g = float(np.interp(u, us, gz))
            w.tafel("cp_tor", u - 2.1, u + 2.1, g, g + 3.6, .05, uv=(0, 1, 0, 1))
        return
    u = L / 2
    g = float(np.interp(u, us, gz))
    b = min(2.4, L / 2 - .6)
    w.tafel("cp_glas", u - b, u + b, g + .03, g + 2.6, .04, uv=(0, b / 3, .28, 1))
    w.kasten("cp_weiss", u - b - .7, u + b + .7, 0, 2.6, g + 2.75, g + 3.0)
    for x in (u - b - .5, u + b + .5):
        w.kasten("cp_metall", x - .06, x + .06, 2.3, 2.42, g - .3, g + 2.75, unten=False)
    w.kasten("cp_beton", u - b - .7, u + b + .7, 0, 2.6, g - .6, g + .05, unten=False)


def dachgeraete(m, R, ort, d, nr):
    """Technikaufbauten, Lüfter und Lichtkuppeln auf den waagerechten Dachflächen"""
    r = np.random.default_rng(nr)
    s = np.array([d[1], -d[0]])
    for z in np.unique(np.round(R[:, :, 2].mean(1), 1)):
        f = shapely.union_all([shapely.Polygon(t[:, :2]).buffer(.01) for t in R if abs(t[:, 2].mean() - z) < .06 and np.ptp(t[:, 2]) < .3])
        g = f.buffer(-3.2)
        if g.is_empty:
            continue
        g = max(shapely.get_parts(g), key=lambda q: q.area)
        if g.area < 30:
            continue
        p = []
        x0, y0, x1, y1 = g.bounds
        for q in r.uniform((x0, y0), (x1, y1), (90, 2)):
            if len(p) >= min(9, 2 + g.area / 120) or not g.contains(shapely.Point(q)) or any(np.hypot(*(q - x[0])) < 6 for x in p):
                continue
            a, b, h, mat = ((3.4, 2.0, 2.3, "cp_blech") if not p and g.area > 150 else (1.5, .9, 1.3, "cp_metall") if len(p) % 3 == 1 else (.7, .7, .35, "cp_glasdach"))
            p.append((q, a, b, h, mat))
        for c, a, b, h, mat in p:
            o = c - d * a + s * b
            w = Wand(m, (float(o[0]), float(o[1])), (float(d[0]), float(d[1])), ort)
            w.kasten(mat, 0, 2 * a, -2 * b, 0, z - .1, z + h, unten=False, hinten=True)
            if h > 2:
                w.ebene = "fern"
                w.kasten(mat, 0, 2 * a, -2 * b, 0, z - .1, z + h, unten=False, hinten=True)


# ---------------------------------------------------------------- Altbau der Klinik
def altbau(m, W, R, gh, boden, dach):
    """Drei Geschosse Putz mit Bandrustika im Erdgeschoss, Fenster mit Läden, Gesims, Walmdach mit Gauben"""
    ort = R[:, :, :2].mean((0, 1))
    ort = float(ort[0]), float(ort[1])
    trauf = float(np.percentile(R[:, :, 2].min(1), 15))
    F = felder(W)
    zahl = 0
    zg = float(np.nanmedian(boden(np.array([o + d * (s[0] + s[1]) / 2 + np.array([d[1], -d[0]]) for o, d, st in F for s in st if s[1] - s[0] > 4]))))
    n = max(2, round((trauf - .5 - zg) / gh))
    gh = (trauf - .5 - zg) / n
    ebenen = [zg + i * gh for i in range(-2, n)]
    for o, d, st in F:
        nrm = np.array([d[1], -d[0]])
        for u0, u1, l0, l1, h0, h1 in st:
            L = u1 - u0
            w = Wand(m, (float(o[0] + d[0] * u0), float(o[1] + d[1] * u0)), (float(d[0]), float(d[1])), ort)
            us = np.linspace(0, L, max(2, int(L / 3) + 2))
            gz = boden(np.array([o + d * (u0 + u) + nrm * .35 for u in us]))
            unten = min(l0, l1)
            gz = np.where(np.isfinite(gz), gz, unten)
            auf_boden = unten < gz.max() + 1
            zu = min(unten, float(gz.min())) - .6 if auf_boden else unten - .05
            oben = min(h0, h1)
            k = int(max(0, (L - .8) // 2.75))
            tk = (L - .6) / k if k else 0
            oe = []
            for i in range(k):
                u = .3 + tk * (i + .5)
                g = float(np.interp(u, us, gz)) if auf_boden else unten
                zd = dach(o + d * (u0 + u) + nrm * 1.4)[0]
                for f in ebenen:
                    za, zb = f + .85, f + 2.75
                    if za < g + .2 or zb > oben - .45 or zd > f + 1.5:
                        continue
                    oe.append((u - .58, u + .58, za, zb, u))
            grenze = zg + gh - .1
            zahl += len(oe)
            for mat, lo, hi in (("cp_rustika", zu, min(grenze, oben)), ("cp_rosa", min(grenze, oben), oben)):
                lochwand(w, mat, L, lo, hi, [q for q in oe if q[2] < hi and q[3] > lo])
                w.tafel(mat, 0, L, lo, hi, ebene="fern")
            if abs(h1 - h0) > .01:
                for e in ("nah", "fern"):
                    w.tafel("cp_rosa", 0, L, oben, h0, z0b=oben, z1b=h1, ebene=e)
            for a, b, za, zb, u in oe:
                mat = fenstermat("band", *w.P(u, za))
                dunkel = mat == "cp_band"
                w.tafel("cp_altfenster" if dunkel else mat, a, b, za, zb, -.18, uv=(0, 1, 0, 1) if dunkel else (0, .25, 0, 1))
                w.tafel("cp_altfenster", a, b, za, zb, .02, uv=(0, 1, 0, 1), ebene="fern")
                for x, r in ((a, 1), (b, -1)):
                    w.seite("cp_rosa", x, -.18, 0, za, zb, r)
                w.platte("cp_rosa", a, b, -.18, 0, zb, -1)
                w.kasten("cp_beton", a - .1, b + .1, 0, .1, za - .14, za)
                if tk > 2.45:
                    for x in (a - .62, b + .04):
                        w.tafel("cp_laden", x, x + .58, za, zb, .05, uv=(0, 1, 0, 1))
                        w.tafel("cp_laden", x, x + .58, za, zb, .03, uv=(0, 1, 0, 1), ebene="fern")
            if auf_boden:
                w.tafel("cp_beton", 0, L, zu, max(zu + 1, min(oben, zu + 9)), ebene="kollision")
                for a_, b_, za, zb in zip(us[:-1], us[1:], gz[:-1], gz[1:]):
                    w.tafel("cp_sandstein", a_, b_, min(za, zb) - .5, za + .5, .06, z1b=zb + .5)
            if oben > trauf - 1.5 and L > .5:           # Gurt und Traufgesims
                w.kasten("cp_beton", 0, L, 0, .1, grenze - .08, grenze + .12)
                w.kasten("cp_beton", -.3, L + .3, 0, .45, oben - .32, oben - .02)
                w.kasten("cp_metall", -.45, L + .45, .4, .58, oben - .06, oben + .08)
    for t in R:                                         # Ziegel laufen mit dem Gefälle
        n = np.cross(t[1] - t[0], t[2] - t[0])
        n = n if n[2] > 0 else -n
        l = np.linalg.norm(n)
        if l < 1e-4:
            continue
        n = n / l
        g = np.hypot(n[0], n[1])
        flach = g < .17
        q = (n[1] / g, -n[0] / g) if not flach else (1.0, 0.0)
        flaeche(m, "cp_kies" if flach else "cp_ziegel", [t], ort, 3.0, dreh=q)
    return zahl + gauben(m, R, ort)


def lochwand(w, mat, L, lo, hi, oe):
    """Wand mit rechteckigen Öffnungen als Streifen"""
    if hi - lo < .01:
        return
    zs = sorted({lo, hi, *(min(max(z, lo), hi) for q in oe for z in q[2:4])})
    for a, b in zip(zs[:-1], zs[1:]):
        if b - a < 1e-3:
            continue
        u = 0.0
        for q in sorted(q for q in oe if q[2] <= a + 1e-3 and q[3] >= b - 1e-3):
            w.tafel(mat, u, q[0], a, b)
            u = q[1]
        w.tafel(mat, u, L, a, b)


def gauben(m, R, ort):
    """Stehende Gauben mit Satteldach auf den großen Dachflächen"""
    gr = {}
    for t in R:
        n = np.cross(t[1] - t[0], t[2] - t[0])
        n = n if n[2] > 0 else -n
        n = n / max(np.linalg.norm(n), 1e-9)
        if np.hypot(n[0], n[1]) > .3:
            gr.setdefault((round(np.degrees(np.arctan2(n[1], n[0])) / 12), round(n[2] * 8)), []).append((t, n))
    zahl = 0
    for g in gr.values():
        n = np.mean([q[1] for q in g], 0)
        a = n[:2] / np.hypot(*n[:2])                    # nach außen
        d = np.array([-a[1], a[0]])
        for f in shapely.get_parts(shapely.union_all([shapely.Polygon(q[0][:, :2]).buffer(.03) for q in g])):
            if f.area < 45:
                continue
            c = shapely.get_coordinates(f)
            u, v = c @ d, c @ a
            v1 = v.max() - 2.0                          # Front 2 m hinter der Traufe
            s = shapely.LineString([a * v1 + d * (u.min() - 1), a * v1 + d * (u.max() + 1)]).intersection(f.buffer(-1.6))
            for s in shapely.get_parts(s):
                if s.length < 3:
                    continue
                for x in np.linspace(0, 1, max(1, int(s.length // 5.2)) + 2)[1:-1]:
                    p = np.array(s.interpolate(x, normalized=True).coords[0])
                    t, nn = min(g, key=lambda q: shapely.Polygon(q[0][:, :2]).distance(shapely.Point(p)))
                    z = t[0, 2] - ((p - t[0, :2]) @ nn[:2]) / nn[2]
                    fall = np.hypot(*nn[:2]) / nn[2]
                    tief = min(2.6, 2.0 / max(fall, .3))
                    o = p - d * .8
                    w = Wand(m, (float(o[0]), float(o[1])), (float(d[0]), float(d[1])), ort)
                    for e in ("nah", "fern"):
                        w.ebene = e
                        w.tafel("cp_rosa", 0, 1.6, z - .3, z + 1.75, 0)
                        w.tafel("cp_altfenster", .25, 1.35, z + .3, z + 1.65, .03, uv=(0, 1, 0, 1))
                        w.seite("cp_rosa", 0, -tief, 0, z - .3, z + 1.75, -1)
                        w.seite("cp_rosa", 1.6, -tief, 0, z - .3, z + 1.75, 1)
                        w.m.viereck(e, "cp_rosa", [w.P(0, z + 1.75, 0), w.P(1.6, z + 1.75, 0), w.P(.8, z + 2.45, 0)], [(0, 0), (.4, 0), (.2, -.2)], (w.n[0], w.n[1], 0.), ort)
                        for x0, x1, r in ((-.2, .8, -1), (.8, 1.8, 1)):
                            y0, y1 = (z + 1.6, z + 2.5) if r < 0 else (z + 2.5, z + 1.6)
                            nq = np.array([w.d[0] * r * .67, w.d[1] * r * .67, .74])
                            w.m.viereck(e, "cp_ziegel", [w.P(x0, y0, .2), w.P(x1, y1, .2), w.P(x1, y1, -tief - .9), w.P(x0, y0, -tief - .9)], [(0, 0), (0, .4), (1, .4), (1, 0)], tuple(map(float, nq)), ort)
                    zahl += 1
    return zahl


# ---------------------------------------------------------------- Sonderformen
def rundkreis(R):
    """Mitte und Halbmesser des Glaszylinders"""
    f = shapely.union_all([shapely.Polygon(t[:, :2]).buffer(.02) for t in R])
    c = np.array(shapely.minimum_bounding_circle(f).centroid.coords[0]) * .5 + np.array(f.centroid.coords[0]) * .5
    return tuple(map(float, c)), float(np.sqrt(f.area / np.pi)) - 1.7


def rundbau(m, R, boden):
    """Schulungszentrum: Glaszylinder, zwei gegeneinander versetzte Wendelbänder, weißer Dachring mit Glaskuppel"""
    f = shapely.union_all([shapely.Polygon(t[:, :2]).buffer(.02) for t in R])
    c = shapely.get_coordinates(shapely.minimum_bounding_circle(f))
    ort = np.array(f.centroid.coords[0])
    c = np.array(shapely.minimum_bounding_circle(f).centroid.coords[0]) * .5 + ort * .5
    r1 = float(np.sqrt(f.area / np.pi))                 # Außenkante der Bänder
    r0 = r1 - 1.7
    zo = float(np.percentile(R[:, :, 2], 60))
    n = 72
    th = np.linspace(0, 2 * np.pi, n + 1)
    ring = lambda r: np.c_[c[0] + r * np.cos(th), c[1] + r * np.sin(th)]
    gz = boden(ring(r1 + .5))
    zu = float(np.nanmin(gz))
    gz = np.where(np.isfinite(gz), gz, zu)
    ort = float(c[0]), float(c[1])
    gh = (zo - zu) / 6
    A, B = ring(r0), ring(r1)
    for i in range(n):                                  # gegen den Uhrzeigersinn: außen gesehen nach rechts
        for e, r in (("nah", A), ("fern", A)):
            L = float(np.hypot(*(r[i + 1] - r[i])))
            d = (r[i + 1] - r[i]) / L
            w = Wand(m, tuple(map(float, r[i])), tuple(map(float, d)), ort, e)
            for k in range(6):
                w.tafel("cp_glas", 0, L, zu + k * gh - (.8 if k == 0 else 0), zu + (k + 1) * gh, uv=(i % 4 / 4, i % 4 / 4 + .25, 0, 1))
        L = float(np.hypot(*(B[i + 1] - B[i])))
        d = (B[i + 1] - B[i]) / L
        w = Wand(m, tuple(map(float, B[i])), tuple(map(float, d)), ort)
        # Wendel: je Umlauf zwei Geschosse, zweimal versetzt -> überall ein Band je Geschoss
        for k in range(-2, 7):
            za, zb = (zu + (k + 2 * th[j] / (2 * np.pi)) * gh for j in (i, i + 1))
            if za < gz[i] + 1.9 or zb > zo - .3:
                continue
            for e in ("nah", "fern"):
                w.tafel("cp_weiss", 0, L, za - .3, za + 1.05, z0b=zb - .3, z1b=zb + 1.05, ebene=e)
                a0, a1 = (*map(float, A[i]), za), (*map(float, A[i + 1]), zb)
                b0, b1 = (*map(float, B[i]), za), (*map(float, B[i + 1]), zb)
                uv = [(0, 0), (1, 0), (1, .5), (0, .5)]
                m.viereck(e, "cp_beton", [b0, b1, a1, a0], uv, (0., 0., 1.), ort)
                m.viereck(e, "cp_beton", [(*a0[:2], za - .3), (*a1[:2], zb - .3), (*b1[:2], zb - .3), (*b0[:2], za - .3)], uv, (0., 0., -1.), ort)
            q = [w.P(L, zb, -.12), w.P(0, za, -.12), w.P(0, za + 1.05, -.12), w.P(L, zb + 1.05, -.12)]
            m.viereck("nah", "cp_weiss", q, [(0, 0), (.4, 0), (.4, -.25), (0, -.25)], (-w.n[0], -w.n[1], 0.), ort)
            w.platte("cp_metall", 0, L, -.14, .02, max(za, zb) + 1.05, 1)
        if i % 6 == 0:                                  # Stützen
            w.kasten("cp_beton", -.18, .18, -.6, -.24, float(gz[i]) - .5, zo - .4, unten=False)
        w.tafel("cp_beton", 0, L, zu - .8, zu + 8, -1.6, ebene="kollision")
        for e in ("nah", "fern"):                       # Dachring
            w.tafel("cp_weiss", 0, L, zo - .5, zo + .6, ebene=e)
            w.platte("cp_weiss", 0, L, -1.75, 0, zo - .5, -1)
    Z = [(r1, zo + .6, "cp_weiss"), (r1 - 3.2, zo + .6, "cp_weiss"), (r1 - 3.2, zo + .1, "cp_dunkeldach"), (r1 - 5.5, zo + .1, "cp_dunkeldach"),
         (r1 - 5.5, zo + 1.6, "cp_weiss"), (9.6, zo + 2.1, "cp_weiss"), (9.4, zo + 2.4, "cp_glasdach"), (6.6, zo + 3.7, "cp_glasdach"), (3.4, zo + 4.5, "cp_glasdach"), (.05, zo + 4.8, "cp_glasdach")]
    for (ra, za, _), (rb, zb, mat) in zip(Z[:-1], Z[1:]):
        P, Q = ring(ra), ring(rb)
        s = np.hypot(ra - rb, zb - za)
        for i in range(n):
            t = (th[i] + th[i + 1]) / 2
            nr = (float(np.cos(t) * (zb - za) / s), float(np.sin(t) * (zb - za) / s), float((ra - rb) / s))
            for e in ("nah", "fern"):
                m.viereck(e, mat, [(*map(float, P[i]), za), (*map(float, P[i + 1]), za), (*map(float, Q[i + 1]), zb), (*map(float, Q[i]), zb)],
                          [(i / 6, ra / 4), ((i + 1) / 6, ra / 4), ((i + 1) / 6, rb / 4), (i / 6, rb / 4)], nr, ort)
    return dict(mitte=ort, r=round(r1, 1), von=round(zu, 1), bis=round(zo, 1))


def verbinder(m, rund, boden):
    """Weißer Gang vom Schulungszentrum zum Nachbarhaus im Nordwesten"""
    p = [(478880.4, 5470232.6), (478888.0, 5470238.0), (478896.5, 5470224.0), (478888.6, 5470219.0)]
    q = shapely.Polygon(p)
    W, R = koerper(q, float(np.nanmin(boden(np.array(p)))) - .3, 297.6)
    return W, R


def terrasse(m, poly, wuerfel, boden, z=302.1):
    """Dachterrasse des Bildgebungszentrums: Platten, Brüstung, Stützwand mit Fensterband zum Tal"""
    return koerper(poly.difference(wuerfel.buffer(.02)).buffer(-.05).buffer(.05), float(np.nanmin(boden(shapely.get_coordinates(poly)))) - .4, z)


def bogen(m, boden, weg_z):
    """Steinerne Bogenbrücke über den Johannes-Hoops-Weg"""
    a, b = map(np.array, STEG)
    L = float(np.hypot(*(b - a)))
    d = (b - a) / L
    ort = tuple(map(float, (a + b) / 2))
    br = 1.7
    zdeck = weg_z + 7.3
    # Bogen: von u0 bis u1, Kämpfer 1,2 m über der Straße, lichte Scheitelhöhe 5,9 m
    u0, u1 = 1.2, min(L - 5.0, 17.5)
    kz, sz = weg_z + 1.2, weg_z + 5.9
    n = 24
    u = np.linspace(u0, u1, n + 1)
    z = kz + (sz - kz) * np.sqrt(np.clip(1 - ((u - (u0 + u1) / 2) / ((u1 - u0) / 2)) ** 2, 0, 1))
    for s, o, dd in ((1, a, d), (-1, b, -d)):
        nn = np.array([dd[1], -dd[0]])
        p = o + nn * br
        w = Wand(m, tuple(map(float, p)), tuple(map(float, dd)), ort)
        U = lambda x: x if s > 0 else L - x
        for e in ("nah", "fern"):
            for i in range(n):
                i0, i1 = (i, i + 1) if s > 0 else (i + 1, i)
                w.tafel("cp_sandputz", U(u[i0]), U(u[i1]), z[i0], zdeck, z0b=z[i1], z1b=zdeck, ebene=e)
            for x0, x1 in ((0, u0), (u1, L)):
                x0, x1 = sorted((U(x0), U(x1)))
                w.tafel("cp_sandputz", x0, x1, weg_z - 1.5, zdeck, ebene=e)
            w.tafel("cp_sandputz", 0, L, zdeck, zdeck + 1.0, .08, ebene=e)
            w.platte("cp_beton", 0, L, -.27, .1, zdeck + 1.0, 1)
            w.platte("cp_beton", 0, L, 0, .08, zdeck, -1)
        q = [w.P(L, zdeck, -.25), w.P(0, zdeck, -.25), w.P(0, zdeck + 1, -.25), w.P(L, zdeck + 1, -.25)]
        m.viereck("nah", "cp_sandputz", q, [(L / 4, 0), (0, 0), (0, -.25), (L / 4, -.25)], (-w.n[0], -w.n[1], 0.), ort)
        for x0, x1 in ((0, u0), (u1, L)):
            x0, x1 = sorted((U(x0), U(x1)))
            w.tafel("cp_beton", x0, x1, weg_z - 1.5, zdeck, ebene="kollision")
    w = Wand(m, tuple(map(float, a)), tuple(map(float, d)), ort)
    for e in ("nah", "fern"):
        w.ebene = e
        w.platte("cp_beton", 0, L, -br, br, zdeck, 1)
        for i in range(n):                              # Untersicht
            p = [w.P(u[i], z[i], br), w.P(u[i], z[i], -br), w.P(u[i + 1], z[i + 1], -br), w.P(u[i + 1], z[i + 1], br)]
            du, dz = u[i + 1] - u[i], z[i + 1] - z[i]
            l = np.hypot(du, dz)
            m.viereck(e, "cp_sandputz", p[::-1], [(0, i / 6), (.85, i / 6), (.85, (i + 1) / 6), (0, (i + 1) / 6)][::-1], (float(d[0] * dz / l), float(d[1] * dz / l), float(-du / l)), ort)
        for x, r in ((u0, 1), (u1, -1)):
            w.seite("cp_sandputz", x, -br, br, weg_z - 1.5, kz, r)
    w.seite("cp_beton", u0, -br, br, weg_z - 1.5, kz + 2, 1)
    for x, r in ((u0, 1), (u1, -1)):
        w.ebene = "kollision"
        w.seite("cp_beton", x, -br, br, weg_z - 1.5, kz + 2.5, r)
    return dict(lichte_hoehe=round(sz - weg_z, 1), weite=round(u1 - u0, 1), breite=2 * br)


def parkdeck(m, poly, boden, zd=302.0):
    """Befahrbares Oberdeck: im Süden Rampe vom Ende der Zufahrt, sonst waagerecht. Schlanke Stützen, Brüstung, Stellplätze"""
    x0, y0, x1, y1 = poly.bounds
    ort = tuple(map(float, poly.centroid.coords[0]))
    za = boden(np.array([(478937.3 + i, y0 - j) for i in (-1, 0, 1) for j in (.4, .8, 1.2)]))      # Ende der Zufahrt
    za = float(np.nanmedian(za)) + .02
    rampe = 18.0
    hoehe = lambda y: za + (zd - za) * _weich(np.clip((np.asarray(y, float) - y0) / rampe, 0, 1))
    hang = boeschung(m, poly, boden, hoehe, y0, rampe, ort)
    platte = poly.difference(hang.buffer(-.3))
    # Streifen quer zur Fahrtrichtung, damit Rampe und Deck einer Fläche folgen
    ys = np.r_[np.arange(y0, y0 + rampe, 1.0), np.arange(y0 + rampe, y1, 6.0), y1]
    fl = 0
    for a, b in zip(ys[:-1], ys[1:]):
        g = platte.intersection(shapely.box(x0 - 1, a, x1 + 1, b))
        if a < y0 + 2.5:                                # Einfahrt: quer unterteilt, damit sie der Straße folgt
            g = shapely.GeometryCollection([g.intersection(shapely.box(x, a, x + 1.5, b)) for x in np.arange(x0 - 1, x1 + 1, 1.5)])
        for t in [t for q in shapely.get_parts(g) if q.area > 1e-4 for t in shapely.get_parts(shapely.constrained_delaunay_triangles(q))]:
            c = shapely.get_coordinates(t)[:3]
            if (c[1] - c[0])[0] * (c[2] - c[0])[1] - (c[1] - c[0])[1] * (c[2] - c[0])[0] < 0:
                c = c[::-1]
            z = hoehe(c[:, 1])
            if c[:, 1].min() < y0 + 2.9:
                s, k = np.clip((c[:, 1] - y0) / 3, 0, 1), boden(c)
                k = np.where(np.isfinite(k) & (np.abs(k - z) < .5), k + .02, z)
                z = k * (1 - s) + z * s
            p = [(float(q[0]), float(q[1]), float(h)) for q, h in zip(c, z)]
            uv = [((q[0] - ort[0]) / 4, (q[1] - ort[1]) / 4) for q in c]
            for e in ("nah", "fern", "fahrbahn"):
                m.viereck(e, "cp_deck", p, uv, (0., 0., 1.), ort)
            u = [(q[0], q[1], q[2] - .45) for q in p][::-1]
            m.viereck("nah", "cp_beton", u, uv[::-1], (0., 0., -1.), ort)
            fl += t.area
    rand = shapely.get_coordinates(shapely.orient_polygons(poly).exterior)
    for a, b in zip(rand[:-1], rand[1:]):
        L = float(np.hypot(*(b - a)))
        if L < .3:
            continue
        d = (b - a) / L
        if max(a[1], b[1]) < y0 + 1:                    # Einfahrt
            continue
        n = max(1, int(L / 4))
        for i in range(n):
            p, q = a + d * L * i / n, a + d * L * (i + 1) / n
            if hang.intersects(shapely.Point((p + q) / 2).buffer(.6)):          # hier schließt die Böschung an
                continue
            w = Wand(m, tuple(map(float, p)), tuple(map(float, d)), ort)
            l, h0, h1 = L / n, float(hoehe(p[1])), float(hoehe(q[1]))
            for e in ("nah", "fern"):
                w.tafel("cp_beton", 0, l, h0 - .45, h0 + .25, z0b=h1 - .45, z1b=h1 + .25, ebene=e)
            w.tafel("cp_gelaender", 0, l, h0 + .25, h0 + 1.1, -.03, uv=(0, l / 2, 0, 1), z0b=h1 + .25, z1b=h1 + 1.1)
            r = [w.P(l, h1 + .25, -.05), w.P(0, h0 + .25, -.05), w.P(0, h0 + 1.1, -.05), w.P(l, h1 + 1.1, -.05)]
            m.viereck("nah", "cp_gelaender", r, [(l / 2, 1), (0, 1), (0, 0), (l / 2, 0)], (-w.n[0], -w.n[1], 0.), ort)
            r = [w.P(l, h1, -.2), w.P(0, h0, -.2), w.P(0, h0 + .25, -.2), w.P(l, h1 + .25, -.2)]
            m.viereck("nah", "cp_beton", r, [(l / 4, 0), (0, 0), (0, -.06), (l / 4, -.06)], (-w.n[0], -w.n[1], 0.), ort)
            w.platte("cp_beton", 0, l, -.2, 0, max(h0, h1) + .25, 1)
            for z in (1, -1):
                k = [w.P(0, h0 - .4, -.1), w.P(l, h1 - .4, -.1), w.P(l, h1 + 1.1, -.1), w.P(0, h0 + 1.1, -.1)]
                m.viereck("kollision", "cp_beton", k if z > 0 else k[::-1], [(0, 0)] * 4, (w.n[0] * z, w.n[1] * z, 0.), ort)
            g = float(np.nan_to_num(boden(np.array([p + [d[1], -d[0]]]))[0], nan=h0 - 3))
            if h0 - .45 - g > .8:
                w.kasten("cp_metall", -.1, .1, -.7, -.5, g - .5, h0 - .4, unten=False)
    # Stellplatzlinien beiderseits der Gasse
    k = 0
    for x in (-1, 1):
        for y in np.arange(y0 + rampe + 3, y1 - 6, 2.5):
            s = shapely.LineString([(x0 - 5, y), (x1 + 5, y)]).intersection(poly.buffer(-.4))
            if s.is_empty:
                continue
            q = shapely.get_coordinates(s)
            a, b = q[:, 0].min(), q[:, 0].max()
            u0, u1 = (a, a + 4.8) if x < 0 else (b - 4.8, b)
            if b - a < 15:
                continue
            for e in ("nah",):
                m.viereck(e, "cp_linie", [(u0, y, zd + .012), (u1, y, zd + .012), (u1, y + .12, zd + .012), (u0, y + .12, zd + .012)], [(0, 0), (1, 0), (1, 1), (0, 1)], (0., 0., 1.), ort)
            k += 1
    return dict(flaeche=round(fl), rampe_von=round(za, 2), bis=zd, linien=k)


def boeschung(m, poly, boden, hoehe, y0, rampe, ort, s=.5):
    """Wo der Hang höher liegt als die Rampe: niedrige Stützmauer an der Schnittlinie, dahinter begrünter Hang -> Fläche"""
    x0, _, x1, _ = poly.bounds
    X, Y = np.meshgrid(np.arange(x0, x1 + 8, s), np.arange(y0 - 1, y0 + rampe + 14, s))
    p = np.c_[X.ravel(), Y.ravel()]
    d = boden(p) - hoehe(p[:, 1])
    k = d > -.08
    f = shapely.union_all(shapely.box(*(p[k] - s / 2).T, *(p[k] + s / 2).T))
    f = shapely.make_valid(f.buffer(.8).buffer(-1.6).buffer(.8).simplify(.35))
    innen = [g for g in shapely.get_parts(f) if g.geom_type == "Polygon" and g.intersection(poly).area > 4]
    if not innen:
        return shapely.Polygon()
    f = shapely.union_all(innen).buffer(.35, join_style="mitre")
    # grüner Überzug, folgt dem Gelände, auch 3 m über den Rand des Decks hinaus
    def neigung(q, h=.6):
        g = [np.nan_to_num(boden(q + [a, b])) for a, b in ((-h, 0), (h, 0), (0, -h), (0, h))]
        n = np.c_[g[0] - g[1], g[2] - g[3], np.full(len(q), 2 * h)]
        n[np.abs(n[:, :2]).max(1) > 2 * h] = 0, 0, 1    # Rand des Geländes
        return n / np.linalg.norm(n, axis=1)[:, None]
    zone = f.intersection(poly.buffer(4.0)).intersection(shapely.box(x0, y0 + 1.5, x1 + 9, y0 + rampe + 14))
    for a in np.arange(np.floor(zone.bounds[0]), zone.bounds[2], .5):
        for b in np.arange(np.floor(zone.bounds[1]), zone.bounds[3], .5):
            g = zone.intersection(shapely.box(a, b, a + .5, b + .5))
            for t in shapely.get_parts(shapely.constrained_delaunay_triangles(g)) if g.area > .01 else ():
                c = shapely.get_coordinates(t)[:3]
                if (c[1] - c[0])[0] * (c[2] - c[0])[1] - (c[1] - c[0])[1] * (c[2] - c[0])[0] < 0:
                    c = c[::-1]
                z = boden(c)
                if np.isfinite(z).all():
                    nr = neigung(c)
                    for e in ("nah", "fern"):
                        dreieck(m, e, "cp_hang", [(float(q[0]), float(q[1]), float(h) + .1) for q, h in zip(c, z)], [((q[0] - ort[0]) / 9, (q[1] - ort[1]) / 9) for q in c], nr, ort)
    # Mauer entlang der Linie im Deck, Vorderseite zur Fahrbahn
    linie = shapely.line_merge(shapely.orient_polygons(f).boundary.intersection(poly.buffer(-.15)))
    laenge = 0
    for g in shapely.get_parts(linie):
        if g.geom_type != "LineString" or g.length < 1:
            continue
        n = max(1, round(g.length / 1.5))
        q = shapely.get_coordinates(shapely.line_interpolate_point(g, np.linspace(0, g.length, n + 1)))
        z = np.fmax(np.nan_to_num(boden(q), nan=-1e9), hoehe(q[:, 1])) + .35
        for a, b, h0, h1 in zip(q[:-1], q[1:], z[:-1], z[1:]):
            l = float(np.hypot(*(b - a)))
            v = (b - a) / l
            v = v if f.contains(shapely.Point((a + b) / 2 + [-v[1] * .3, v[0] * .3])) else None       # Hang liegt links, die Wand zeigt nach rechts
            if v is None:
                a, b, h0, h1, v = b, a, h1, h0, (a - b) / l
            w = Wand(m, tuple(map(float, a)), tuple(map(float, v)), ort)
            u0, u1 = float(hoehe(a[1])) - .4, float(hoehe(b[1])) - .4
            for e in ("nah", "fern", "kollision"):
                w.tafel("cp_beton", 0, l, u0, float(h0), 0, z0b=u1, z1b=float(h1), ebene=e)
            m.viereck("nah", "cp_beton", [w.P(0, float(h0), 0), w.P(l, float(h1), 0), w.P(l, float(h1), -.25), w.P(0, float(h0), -.25)], [(0, 0), (l / 4, 0), (l / 4, .06), (0, .06)], (0., 0., 1.), ort)
            m.viereck("nah", "cp_beton", [w.P(l, u1, -.25), w.P(0, u0, -.25), w.P(0, float(h0), -.25), w.P(l, float(h1), -.25)], [(0, 0), (l / 4, 0), (l / 4, .3), (0, .3)], (-w.n[0], -w.n[1], 0.), ort)
            laenge += l
    print("Böschung am Parkdeck", round(zone.area), "m², Mauer", round(laenge, 1), "m, schmalste Durchfahrt",
          round(min(shapely.LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(poly.difference(f)).length for y in np.arange(y0 + 2, y0 + rampe + 10, 1.0)), 1), "m")
    return f


def dreieck(m, ebene, mat, p, uv, nr, ort):
    """Dreieck mit eigener Normale je Ecke"""
    m.viereck(ebene, mat, p, uv, (0., 0., 1.), ort)
    v = m._an(ebene, mat, *ort)[0]
    for i, n in zip((-3, -2, -1), nr):
        v[i] = (*v[i][:3], float(n[0]), float(n[2]), float(-n[1]), *v[i][6:])


# Terrasse vor dem Schulungszentrum: Außenkante des Platzes (campus/flaechen.wkb) und Höhen aus dem Oberflächenmodell.
# Das Geländemodell kennt sie nicht, dort läuft der Platz als Hügel vom Gebäude zur Straße hinab.
TERRASSE = [(478925.0, 5470227.8), (478932.4, 5470219.4), (478935.7, 5470213.1), (478937.4, 5470206.0), (478937.1, 5470200.7), (478936.2, 5470195.9)]
TERRASSE_Z, TERRASSE_BRUESTUNG = 293.4, 293.95


def terrasse_flaeche(rund):
    """Grundriss zwischen Glaszylinder und Außenkante, dazu der innere Rand von Nord nach Süd; im Norden geht sie in den Platz über"""
    c, r0 = np.array(rund[0]), rund[1]
    aus = np.array(TERRASSE)
    w = np.unwrap([np.arctan2(*(q - c)[::-1]) for q in (aus[0], aus[-1])])
    innen = np.array([c + (r0 - .1) * np.array([np.cos(t), np.sin(t)]) for t in np.linspace(*w, 25)])
    return shapely.orient_polygons(shapely.Polygon([*aus, *innen[::-1]])), innen


def terrasse_rund(m, boden, f, innen, ort):
    """Ebene, befahrbare Platte mit Stützmauer und Brüstung"""
    zt, x0, y0, x1, y1 = TERRASSE_Z, *f.bounds
    rand = np.array(TERRASSE)
    naht = shapely.LineString([rand[0], innen[0]])
    fl = 0
    for a in np.arange(np.floor(x0), x1, 1.):
        for b in np.arange(np.floor(y0), y1, 1.):
            g = f.intersection(shapely.box(a, b, a + 1, b + 1))
            for t in shapely.get_parts(shapely.constrained_delaunay_triangles(g)) if g.area > 1e-3 else ():
                c = shapely.get_coordinates(t)[:3]
                if (c[1] - c[0])[0] * (c[2] - c[0])[1] - (c[1] - c[0])[1] * (c[2] - c[0])[0] < 0:
                    c = c[::-1]
                k = np.clip(shapely.distance(naht, shapely.points(c)) / 1.5, 0, 1)          # an der Naht auf den Platz auslaufen
                h = np.nan_to_num(boden(c), nan=zt) + .02
                z = np.where(h > zt - .5, h, zt) * (1 - k) + zt * k
                p = [(float(q[0]), float(q[1]), float(i)) for q, i in zip(c, z)]
                for e in ("nah", "fern", "fahrbahn"):
                    m.viereck(e, "cp_deck", p, [((q[0] - ort[0]) / 4, (q[1] - ort[1]) / 4) for q in c], (0., 0., 1.), ort)
                fl += t.area
    tief = 0.
    ring = [innen[-1], *rand[::-1]]                          # gegen den Uhrzeigersinn, außen liegt rechts
    for a, b in zip(ring[:-1], ring[1:]):
        a, b = np.array(a), np.array(b)
        L = float(np.hypot(*(b - a)))
        d = (b - a) / L
        n = max(1, round(L / 1.5))
        for i in range(n):
            p = a + d * L * i / n
            w = Wand(m, tuple(map(float, p)), tuple(map(float, d)), ort)
            l = L / n
            g = np.fmin(np.nan_to_num(boden(np.array([p + [d[1] * .1, -d[0] * .1], p + d * l + [d[1] * .1, -d[0] * .1]])), nan=289.5), zt)
            tief = max(tief, zt - g.min())
            u0, u1, zb = float(g[0]) - .6, float(g[1]) - .6, TERRASSE_BRUESTUNG
            for e in ("nah", "fern", "kollision"):
                w.tafel("cp_mauer" if e != "kollision" else "cp_beton", 0, l, u0, zb, z0b=u1, z1b=zb, ebene=e)
            for e in ("nah", "kollision"):
                q = [w.P(l, zt - .3, -.3), w.P(0, zt - .3, -.3), w.P(0, zb, -.3), w.P(l, zb, -.3)]
                m.viereck(e, "cp_mauer" if e != "kollision" else "cp_beton", q, [(l / 4, 0), (0, 0), (0, -.22), (l / 4, -.22)], (-w.n[0], -w.n[1], 0.), ort)
            for e in ("nah", "fern"):
                w.ebene = e
                w.platte("cp_mauer", 0, l, -.3, 0, zb, 1)
            if (i, tuple(b)) == (n - 1, tuple(ring[-1])):
                w.ebene = "nah"
                w.seite("cp_mauer", l, -.3, 0, zt - .3, zb, 1)
    return dict(flaeche=round(fl), hoehe=zt, mauer_bis=round(float(tief), 1))


def _weich(t):
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- Texturen
def _glasflaeche(H, B, hell=1.0):
    yy, xx = np.mgrid[0:H, 0:B]
    g = (yy / H)[..., None]
    a = np.array([104, 126, 146]) * (1 - g) + np.array([38, 46, 54]) * g
    return a * hell * (1 + .14 * (((xx * .9 + yy * .6) % 190) < 60))[..., None]


def _rahmen(a, xs, ys, b, f):
    H, B = a.shape[:2]
    for x in xs:
        q = int(np.clip(x - b // 2, 0, B - b))
        a[:, q:q + b] = f
        a[:, min(q + b, B - 2):min(q + b, B - 2) + 2] *= .7
    for y in ys:
        q = int(np.clip(y - b // 2, 0, H - b))
        a[q:q + b] = f
        a[min(q + b, H - 3):min(q + b, H - 3) + 3] *= .6
    return a


def _fertig(a, seed=1, s=1.6):
    from PIL import Image
    return Image.fromarray(np.clip(a + np.random.default_rng(seed).normal(0, s, (*a.shape[:2], 1)), 0, 255).astype(np.uint8))


def tex_band():
    """Fensterband 5 m: vier Flügel, ein Sonnenschutz halb herab, ein Vorhang"""
    a = _glasflaeche(256, 1024)
    a[:, 256:512] *= .82
    a[:104, 512:768] = 188
    a[:104:9, 512:768] = 150
    a[:, 800:850] = np.array([176, 172, 160]) * (.86 + .14 * np.sin(np.arange(50) * .7))[None, :, None]
    return _fertig(_rahmen(a, (0, 256, 512, 768, 1024), (0, 256), 12, (88, 92, 96)), 41)


def tex_glas():
    """Glasfassade 6 x 3,5 m mit Brüstungsfeld und Pfosten alle 1,5 m"""
    a = _glasflaeche(512, 1024)
    a[:, 256:512] *= .88
    a[400:] = a[400:] * .4 + np.array([92, 104, 112]) * .6
    return _fertig(_rahmen(a, (0, 256, 512, 768, 1024), (0, 120, 398, 512), 12, (170, 173, 174)), 42)


def tex_altfenster():
    a = _glasflaeche(512, 256, .9)
    a[170:, 20:70] = a[170:, 186:236] = np.array([198, 194, 184])
    a = _rahmen(a, (0, 128, 256), (0, 160, 336, 512), 20, (226, 224, 216))
    return _fertig(_rahmen(a, (64, 192), (), 8, (226, 224, 216)), 43)


def tex_laden():
    a = np.zeros((256, 64, 3)) + np.array([112, 122, 134])
    for y in range(12, 246, 9):
        a[y:y + 3] *= .62
    a[:, :6] = a[:, -6:] = a[122:134] = a[:8] = a[-8:] = np.array([124, 134, 146])
    return _fertig(a, 44)


def tex_rustika():
    """Putz mit waagerechten Fugen alle 50 cm (4 x 4 m)"""
    import campbell
    a = np.asarray(campbell.tex_putz((206, 172, 156), 512, 45), np.float32).copy()
    for y in range(0, 512, 64):
        a[y:y + 5] *= .68
        a[y + 5:y + 8] *= 1.08
    return _fertig(a, 45, .5)


def tex_blech(rgb=(176, 180, 182)):
    """Trapezblech, Sicken alle 25 cm (4 x 4 m)"""
    x = np.arange(512)
    p = (x % 32) / 32
    h = np.where(p < .4, 1.04, np.where(p < .5, .74, np.where(p < .9, .94, 1.1)))
    a = np.ones((512, 512, 1)) * h[None, :, None] * np.array(rgb)
    a[::256] *= .8
    return _fertig(a, 46)


def tex_lamelle():
    """Brüstung der Parkhäuser: helle Metalllamellen (4 x 4 m)"""
    x = np.arange(512)
    h = np.where(x % 16 < 10, 1.0, .52)
    return _fertig(np.ones((512, 512, 1)) * h[None, :, None] * np.array((196, 199, 198)), 47)


def tex_holz():
    """Ockerfarbene Fassadenplatten mit hellen Metallprofilen (4 x 4 m)"""
    r = np.random.default_rng(48)
    a = np.empty((512, 512, 3))
    for i in range(8):
        for j in range(3):
            a[i * 64:(i + 1) * 64, j * 171:(j + 1) * 171] = np.array((190, 138, 78)) * r.uniform(.93, 1.05)
    a *= (1 + .03 * np.sin(np.arange(512) * .9))[:, None, None]
    for y in range(0, 512, 64):
        a[y:y + 4] = (178, 172, 160)
    for x in range(0, 512, 171):
        a[:, x:x + 5] = (186, 182, 172)
    return _fertig(a, 48, 2)


def _rauschen(S, g, seed):
    r = np.random.default_rng(seed)
    f = np.fft.fft2(r.normal(0, 1, (S, S)))
    fy, fx = np.meshgrid(np.fft.fftfreq(S), np.fft.fftfreq(S), indexing="ij")
    w = np.real(np.fft.ifft2(f * np.exp(-((fx * g) ** 2 + (fy * g) ** 2))))
    return w / w.std()


def tex_gruen():
    """Extensiv begrüntes Dach (9 x 9 m)"""
    a = np.clip(.5 + .28 * _rauschen(512, 46, 49), 0, 1)[..., None]
    b = np.clip(.5 + .3 * _rauschen(512, 9, 50), 0, 1)[..., None]
    return _fertig((np.array((104, 112, 66)) * a + np.array((134, 112, 84)) * (1 - a)) * (.86 + .26 * b), 49, 6)


def tex_hang():
    """Wiese am Hang (9 x 9 m), so dunkel wie das Gelände daneben"""
    a = np.clip(.5 + .3 * _rauschen(512, 60, 71), 0, 1)[..., None]
    b = np.clip(.5 + .3 * _rauschen(512, 7, 72), 0, 1)[..., None]
    return _fertig((np.array((44, 62, 32)) * a + np.array((66, 62, 42)) * (1 - a)) * (.66 + .68 * b), 71, 5)


def tex_membran():
    a = np.ones((512, 512, 3)) * np.array((206, 207, 204)) * (1 + .02 * _rauschen(512, 60, 51))[..., None]
    a[:, ::128] *= .9
    a[:, 1::128] *= .93
    return _fertig(a, 51)


def tex_solar():
    """Modulreihen auf Gründach (6 x 6 m)"""
    a = np.asarray(tex_gruen(), np.float32).copy()
    for y in range(0, 512, 128):
        a[y + 10:y + 100] = np.array((34, 42, 62)) * (1.1 - .3 * np.linspace(0, 1, 90))[:, None, None]
        a[y + 10:y + 100, ::85] = (140, 144, 150)
        a[y + 10:y + 13] = a[y + 53:y + 56] = a[y + 97:y + 100] = (140, 144, 150)
        a[y + 100:y + 112] *= .5
    return _fertig(a, 52)


def tex_ziegel():
    """Biberschwanzdach (3 x 3 m)"""
    r = np.random.default_rng(53)
    a = np.empty((512, 512, 3))
    for i in range(16):
        for j in range(16):
            x = j * 32 + (16 if i % 2 else 0)
            a[i * 32:(i + 1) * 32, np.arange(x, x + 32) % 512] = np.array((148, 84, 62)) * r.uniform(.8, 1.14)
    a[::32] *= .5
    a[1::32] *= .6
    a[2::32] *= .8
    for i in range(16):
        a[i * 32:(i + 1) * 32, (np.arange(16) * 32 + (16 if i % 2 else 0)) % 512] *= .72
    return _fertig(a, 53, 4)


def tex_deck():
    a = np.ones((512, 512, 3)) * np.array((150, 147, 138)) * (1 + .03 * _rauschen(512, 50, 54))[..., None]
    a[::256] *= .84
    return _fertig(a, 54, 4)


def tex_tor():
    a = np.ones((256, 256, 3)) * np.array((120, 128, 134))
    a[::32] *= .6
    a[1::32] *= 1.15
    a[64:92, 20:236] = (62, 72, 80)
    a[64:92, ::36] = (120, 128, 134)
    return _fertig(a, 55)


def tex_dunkel():
    """Blick in die offene Parkebene: Decke, Tiefe, Wagen als dunkle Umrisse (5 m)"""
    a = np.ones((128, 512, 3)) * np.array((52, 53, 54)) * np.linspace(.65, 1.2, 128)[:, None, None]
    r = np.random.default_rng(56)
    for x in range(14, 500, 82):
        f = np.array([(96, 98, 102), (120, 120, 118), (70, 40, 38), (44, 54, 78), (84, 84, 84)][r.integers(5)]) * .8
        a[66:, x:x + 66] = f
        a[70:90, x + 8:x + 58] = (34, 38, 42)
        a[104:112, x + 4:x + 14] = a[104:112, x + 52:x + 62] = (120, 116, 104)
    return _fertig(a, 56)


def tex_glasdach():
    a = _glasflaeche(256, 256, 1.25)
    return _fertig(_rahmen(a, (0, 128, 256), (0, 128, 256), 8, (212, 214, 214)), 57)


def tex_gelaender():
    """Stabgeländer mit durchsichtigen Lücken (2 m)"""
    from PIL import Image
    a = np.zeros((128, 256, 4), np.uint8)
    a[..., :3] = (120, 124, 126)
    a[:9, :, 3] = a[-7:, :, 3] = 255
    a[:, ::16, 3] = a[:, 1::16, 3] = a[:, 2::16, 3] = 255
    return Image.fromarray(a)


def bilder():
    import campbell
    p = lambda c, s: (lambda: campbell.tex_putz(c, 512, s))
    b = dict(weiss=p((212, 212, 208), 60), beton=E.tex_beton, anthrazit=p((74, 78, 82), 61), rosa=p((214, 180, 158), 62), sandputz=p((176, 166, 148), 63),
             sandstein=campbell.tex_sandstein, rustika=tex_rustika, holz=tex_holz, blech=tex_blech, lamelle=tex_lamelle, band=tex_band, glas=tex_glas,
             altfenster=tex_altfenster, laden=tex_laden, ziegel=tex_ziegel, gruen=tex_gruen, hang=tex_hang, mauer=E.tex_beton, kies=E.tex_kies, membran=tex_membran, solar=tex_solar,
             deck=tex_deck, tor=tex_tor, dunkel=tex_dunkel, glasdach=tex_glasdach, gelaender=tex_gelaender)
    return {**{f"cp_{k}": v for k, v in b.items()}, "fl_a": tex_band, "fl_b": tex_band, "fl_c": tex_band}


FARBE = {"cp_metall": (110, 114, 118), "cp_dunkeldach": (58, 60, 62), "cp_linie": (214, 214, 208)}
WAAGERECHT = {"cp_gruen": .27, "cp_deck": .17, "cp_hang": .2, "cp_mauer": .2, "cp_kies": .34, "cp_membran": .3}      # Dächer, Deck, Böschung: volle Sonne, im Spieltest mit .52 heller als das Gras daneben
UMGEBUNG = {"cp_deck": .17, "cp_hang": .25}           # Textur mal (Ambient + Diffuse) wie Fahrbahn und Hang daneben
GLANZ = {**{m: (.5, 90) for m in ("cp_band", "cp_glas", "cp_altfenster", "cp_glasdach", "fl_a", "fl_b", "fl_c")}, "cp_metall": (.12, 25), "cp_blech": (.1, 30), "cp_solar": (.2, 60)}


def schreiben(m, ziel):
    import textures
    from dds import dds_bc1
    from PIL import Image
    k, B = KN5("campus"), bilder()
    teile = {}
    for (ebene, mat, x, y), (v, t) in m.t.items():
        teile.setdefault((x, y), {})[ebene, mat] = np.array(v, np.float32), np.array(t, np.int64)
    zahl, nr = {}, 0
    for (x, y), g in sorted(teile.items()):
        V = np.concatenate([v[:, :3] for v, _ in g.values()])
        mitte = (V.min(0) + V.max(0)) / 2
        nr += 1
        for (ebene, mat), (v, t) in sorted(g.items()):
            klar = mat == "cp_gelaender"
            if mat not in k._mat_index:
                bild = f"cp_{mat}.dds" if mat.startswith("fl_") else f"{mat}.dds"
                if klar:
                    from zaeune import _dds_rgba_mips as dds_rgba
                    k.add_texture(bild, dds_rgba(B[mat]()))
                else:
                    k.add_texture(bild, dds_bc1(Image.fromarray(np.asarray(B[mat]()))) if mat in B else textures.flat_dds(FARBE[mat]))
                sp, ex = GLANZ.get(mat, (.03, 25.))
                k.add_material(mat, "ksPerPixelAT" if klar else "ksPerPixel", {"ksAmbient": UMGEBUNG.get(mat, .24 if mat not in WAAGERECHT else .2), "ksDiffuse": WAAGERECHT.get(mat, .52), "ksSpecular": sp, "ksSpecularEXP": float(ex), "ksEmissive": (0., 0., 0.), "ksAlphaRef": .5 if klar else 0.},
                               {"txDiffuse": bild}, **(dict(alpha_tested=True) if klar else {}))
            q, i = np.unique(v, axis=0, return_inverse=True)
            t = i.reshape(-1)[t]
            t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
            unsichtbar = ebene in ("kollision", "fahrbahn")
            for j in range(0, len(t), 21000):
                s = t[j:j + 21000]
                u, s = np.unique(s, return_inverse=True)
                name = {"kollision": "1WALL_campus", "fahrbahn": "1ROAD_campus"}.get(ebene, f"cp_{ebene}_{mat[3:]}") + f"_{nr}" + (f"_{j // 21000}" if len(t) > 21000 else "")
                lin, lout = (0., 0.) if unsichtbar else (0., NAH) if ebene == "nah" else (NAH, FERN)
                k.nodes.append(netzbytes(name, q[u], s.reshape(-1, 3), k._mat_index[mat], mitte, lin, lout, not unsichtbar, not unsichtbar and not klar))
            z = zahl.setdefault(ebene, [0, 0])
            z[0] += len(t)
            z[1] += 1
    k.write(ziel)
    print("Dreiecke, Netze:", zahl, f"{Path(ziel).stat().st_size / 1e6:.1f} MB")


WEG = None


def bau(block, ziel):
    global WEG
    import campus_netz as netz
    import roads
    boden = E.Gelaende([Path(block) / f"block_{e}_{n}.kn5" for e, n in BLOECKE], BOX)
    WEG = shapely.union_all([shapely.LineString(r["xy"]) for r in netz.wege() + [r for r in roads.load_roads() if shapely.LineString(r["xy"]).intersects(shapely.box(*BOX))]])
    m = Netz()
    G = grundrisse()
    K = {}
    for k, (art, gh) in HAUS.items():
        b, cl = lod2.parse(*k[:2]), lod2.closures(*k[:2])
        W = np.concatenate([b["walls"][b["wall_bid"] == k[2]], cl["walls"][cl["wall_bid"] == k[2]]])
        R = b["roofs"][b["roof_bid"] == k[2]]
        K[k] = (*(ebnen(W, R) if art != "alt" else (W, R)), art, gh)
    fuss = lambda q: float(np.nanmin(boden(shapely.get_coordinates(q.exterior)))) - .3
    for i, (art, gh, zo) in NEU.items():
        K[i] = (*koerper(G[i], fuss(G[i]), zo), art, gh)
    w = shapely.Polygon(WUERFEL)
    K["kubus"] = (*koerper(w, fuss(w), 306.8), "glas", 4.4)
    K["terrasse"] = (*terrasse(m, G[BILD], w, boden), "band_dunkel", 4.4)
    K["gang"] = (*verbinder(m, None, boden), "glas", 3.9)
    b = lod2.parse(*RUND[:2])
    Rr = b["roofs"][b["roof_bid"] == RUND[2]]
    dach = Daecher(np.concatenate([Rr, *(v[1] for v in K.values())]))
    n = {}
    for k, (W, R, art, gh) in K.items():
        n[k] = altbau(m, W, R, gh, boden, dach) if art == "alt" else haus(m, k, W, R, art, gh, boden, dach)
    print(len(K), "Häuser,", sum(n.values()), "Fensterfelder; ohne:", [k for k, v in n.items() if not v])
    rund = rundkreis(Rr)
    tf, innen = terrasse_flaeche(rund)

    def mit_terrasse(p):                                # Wendelbänder und Stützen stehen dort auf der Terrasse
        p = np.asarray(p, float).reshape(-1, 2)
        return np.where(shapely.contains_xy(tf, p[:, 0], p[:, 1]), TERRASSE_Z, boden(p))
    print("Rundbau", rundbau(m, Rr, mit_terrasse), "Terrasse", terrasse_rund(m, boden, tf, innen, rund[0]))
    s = shapely.LineString(STEG).intersection(WEG)
    p = np.array(shapely.get_coordinates(s)[0])
    print("Bogen an", p.round(1), bogen(m, boden, float(boden(p)[0])))
    b = lod2.parse(*DECK[:2])
    d = shapely.union_all(shapely.polygons(b["roofs"][b["roof_bid"] == DECK[2]][:, :, :2]).tolist()).simplify(.1)
    print("Parkdeck", parkdeck(m, d, boden))
    (Path(ziel).parent / "deck.wkb").write_bytes(shapely.to_wkb(d.buffer(4.0).intersection(shapely.box(478900, 5471431, 478960, 5471464))))
    schreiben(m, ziel)


if __name__ == "__main__":
    if sys.argv[1] == "ids":
        w = ids()
        Path(sys.argv[2]).write_text(json.dumps([list(map(int, x)) for x in w]))
        print(len(w), "Körper")
    else:
        bau(sys.argv[2], sys.argv[3])
