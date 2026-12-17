"""Strahlenburg (Schriesheim) und Schauenburg (Dossenheim) als eigene Modelle (burgen.kn5).

Für beide Burgen gibt es keinen 3D-Scan (das Heidelberger Schloss stammt aus einem Fotogrammetrie-Modell des
Landesamts für Denkmalpflege). Sie werden deshalb aus amtlichen Daten und OpenStreetMap von Hand modelliert.
Bisher standen dort nur die Klötze des amtlichen Gebäudemodells (Turm als glatter Zylinder mit Fensterfassade,
Palas als Kasten, Schauenburg als zwei 9-m-Blöcke).

Belegt
  * Grundrisse/Mauerlinien: OSM (Strahlenburg: Relation 17280796, Turm 161823654, Palas 299925927, Mauern 52130260,
    1025903758–61; Schauenburg: Mauerreste 200695111–18, 792309564, 792434509, 891565250/53/54, 1147992176)
  * Höhen: LoD2 (Bergfried 201,6–229,6 m NHN = 28 m; Palas 198,4–207,4; Schauenburg 269–278 und 272–281),
    DOM1/DGM1 des LGL (Mauerkronen der Schauenburg je Meter aus dem Oberflächenmodell; die Ruine ist freigestellt)
  * Strahlenburg: runder Bergfried, Palasruine mit gotischen Fenstern zur Rheinebene, Ringmauer, Burggasthof
  * Schauenburg: Ruine aus Dossenheimer Quarzporphyr (rotbraun), Ringmauer, Kernburg mit Schildmauerrest
ANNAHMEN (keine Vermessung): Zinnenkranz und Kragfries des Bergfrieds, Lage/Größe von Turmpforte und Scharten,
Anzahl/Lage/Form der Palasfenster, Kronenverlauf der Palaswände und der Strahlenburg-Ringmauer (dort verdecken
Bäume das Oberflächenmodell), Mauerstärken (1,2–2,0 m), Steinbild.

Bestandteile
  lod2_mask   LoD2-Klötze von Bergfried, Palas und Schauenburg-Mauern entfallen (build.add_buildings)
  styles      Burggasthof Strahlenburg: Putzfassade „burghouse“ statt Wohnhaus/Büro (build.building_styles)
  frei        Mauern + Palasinneres baumfrei -> data/osm/burgen_frei.wkb (build_trees)
  build       -> build/burgen.kn5 (ohne Kollision; beide Burgen sind im Spiel nicht mit dem Auto erreichbar)

Keine Fotos als Textur – das Mauerwerk ist gezeichnet (numpy).   python burgen.py
Danach die Blöcke 475_5480 und 475_5478 neu bauen. Daten © OpenStreetMap-Mitwirkende (ODbL), LGL-BW (dl-de/by-2-0).
"""
import numpy as np
import shapely
from shapely.geometry.polygon import orient

from config import BUILD, OSM_DIR

FREI = OSM_DIR / "burgen_frei.wkb"
BLOCKS = ((475, 5480), (475, 5478))
LOD_OUT = 3500.0
TW = TH = 4.0                                    # Kachel Mauerwerk (m)
E0, N0 = 476000.0, 5478000.0                     # Bezug der Koordinatenlisten unten

# Mittelpunkte der ersetzten LoD2-Körper je 1-km-Kachel
LOD2_WEG = {(476, 5480): [(476027.2, 5480286.4), (476043.5, 5480279.2)],
            (476, 5478): [(476751.8, 5478528.7), (476780.6, 5478532.7)]}
GASTHOF = [(476041.9, 5480299.5), (476033.6, 5480325.2), (476046.6, 5480326.0), (476048.3, 5480318.9)]

# ---------------------------------------------------------------- Strahlenburg
TURM = (44.8, 2280.2)                            # Mitte Bergfried
TURM_R0, TURM_R1 = 3.75, 3.5                     # Radius Fuß / unter dem Kragfries
TURM_Z = (199.6, 228.3, 228.9, 229.3, 230.0, 230.9)   # Fuß, Friesbeginn, Friesende, Plattform, Brüstung, Zinne
PALAS = [(22.8, 2283.6), (29.5, 2281.5), (32.5, 2290.1), (22.9, 2293.0)]   # SW, SO, NO, NW
PALAS_BODEN = 198.4
# Wand: (von, bis, Fuß, Kronenprofil [(s, z)], Öffnungen [(Art, s, Brüstung, Breite, Höhe)])
PALAS_WAENDE = [
    (0, 3, 195.6, [(0, 210.6), (3.2, 210.4), (3.6, 209.3), (6.6, 209.5), (7.0, 208.1), (9.4, 207.6)],
     [("recht", 2.5, 200.1, 0.9, 1.5), ("recht", 6.9, 200.1, 0.9, 1.5), ("spitz", 2.7, 203.7, 1.3, 3.3), ("spitz", 6.7, 203.7, 1.3, 3.3)]),
    (1, 0, 196.4, [(0, 207.0), (2.0, 207.6), (2.4, 208.6), (7.0, 210.6)],
     [("spitz", 3.6, 203.7, 1.2, 3.0), ("recht", 3.6, 200.3, 0.5, 1.2)]),
    (2, 1, 197.6, [(0, 203.2), (2.6, 203.6), (3.0, 205.4), (6.4, 205.8), (6.8, 206.8), (9.1, 207.0)],
     [("rund", 4.6, 198.5, 1.4, 2.5), ("recht", 7.2, 202.6, 0.9, 1.4)]),
    (3, 2, 196.6, [(0, 207.6), (3.0, 207.0), (3.4, 205.6), (7.0, 205.0), (7.4, 203.6), (10.0, 203.2)],
     [("recht", 4.8, 202.8, 1.0, 1.5)]),
]
PALAS_D = 1.3
# Ringmauer: (Linie, Stärke, Krone absolut je Punkt | None = Gelände + Höhe)
S_MAUERN = [
    ([(42.3, 2277.6), (29.5, 2281.5)], 1.5, (206.2, 205.6), None),
    ([(22.9, 2293.0), (23.0, 2294.4), (23.2, 2309.6), (25.0, 2322.8)], 1.4, (202.4, 202.2, 201.2, 200.4), None),
    ([(51.1, 2322.2), (60.1, 2293.6)], 1.3, None, 3.6),
    ([(60.1, 2293.6), (57.9, 2292.5)], 1.3, None, 3.8),
    ([(52.1, 2289.9), (55.1, 2291.1)], 1.3, None, 3.8),
]

# ---------------------------------------------------------------- Schauenburg
# OSM-Mauerlinien: (Punkte, Stärke, größte Höhe über Grund). Kronen folgen dem Oberflächenmodell.
P_HOCH = [
    ([(739.6, 505.9), (738.3, 509.6), (738.9, 512.8), (742.9, 523.8), (745.1, 528.4), (749.2, 533.6), (757.9, 542.0), (763.4, 546.2),
      (768.2, 548.4), (772.7, 549.4), (778.7, 549.4), (782.3, 548.7), (785.5, 547.1), (790.1, 543.8), (791.7, 540.9), (789.4, 540.3),
      (794.7, 529.9), (795.8, 526.5), (796.4, 525.0), (796.5, 522.3), (795.5, 517.7), (792.3, 519.7)], 1.8, 9.0),
    ([(769.0, 509.4), (769.7, 507.3), (774.5, 508.1), (781.7, 510.5), (785.8, 515.3), (787.7, 513.7), (792.3, 519.7), (794.0, 522.4),
      (783.7, 544.2), (767.8, 539.2), (764.6, 536.6)], 2.0, 9.5),
    ([(766.0, 534.9), (771.8, 537.2), (777.2, 538.3), (779.3, 533.9), (783.6, 535.0), (787.7, 528.8), (790.1, 523.5), (785.8, 515.3)], 1.5, 9.0),
]
P_NIEDRIG = [
    ([(761.4, 503.3), (761.0, 510.6), (756.9, 510.8), (752.6, 510.9)], 1.2, 4.0),
    ([(752.6, 510.9), (750.9, 504.3), (751.8, 503.3), (754.1, 503.3), (761.4, 503.3), (771.4, 503.4), (783.9, 506.5), (791.9, 508.6)], 1.4, 5.0),
    ([(763.9, 526.3), (758.9, 531.6), (764.6, 536.6), (766.0, 534.9), (768.6, 531.3), (763.9, 526.3)], 1.2, 6.0),
    ([(763.9, 526.3), (753.6, 516.5), (748.1, 521.8), (754.3, 528.1), (758.9, 531.6)], 1.2, 4.0),
    ([(752.9, 498.1), (749.6, 492.8), (742.8, 501.0), (742.4, 501.6)], 1.4, 6.0),
    ([(817.3, 522.5), (818.9, 529.2), (820.8, 537.6), (808.5, 539.9), (807.9, 532.4), (807.8, 526.2), (805.3, 517.8), (803.5, 515.6),
      (803.7, 514.5), (794.2, 509.4)], 1.4, 5.5),
    ([(791.7, 540.9), (795.6, 541.2), (801.0, 540.4), (800.8, 535.2), (804.0, 534.9), (804.0, 532.6), (803.3, 527.4), (802.5, 523.8),
      (800.9, 522.3), (799.4, 522.1), (796.5, 522.3)], 1.3, 5.0),
    ([(818.9, 529.2), (812.2, 530.9), (807.9, 532.4)], 1.2, 4.0),
    ([(810.7, 524.6), (812.2, 530.9)], 1.2, 4.0),
    ([(774.0, 491.9), (781.4, 496.8), (788.0, 504.3)], 1.3, 4.5),
    ([(753.6, 500.7), (754.1, 503.3)], 1.2, 3.0),
]


def _abs(p):
    return np.asarray(p, float) + (E0, N0)


def lod2_mask(ke, kn, c):
    m = np.zeros(len(c), bool)
    for e, n in LOD2_WEG.get((ke, kn), ()):
        m |= (np.abs(c[:, 0] - e) < 2.0) & (np.abs(c[:, 1] - n) < 2.0)
    return m


def styles(ke, kn, c, cats, colors, gf):
    """Burggasthof der Strahlenburg: heller Putz mit Sandsteingewänden (Aufruf aus build.building_styles)."""
    if (ke, kn) != (476, 5480):
        return
    for e, n in GASTHOF:
        m = (np.abs(c[:, 0] - e) < 2.0) & (np.abs(c[:, 1] - n) < 2.0)
        cats[m], colors[m], gf[m] = "burghouse", 1, False


# ---------------------------------------------------------------- Texturen (gezeichnet)
def _tex_bruchstein(pal, fuge, seed, S=1024, reihen=15, moos=0.0):
    """Lagerhaftes Bruchsteinmauerwerk, kachelbar; Kachel 4 x 4 m. pal = Steinfarben, fuge = Mörtelfarbe."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    r = np.random.default_rng(seed)
    pts = []
    for k in range(reihen):
        x = r.random() * 0.1
        while x < 1.0:
            pts.append((x, (k + 0.5 + r.normal(0, 0.06)) / reihen))
            x += r.uniform(0.045, 0.14)
    pts = np.array(pts)
    n = len(pts)
    P = np.vstack([pts + (dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    yy, xx = np.mgrid[0:S, 0:S]
    STR = 2.3                                                 # Höhe stärker gewichtet -> durchlaufende Lagerfugen
    d, i = cKDTree(P * (1, STR)).query(np.column_stack([(xx.ravel() + 0.5) / S, (yy.ravel() + 0.5) / S * STR]), k=2)
    rand = (d[:, 1] - d[:, 0]).reshape(S, S)
    zelle = (i[:, 0] % n).reshape(S, S)
    pal = np.asarray(pal, np.float32)
    farbe = pal[r.integers(0, len(pal), n)] * r.uniform(0.84, 1.12, (n, 1))
    img = farbe[zelle]
    korn = ndimage.gaussian_filter(r.random((S, S)), 1.3, mode="wrap")
    korn = (korn - korn.mean()) / korn.std()
    gross = ndimage.gaussian_filter(r.random((S, S)), 48, mode="wrap")
    gross = (gross - gross.mean()) / gross.std()
    img = img * (1 + 0.07 * korn[..., None]) * (1 + 0.09 * gross[..., None])
    licht = np.gradient(ndimage.gaussian_filter(np.minimum(rand, 0.012), 1.0, mode="wrap"), axis=0)   # Kanten oben hell, unten dunkel
    img *= (1 - np.clip(licht * 900, -0.22, 0.22))[..., None]
    f = np.clip(rand / 0.011, 0, 1)[..., None]
    img = np.asarray(fuge, np.float32) * (1 - f) * (1 + 0.05 * korn[..., None]) + img * f
    if moos > 0:
        g = ndimage.gaussian_filter(r.random((S, S)), 22, mode="wrap")
        mm = np.clip((g - np.quantile(g, 1 - moos)) / (g.std() * 0.8), 0, 1)[..., None] * 0.75
        img = img * (1 - mm) + np.array([84, 96, 58], np.float32) * (1 + 0.1 * korn[..., None]) * mm
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_sandstein(S=256):
    from scipy import ndimage
    r = np.random.default_rng(5)
    f = ndimage.gaussian_filter(r.random((S, S)), 7, mode="wrap")
    img = np.array([156, 96, 78], np.float32) * (0.9 + 0.5 * (f[..., None] - 0.5) * 2 * 0.2) + r.normal(0, 5, (S, S, 1))
    img[::64] *= 0.72
    return np.clip(img, 0, 255).astype(np.uint8)


STEIN_S = [(132, 122, 108), (146, 134, 116), (118, 110, 100), (150, 128, 108), (128, 104, 92), (160, 148, 128), (112, 104, 96)]
STEIN_P = [(112, 78, 68), (122, 86, 72), (100, 72, 66), (118, 92, 80), (92, 68, 64), (128, 98, 82), (106, 84, 78)]   # nach Sichttest abgedunkelt
BILDER = {
    "bg_stein_s": lambda: _tex_bruchstein(STEIN_S, (176, 166, 146), 11),
    "bg_krone_s": lambda: _tex_bruchstein(np.array(STEIN_S) * 0.86, (150, 142, 124), 12, S=512, reihen=9, moos=0.4),
    "bg_stein_p": lambda: _tex_bruchstein(STEIN_P, (170, 150, 134), 21),
    "bg_krone_p": lambda: _tex_bruchstein(np.array(STEIN_P) * 0.88, (148, 132, 118), 22, S=512, reihen=9, moos=0.45),
    "bg_sandstein": _tex_sandstein,
}
FLACH = {"bg_dunkel": (26, 23, 21)}


# ---------------------------------------------------------------- Geometrie
class Netz:
    """Sammelt Dreiecke je (Meshname, Material); Punkte in UTM + Höhe; alle Flächen beidseitig."""

    def __init__(self):
        self.parts = {}

    def _add(self, name, mat, p, uv, t):
        P, T, U, n = self.parts.setdefault((name, mat), ([], [], [], [0]))
        p, uv, t = np.asarray(p, float), np.asarray(uv, float), np.asarray(t)
        P.extend([p, p])                                      # Rückseite mit eigenen Punkten (eigene Normalen)
        U.extend([uv, uv])
        T.append(np.vstack([t, t[:, ::-1] + len(p)]) + n[0])
        n[0] += 2 * len(p)

    def quad(self, name, mat, p, uv):
        self._add(name, mat, p, uv, [[0, 1, 2], [0, 2, 3]])

    def tri(self, name, mat, p, uv):
        self._add(name, mat, p, uv, [[0, 1, 2]])


def _dicht(c, step=0.7):
    """Geschlossenen Ring (ohne doppelten Endpunkt) verdichten."""
    out = []
    for i in range(len(c)):
        a, b = c[i], c[(i + 1) % len(c)]
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.extend(a + (b - a) * (j / k) for j in range(k))
    return np.array(out)


def _zacken(r, n, hub, lauf=3):
    """Stufige Abbruchkante: stückweise konstante Abweichung, vereinzelt tiefe Kerben."""
    k = np.repeat(r.normal(0, hub, n // lauf + 2), lauf)[:n]
    kerbe = np.repeat(r.random(n // (lauf * 2) + 2) < 0.12, lauf * 2)[:n]
    return k - kerbe * r.uniform(hub, 3 * hub)


def koerper(m, name, mat, kmat, poly, top, base, seed, tief=0.8, hub=0.22):
    """Mauerkörper über einem Grundriss: Wände vom Gelände bis zur Krone top(x, y), Krone als Deckfläche."""
    r = np.random.default_rng(seed)
    poly = orient(poly, 1.0)
    zmap, ringe = {}, []
    for rg in [poly.exterior] + list(poly.interiors):
        c = _dicht(np.array(rg.coords)[:-1])
        zb = base(c[:, 0], c[:, 1]) - tief
        zt = np.maximum(top(c[:, 0], c[:, 1]) + _zacken(r, len(c), hub), zb + tief + 0.4)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1))]
        for i in range(len(c)):
            j = (i + 1) % len(c)
            m.quad(name, mat, [[*c[i], zb[i]], [*c[j], zb[j]], [*c[j], zt[j]], [*c[i], zt[i]]],
                   [[L[i] / TW, -zb[i] / TH], [L[i + 1] / TW, -zb[j] / TH], [L[i + 1] / TW, -zt[j] / TH], [L[i] / TW, -zt[i] / TH]])
        for p, z in zip(c, zt):
            zmap[(round(p[0], 3), round(p[1], 3))] = z
        ringe.append(c)
    pd = shapely.Polygon(ringe[0], ringe[1:])
    if not pd.is_valid:
        pd = pd.buffer(0)
    innen = pd.buffer(0.01)
    keys = np.array(list(zmap.keys()))
    vals = np.array(list(zmap.values()))
    for t in shapely.constrained_delaunay_triangles(pd).geoms:
        cc = np.array(t.exterior.coords[:3])
        if not innen.contains(shapely.Point(cc.mean(0))):
            continue
        z = [zmap.get((round(x, 3), round(y, 3))) for x, y in cc]
        z = [vals[np.argmin(np.hypot(keys[:, 0] - x, keys[:, 1] - y))] if v is None else v for v, (x, y) in zip(z, cc)]
        m.tri(name + "_krone", kmat, np.column_stack([cc, z]), (cc - cc.min(0)) / TW * 2)


def _oeffnung(art, s, z, w, h):
    if art == "recht":
        return [(s - w / 2, z), (s + w / 2, z), (s + w / 2, z + h), (s - w / 2, z + h)]
    if art == "rund":
        zs = z + h - w / 2
        return [(s - w / 2, z), (s + w / 2, z)] + [(s + w / 2 * np.cos(a), zs + w / 2 * np.sin(a)) for a in np.linspace(0, np.pi, 11)]
    zs = z + h - 0.866 * w                                   # Spitzbogen: zwei Kreisbögen mit Radius = Breite
    re = [(s - w / 2 + w * np.cos(a), zs + w * np.sin(a)) for a in np.linspace(0, np.pi / 3, 7)]
    li = [(s + w / 2 - w * np.cos(a), zs + w * np.sin(a)) for a in np.linspace(np.pi / 3, 0, 7)][1:]
    return [(s - w / 2, z), (s + w / 2, z)] + re + li


def lochwand(m, name, pa, pb, d, zb, prof, oeff, mat, kmat, fmat, innen, seed):
    """Gerade Wand pa->pb mit Kronenprofil und Öffnungen; Außenfläche auf der Linie, Stärke d nach innen."""
    r = np.random.default_rng(seed)
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    L = float(np.linalg.norm(pb - pa))
    t = (pb - pa) / L
    nin = np.array([-t[1], t[0]])
    if np.dot(nin, np.asarray(innen, float) - pa) < 0:
        nin = -nin
    ps = np.array(prof, float)
    ps[:, 0] *= L / ps[-1, 0]
    s = np.unique(np.r_[np.arange(0, L, 0.55), L, ps[:, 0]])
    z = np.interp(s, ps[:, 0], ps[:, 1]) + _zacken(r, len(s), 0.16, 2)
    aussen = shapely.Polygon([(0, zb), (L, zb)] + list(zip(s[::-1], z[::-1])))
    loecher = [shapely.Polygon(_oeffnung(*o)) for o in oeff]
    fl = aussen.difference(shapely.union_all(loecher)) if loecher else aussen

    def P(sz, off):
        sz = np.asarray(sz, float)
        xy = pa + sz[:, :1] * t + off * nin
        return np.column_stack([xy, sz[:, 1]])

    for g in getattr(fl, "geoms", [fl]):
        ok = g.buffer(0.005)
        for tr in shapely.constrained_delaunay_triangles(g).geoms:
            c = np.array(tr.exterior.coords[:3])
            if not ok.contains(shapely.Point(c.mean(0))):
                continue
            uv = np.column_stack([c[:, 0] / TW, -c[:, 1] / TH])
            m.tri(name, mat, P(c, 0.0), uv)
            m.tri(name, mat, P(c, d), uv + (0.37, 0.0))
    for lo in loecher:                                        # Laibungen/Gewände
        c = np.array(lo.exterior.coords)
        for a, b in zip(c[:-1], c[1:]):
            l = float(np.linalg.norm(b - a))
            m.quad(name + "_gew", fmat, np.vstack([P([a, b], 0.0), P([b, a], d)]), [[0, 0], [l, 0], [l, d], [0, d]])
    for i in range(len(s) - 1):                               # Krone
        a, b = (s[i], z[i]), (s[i + 1], z[i + 1])
        m.quad(name + "_krone", kmat, np.vstack([P([a, b], 0.0), P([b, a], d)]),
               [[s[i] / 2, 0], [s[i + 1] / 2, 0], [s[i + 1] / 2, d / 2], [s[i] / 2, d / 2]])
    for se, ze in ((0.0, z[0]), (L, z[-1])):                  # Stirnseiten
        m.quad(name, mat, np.vstack([P([(se, zb), (se, ze)], 0.0), P([(se, ze), (se, zb)], d)]),
               [[0, -zb / TH], [0, -ze / TH], [d / TW, -ze / TH], [d / TW, -zb / TH]])


def turm(m, name, mitte, mat, kmat, fmat, n=32):
    """Runder Bergfried mit Kragfries, Brüstung, Zinnenkranz, Hocheingang und Scharten."""
    cx, cy = mitte
    zf, zk0, zk1, zp, zbr, zz = TURM_Z
    ra = TURM_R1 + 0.38                                       # Außenradius über dem Fries
    ri = ra - 0.5
    w = np.linspace(0, 2 * np.pi, n + 1)

    def ring(rad, z):
        return np.column_stack([cx + rad * np.cos(w), cy + rad * np.sin(w), np.full(n + 1, z)])

    def mantel(nm, mt, r0, z0, r1, z1):
        a, b = ring(r0, z0), ring(r1, z1)
        u = w * TURM_R0 / TW
        for i in range(n):
            m.quad(nm, mt, [a[i], a[i + 1], b[i + 1], b[i]],
                   [[u[i], -z0 / TH], [u[i + 1], -z0 / TH], [u[i + 1], -z1 / TH], [u[i], -z1 / TH]])

    zs = np.linspace(zf, zk0, 9)                              # Schaft in Abschnitten (leichter Anzug)
    rs = np.linspace(TURM_R0, TURM_R1, 9)
    for i in range(8):
        mantel(name, mat, rs[i], zs[i], rs[i + 1], zs[i + 1])
    mantel(name + "_fries", fmat, TURM_R1, zk0, ra, zk1)      # Kragfries (Sandstein)
    mantel(name, mat, ra, zk1, ra, zbr)                       # Brüstung außen
    mantel(name, mat, ri, zp, ri, zbr)                        # Brüstung innen
    a = ring(ri, zp)
    for i in range(n):                                        # Plattform
        m.tri(name + "_krone", kmat, [[cx, cy, zp], a[i], a[i + 1]], [[0.5, 0.5], [0.5 + np.cos(w[i]), 0.5 + np.sin(w[i])],
                                                                        [0.5 + np.cos(w[i + 1]), 0.5 + np.sin(w[i + 1])]])
    oa, ob, ia, ib = ring(ra, zbr), ring(ra, zz), ring(ri, zbr), ring(ri, zz)
    for i in range(n):
        u0, u1 = w[i] * ra / TW, w[i + 1] * ra / TW
        if i % 4 < 2:                                         # Zinne (zwei Segmente breit)
            for lo, hi in ((oa, ob), (ia, ib)):
                m.quad(name, mat, [lo[i], lo[i + 1], hi[i + 1], hi[i]], [[u0, -zbr / TH], [u1, -zbr / TH], [u1, -zz / TH], [u0, -zz / TH]])
            m.quad(name + "_krone", kmat, [ob[i], ob[i + 1], ib[i + 1], ib[i]], [[u0, 0], [u1, 0], [u1, 0.25], [u0, 0.25]])
            for j in ((i,) if i % 4 == 0 else (i + 1,)):      # Zinnenflanken
                m.quad(name, mat, [oa[j], ia[j], ib[j], ob[j]], [[0, -zbr / TH], [0.12, -zbr / TH], [0.12, -zz / TH], [0, -zz / TH]])
        else:
            m.quad(name + "_krone", kmat, [oa[i], oa[i + 1], ia[i + 1], ia[i]], [[u0, 0], [u1, 0], [u1, 0.25], [u0, 0.25]])

    def blende(winkel, z0, breite, hoehe, rund=False, rahmen=False):
        """Dunkle Öffnung als Blende knapp vor dem Mantel."""
        rad = np.interp(z0 + hoehe / 2, zs, rs) + 0.04
        c = np.array([cx + rad * np.cos(winkel), cy + rad * np.sin(winkel)])
        tg = np.array([-np.sin(winkel), np.cos(winkel)])
        nr = np.array([np.cos(winkel), np.sin(winkel)])

        def q(pts, off, nm, mt):
            pts = np.asarray(pts, float)
            p = np.column_stack([c + pts[:, :1] * tg + off * nr, z0 + pts[:, 1]])
            for i in range(1, len(pts) - 1):
                m.tri(nm, mt, p[[0, i, i + 1]], pts[[0, i, i + 1]])

        form = [(-breite / 2, 0), (breite / 2, 0)]
        if rund:
            form += [(breite / 2 * np.cos(a), hoehe - breite / 2 + breite / 2 * np.sin(a)) for a in np.linspace(0, np.pi, 9)]
        else:
            form += [(breite / 2, hoehe), (-breite / 2, hoehe)]
        if rahmen:
            f = np.array(form)
            q(f * (1 + 0.36 / breite, 1 + 0.2 / hoehe) - (0, 0.12), 0.0, name + "_fries", fmat)
        q(form, 0.03, name + "_dunkel", "bg_dunkel")

    blende(np.radians(110), 210.4, 0.95, 2.0, rund=True, rahmen=True)   # Hocheingang zum Hof
    for wg, z0 in ((200, 207.0), (290, 212.5), (20, 216.5), (160, 221.0), (250, 224.5), (70, 224.5), (330, 208.5)):
        blende(np.radians(wg), z0, 0.2, 1.2)


# ---------------------------------------------------------------- Kronenhöhen
def _dgm(x, y):
    import geo
    return geo.sample(np.asarray(x, float), np.asarray(y, float))


def top_dom(hmin, hmax):
    """Krone aus dem Oberflächenmodell (höchster Wert im 1,5-m-Umkreis), auf hmin..hmax über Grund begrenzt.
    Baumkronen (deutlich über hmax) zählen nicht; dort gilt der Median der übrigen Mauer."""
    import geo
    from scipy import ndimage
    offs = [(dx, dy) for dx in (-1.5, -0.75, 0, 0.75, 1.5) for dy in (-1.5, -0.75, 0, 0.75, 1.5) if dx * dx + dy * dy <= 2.3]

    def f(x, y):
        g = _dgm(x, y)
        d = np.nanmax([geo.sample(x + dx, y + dy, src="dom", nan=True) for dx, dy in offs], 0)
        h = d - g
        baum = ~np.isfinite(h) | (h > hmax + 5.0)
        gut = np.clip(h[~baum], hmin, hmax)
        h = np.clip(h, hmin, hmax)
        h[baum] = np.median(gut) if len(gut) else hmin
        if len(h) >= 5:
            h = ndimage.median_filter(h, 5, mode="wrap")
        return g + h
    return f


def top_linie(pts, zs):
    """Krone absolut, entlang einer Linie zwischen Stützwerten interpoliert."""
    ln = shapely.LineString(pts)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.asarray(pts, float), axis=0), axis=1))]

    def f(x, y):
        return np.interp(shapely.line_locate_point(ln, shapely.points(x, y)), L, zs)
    return f


def _band(pts, d):
    return shapely.LineString(_abs(pts)).buffer(d / 2, cap_style="flat", join_style="mitre", mitre_limit=2.5)


def grundrisse():
    """-> {Burg: [(Name, Polygon, Krone, Steinmaterial, Kronenmaterial)]} für Mauerkörper (ohne Palas/Turm)."""
    out = {"strahlenburg": [], "schauenburg": []}
    turm_fl = shapely.Point(_abs(TURM)).buffer(TURM_R0 - 0.2)
    palas = shapely.Polygon(_abs(PALAS))
    for i, (pts, d, zs, h) in enumerate(S_MAUERN):
        g = _band(pts, d).difference(turm_fl).difference(palas.buffer(0.05))
        top = top_linie(_abs(pts), zs) if zs is not None else (lambda x, y, h=h: _dgm(x, y) + h)
        out["strahlenburg"].append((f"ring{i}", g, top))
    hoch = shapely.union_all([_band(p, d) for p, d, _ in P_HOCH])
    for i, (pts, d, h) in enumerate(P_HOCH):
        g = _band(pts, d)
        for q, d2, _ in P_HOCH[:i]:                           # Überschneidungen nur einmal bauen
            g = g.difference(_band(q, d2))
        out["schauenburg"].append((f"hoch{i}", g, top_dom(1.5, h)))
    for i, (pts, d, h) in enumerate(P_NIEDRIG):
        g = _band(pts, d).difference(hoch)
        for q, d2, _ in P_NIEDRIG[:i]:
            g = g.difference(_band(q, d2))
        out["schauenburg"].append((f"rest{i}", g, top_dom(0.8, h)))
    return out


def frei():
    """Baumfrei: Mauern (+2 m), Palasinneres, Turm."""
    parts = [shapely.Polygon(_abs(PALAS)).buffer(2.0), shapely.Point(_abs(TURM)).buffer(TURM_R0 + 2.5)]
    for lst in grundrisse().values():
        parts += [g.buffer(2.0) for _, g, _ in lst if not g.is_empty]
    return shapely.union_all(parts).buffer(0)


def modell():
    m = Netz()
    gr = grundrisse()
    for burg, mat, kmat in (("strahlenburg", "bg_stein_s", "bg_krone_s"), ("schauenburg", "bg_stein_p", "bg_krone_p")):
        for i, (nm, g, top) in enumerate(gr[burg]):
            for j, p in enumerate(getattr(g, "geoms", [g])):
                if p.is_empty or p.area < 0.3:
                    continue
                koerper(m, f"bg_{burg}_mauer", mat, kmat, p, top, _dgm, seed=100 * i + j + (7 if burg[1] == "t" else 900))
    pal = _abs(PALAS)
    mitte = pal.mean(0)
    for i, (a, b, zb, prof, oeff) in enumerate(PALAS_WAENDE):
        lochwand(m, "bg_strahlenburg_palas", pal[a], pal[b], PALAS_D, zb, prof, oeff, "bg_stein_s", "bg_krone_s", "bg_sandstein", mitte, 40 + i)
    turm(m, "bg_strahlenburg_turm", _abs(TURM), "bg_stein_s", "bg_krone_s", "bg_sandstein")
    return m


def build():
    import textures
    from build import to_ac
    from dds import dds_bc1
    from kn5 import KN5
    from PIL import Image
    FREI.write_bytes(shapely.to_wkb(frei()))
    m = modell()
    k = KN5("burgen")
    for (name, mat) in m.parts:
        if mat in k._mat_index:
            continue
        if mat in BILDER:
            k.add_texture(f"{mat}.dds", dds_bc1(Image.fromarray(BILDER[mat]())))
        else:
            k.add_texture(f"{mat}.dds", textures.flat_dds(FLACH[mat]))
        k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.36, "ksDiffuse": 0.58, "ksSpecular": 0.02, "ksSpecularEXP": 20.0,
                                           "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{mat}.dds"})
    ntri = {}
    for (name, mat), (P, T, U, _) in sorted(m.parts.items()):
        P = np.vstack(P)
        T = np.vstack(T)
        k.add_mesh(name, to_ac(P[:, 0], P[:, 1], P[:, 2]), T, mat, uv=np.vstack(U).astype(np.float32),
                   lod_out=LOD_OUT, cast_shadows=True)
        key = name.split("_")[1]
        ntri[key] = ntri.get(key, 0) + len(T) // 2
    out = BUILD / "burgen.kn5"
    k.write(out)
    print(f"Burgen: {ntri} Dreiecke (einseitig gezählt) -> {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    build()
