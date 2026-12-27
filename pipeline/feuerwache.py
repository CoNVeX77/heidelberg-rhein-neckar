"""Feuerwachen -> build/feuerwache.kn5 + data/osm/feuerwache_paved.wkb.

Ausgangslage: Beide Wachen standen nur als LoD2-Klotz mit Standardfassade da, ohne Hof und ohne Zufahrt.

Berufsfeuerwehr (Baumschulenweg, Bau 2007, Entwurf Peter Kulka):
  * LoD2-Gebäude entfällt ganz (lod2_mask), dafür eigenes Modell: Fahrzeughalle im Erdgeschoss mit Toren nach Westen
    und Osten, drei Obergeschosse mit liegenden anthrazitfarbenen Blechplatten (4,5 x 1,2 m) und Fensterbändern,
    aufgeständerter Riegel auf V-Stützen am Südostende, Schlauchturm 34 m an der Westseite mit Photovoltaik-Südseite,
    begrüntes Flachdach mit Solarfeld, Erweiterungshalle (2025) am Westrand des Hofs.
  * Hof als befestigte Fläche (paved), Hofzufahrten über extra_wege.WAYS.
  Belegt (Baunetz Wissen, heidelberg.de): Plattenformat, Turmhöhe, PV-Südseite, V-Stützen, Flachdach, Lage der
  Erweiterungshalle (OSM). ANNAHMEN (keine Quelle): Zahl, Farbe und Seite der Tore, Geschosshöhen, Turmgrundriss,
  welcher Gebäudeteil aufgeständert ist, Höhe und Tore der Erweiterungshalle.
Gerätehaus Handschuhsheim/Neuenheim: siehe HSH unten.

Keine Fotos als Textur, keine Wappen/Schriftzüge – alle Texturen sind gezeichnet (PIL).

    python feuerwache.py        baut feuerwache.kn5 und schreibt feuerwache_paved.wkb
Danach die Blöcke der Wachen neu bauen (rebuild_stage.py). Daten © OpenStreetMap-Mitwirkende (ODbL).
"""
import numpy as np
import shapely

from config import BUILD, OSM_DIR

PAVED = OSM_DIR / "feuerwache_paved.wkb"
LOD_OUT = 1500.0

# ---------------------------------------------------------------- Berufsfeuerwehr
BF_TILE = (476, 5471)
BF_O = np.array([476098.61, 5471647.18])          # Südwestecke des umschriebenen Rechtecks
BF_A = np.array([-0.2006, 0.9797])                # u: Längsachse nach Norden
BF_B = np.array([0.9797, 0.2006])                 # v: nach Osten
BF_L, BF_W = 102.2, 40.0                          # Länge, Breite (OSM-Umriss 76844657)
BF_NOTCH_U, BF_NOTCH_V = 17.5, 26.2               # Südwest-Aussparung: Westteil beginnt erst bei u = 17,5
BF_Z0 = 109.9                                     # Hofhöhe (DGM1 109,8–110,0)
BF_EG, BF_OG, BF_NOG = 5.4, 4.0, 3                # Hallenhöhe, Geschosshöhe, Obergeschosse -> Traufe 17,4 m (LoD2: 17,3)
BF_TURM = (0.0, 12.0, 68.0, 72.5, 34.0)           # v0, v1, u0, u1, Höhe
BF_AREA = [(476046, 5471632), (476199, 5471791)]  # nur zur Auswahl des LoD2-Gebäudes
# Erweiterungshalle (OSM 1441682777), Ecken gegen den Uhrzeigersinn ab Südwest
EH = np.array([[476063.6, 5471634.9], [476076.4, 5471637.6], [476063.1, 5471703.8], [476049.7, 5471701.3]])
EH_H = 7.5
# Hof: Fläche um Hauptbau und Halle (nach Luftbild 2023 und OSM-Parkflächen), UTM
BF_HOF = [(476058.0, 5471631.5), (476082.0, 5471636.5), (476086.0, 5471630.0), (476100.0, 5471632.0),
          (476117.0, 5471635.5), (476129.5, 5471638.5), (476148.5, 5471651.0), (476147.5, 5471664.0),
          (476131.5, 5471759.0), (476118.0, 5471766.5), (476108.0, 5471771.0), (476074.5, 5471764.0),
          (476069.5, 5471791.0), (476050.0, 5471787.5), (476056.5, 5471754.0), (476062.5, 5471722.0),
          (476047.5, 5471702.5)]
BF_WAYS = {253242053: 6.0, 253242054: 6.5, 1230832331: 6.0, 1230832332: 5.0}   # in extra_wege.WAYS eingetragen

# ---------------------------------------------------------------- Handschuhsheim (wird von hsh() gefüllt)
# Gemeinsames Gerätehaus der Abteilungen Handschuhsheim und Neuenheim, Berliner Straße (2007 bezogen), OSM 95364846.
# Belegt: Umriss (OSM), Höhen (LoD2: Halle 4,9 m, Sozialtrakt 6,9 m), helle Flachdächer mit Solarfeld (Luftbild).
# ANNAHMEN: heller Putz mit Fensterbändern, vier rote Hallentore zur Vorfläche nach Süden.
HSH = dict(
    tile=(476, 5474), z0=111.1, lod2=[(476741, 5474638)],
    halle=[(476744.3, 5474636.6), (476770.8, 5474644.0), (476767.4, 5474656.2), (476740.9, 5474648.9)], halle_h=4.9,
    trakt=[(476739.6, 5474619.7), (476748.3, 5474622.1), (476740.6, 5474651.4), (476731.9, 5474649.0)], trakt_h=6.9,
    anbau=[(476730.9, 5474632.9), (476735.6, 5474634.2), (476732.2, 5474646.6), (476727.4, 5474645.2)], anbau_h=4.9,
    # Vorfläche vor den Toren + Zufahrt/Parkplatz an der Westseite (OSM 1010718457/-58, nach Luftbild)
    hof=[(476729.6, 5474611.0), (476757.0, 5474618.6), (476763.0, 5474625.0), (476774.0, 5474637.6), (476771.0, 5474644.2),
         (476744.3, 5474636.6), (476748.3, 5474622.1), (476739.6, 5474619.7), (476735.9, 5474633.1), (476730.9, 5474632.9),
         (476727.4, 5474645.2), (476716.1, 5474643.1), (476724.4, 5474610.4)],
)
HSH["bau"] = [HSH["halle"], HSH["trakt"], HSH["anbau"]]
HSH_WAYS = {1010718457: 5.0, 1076120707: 6.0}


def lod2_mask(ke, kn, c):
    """LoD2-Gebäude, die das eigene Modell ersetzt (Optik und Kollision) – Aufruf aus build.add_buildings."""
    m = np.zeros(len(c), bool)
    if (ke, kn) == BF_TILE:
        m |= (np.abs(c[:, 0] - 476120) < 12) & (np.abs(c[:, 1] - 5471680) < 12)
    if HSH is not None and (ke, kn) == HSH["tile"]:
        for e, n in HSH["lod2"]:
            m |= (np.abs(c[:, 0] - e) < 4) & (np.abs(c[:, 1] - n) < 4)
    return m


def _gebaeude_bf():
    o, a, b = BF_O, BF_A, BF_B
    p = lambda v, u: tuple(o + a * u + b * v)
    haupt = shapely.Polygon([p(0, BF_NOTCH_U), p(BF_NOTCH_V, BF_NOTCH_U), p(BF_NOTCH_V, 0), p(BF_W, 0), p(BF_W, BF_L), p(0, BF_L)])
    return shapely.union_all([haupt, shapely.Polygon(EH)])


def paved():
    """Befestigte Hofflächen beider Wachen, ohne die Gebäude (der aufgeständerte Riegel bleibt befahrbar)."""
    o, a, b = BF_O, BF_A, BF_B
    p = lambda v, u: tuple(o + a * u + b * v)
    riegel = shapely.Polygon([p(BF_NOTCH_V, 0), p(BF_W, 0), p(BF_W, BF_NOTCH_U), p(BF_NOTCH_V, BF_NOTCH_U)])
    g = shapely.Polygon(BF_HOF).buffer(0).difference(_gebaeude_bf().difference(riegel).buffer(0.15))
    parts = [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > 1.0]
    if HSH is not None:
        h = shapely.Polygon(HSH["hof"]).buffer(0).difference(shapely.union_all([shapely.Polygon(q) for q in HSH["bau"]]).buffer(0.15))
        parts += [q for q in getattr(h, "geoms", [h]) if q.geom_type == "Polygon" and q.area > 1.0]
    return shapely.MultiPolygon(parts)


# ---------------------------------------------------------------- Texturen (gezeichnet)
def _rausch(S, seed, amp):
    r = np.random.default_rng(seed)
    return (r.random((S, S, 1)) - 0.5) * amp


def _tex_blech(S=512, rows=3, col=(58, 61, 66)):
    """Liegende Blechkassetten: Kachel = 1 Platte breit (4,5 m) x `rows` Platten hoch (je 1,2 m)."""
    img = np.empty((S, S, 3), np.float32)
    img[:] = col
    r = np.random.default_rng(3)
    h = S // rows
    for i in range(rows):
        img[i * h:(i + 1) * h] *= 0.94 + 0.10 * r.random()
        img[i * h:i * h + 3] *= 0.55                                   # Fuge
        img[i * h + 3:i * h + 5] *= 1.18
    img[:, :3] *= 0.55
    img[:, 3:5] *= 1.15
    img += _rausch(S, 5, 5)
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_band(S=512, col=(58, 61, 66)):
    """Ein Geschoss (4,0 m): Brüstungsplatte, Fensterband (1,6 m) mit Pfosten, Sturzplatte; Kachel 4,5 m breit."""
    img = _tex_blech(S, rows=4, col=col).astype(np.float32)
    y0, y1 = int(S * 0.27), int(S * 0.67)                              # Bildzeile 0 = oben
    glas = np.empty((y1 - y0, S, 3), np.float32)
    g = np.linspace(1.0, 0.72, y1 - y0)[:, None, None]
    glas[:] = np.array([64, 88, 104]) * g
    img[y0:y1] = glas
    for x in np.linspace(0, S, 4, endpoint=False).astype(int):         # Pfosten alle 1,5 m (Raster der Platten)
        img[y0:y1, max(0, x - 3):x + 4] = (36, 38, 42)
    img[y0 - 4:y0] = (30, 32, 35)
    img[y1:y1 + 6] = (30, 32, 35)
    r = np.random.default_rng(11)
    for i in range(3):                                                 # Lichtlenkjalousien, unterschiedlich weit unten
        xa, xb = int(S * i / 3) + 5, int(S * (i + 1) / 3) - 4
        hh = int((y1 - y0) * r.choice([0.0, 0.25, 0.5]))
        if hh:
            img[y0:y0 + hh, xa:xb] = (176, 178, 176)
            img[y0:y0 + hh:6, xa:xb] *= 0.8
    img += _rausch(S, 7, 4)
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_tor(S=512, tor=(226, 104, 28), rahmen=(58, 61, 66), verglast=True):
    """Ein Hallentor-Feld: Kachel 5,0 m breit x 5,4 m hoch; Sektionaltor 4,0 x 4,5 m, darüber Blechsturz."""
    img = np.empty((S, S, 3), np.float32)
    img[:] = rahmen
    x0, x1 = int(S * 0.10), int(S * 0.90)
    y0 = int(S * (1 - 4.5 / 5.4))
    img[y0:, x0:x1] = tor
    n = 8
    hs = (S - y0) / n
    for i in range(n):
        ya = int(y0 + i * hs)
        img[ya:ya + 3, x0:x1] *= 0.62                                  # Sektionsfugen
        img[ya + 3:ya + 5, x0:x1] *= 1.10
    if verglast:                                                       # zwei Sektionen mit Fenstern
        for i in (2, 3):
            ya, yb = int(y0 + i * hs) + 9, int(y0 + (i + 1) * hs) - 6
            for j in range(5):
                xa = x0 + int((x1 - x0) * (j + 0.12) / 5)
                xb = x0 + int((x1 - x0) * (j + 0.88) / 5)
                img[ya:yb, xa:xb] = np.array([70, 92, 108]) * np.linspace(1.0, 0.75, yb - ya)[:, None, None]
    img[y0 - 5:y0, x0 - 5:x1 + 5] = (28, 30, 33)
    img[y0:, x0 - 5:x0] = (28, 30, 33)
    img[y0:, x1:x1 + 5] = (28, 30, 33)
    img[-6:, :] *= 0.6                                                 # Schmutzkante am Boden
    img += _rausch(S, 9, 5)
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_pv(S=512):
    """Photovoltaik: Kachel 3 x 3 Module (je ~1,0 x 1,6 m), schwarz mit feinem Zellraster."""
    img = np.empty((S, S, 3), np.float32)
    img[:] = (14, 16, 24)
    m = S // 3
    for i in range(0, S, m // 6):
        img[i:i + 1] = (30, 34, 48)
        img[:, i:i + 1] = (30, 34, 48)
    for i in range(3):
        img[i * m:i * m + 4] = (120, 124, 130)
        img[:, i * m:i * m + 4] = (120, 124, 130)
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_dach(S=512):
    """Extensiv begrüntes Flachdach mit Kiesrand-Flecken (Kachel 12 m)."""
    r = np.random.default_rng(21)
    from scipy import ndimage
    f = ndimage.gaussian_filter(r.random((S, S)), 14, mode="wrap")
    f = (f - f.min()) / (f.max() - f.min())
    a, b = np.array([104, 112, 74], np.float32), np.array([132, 116, 92], np.float32)
    img = a + (b - a) * f[..., None] + _rausch(S, 23, 16)
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_putz(S=256, col=(226, 224, 216)):
    img = np.empty((S, S, 3), np.float32)
    img[:] = col
    img += _rausch(S, 31, 8)
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- Geometrie
class Netz:
    """Sammelt Vierecke je (Meshname, Material); Punkte in UTM + Höhe."""

    def __init__(self):
        self.parts = {}

    def quad(self, name, mat, p, uv):
        P, T, U, n = self.parts.setdefault((name, mat), ([], [], [], [0]))
        p, uv = np.asarray(p, float), np.asarray(uv, float)
        P += [p, p]                                        # Rückseite mit eigenen Eckpunkten, sonst heben sich die Normalen auf
        U += [uv, uv]
        T.append(np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]) + n[0])   # beidseitig
        n[0] += 8

    def wand(self, name, mat, p0, p1, z0, z1, tw, th, vbase=None, u0=0.0):
        """Senkrechte Wand von p0 nach p1 (UTM), Textur tw x th m; v = 0 am Wandfuß (bzw. bei vbase)."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = float(np.linalg.norm(p1 - p0))
        vb = z0 if vbase is None else vbase
        self.quad(name, mat, [[*p0, z0], [*p1, z0], [*p1, z1], [*p0, z1]],
                  [[u0, -(z0 - vb) / th], [u0 + L / tw, -(z0 - vb) / th], [u0 + L / tw, -(z1 - vb) / th], [u0, -(z1 - vb) / th]])

    def torwand(self, name, pa, pb, z0, z1, vb, tor, wand, tor_w=5.0, tor_h=5.4, n_max=None):
        """Wand mit so vielen Torfeldern wie passen, Rest beidseits als geschlossene Wand -> Anzahl Tore."""
        pa, pb = np.asarray(pa, float), np.asarray(pb, float)
        L = float(np.linalg.norm(pb - pa))
        n = int(L // tor_w) if n_max is None else min(n_max, int(L // tor_w))
        rest, d = (L - n * tor_w) / 2, (pb - pa) / L
        if rest > 0.05:
            self.wand(name, wand, pa, pa + d * rest, z0, z1, 4.5, 3.6, vb)
            self.wand(name, wand, pb - d * rest, pb, z0, z1, 4.5, 3.6, vb)
        self.wand(name, tor, pa + d * rest, pb - d * rest, z0, z1, tor_w, tor_h, vb)
        return n

    def platte(self, name, mat, pts, z, tw):
        pts = np.asarray(pts, float)
        self.quad(name, mat, [[*q, z] for q in pts], (pts - pts[0]) / tw)

    def kasten(self, name, mats, ecken, z0, z1, tw, th, dach=None, vbase=None, boden=None):
        """Quader über 4 Ecken (gegen den Uhrzeigersinn); mats = Material je Seite (4) oder eines für alle."""
        ecken = np.asarray(ecken, float)
        if isinstance(mats, str):
            mats = [mats] * 4
        for i in range(4):
            if mats[i]:
                self.wand(name, mats[i], ecken[i], ecken[(i + 1) % 4], z0, z1, tw, th, vbase)
        if dach:
            self.platte(name.replace("1WALL_", ""), dach[0], ecken, z1, dach[1])
        if boden:
            self.platte(name.replace("1WALL_", ""), boden[0], ecken, z0, boden[1])


def _berufsfeuerwehr(m):
    o, a, b = BF_O, BF_A, BF_B
    p = lambda v, u: o + a * u + b * v
    z0 = BF_Z0 - 0.3
    ze, zt = BF_Z0 + BF_EG, BF_Z0 + BF_EG + BF_NOG * BF_OG
    nu, nv, L, W = BF_NOTCH_U, BF_NOTCH_V, BF_L, BF_W
    # --- Erdgeschoss (Halle): Tore an West- und Ostseite, Blech an den Stirnseiten
    n_tore = m.torwand("1WALL_fw_bf", p(0, L), p(0, nu), z0, ze, BF_Z0, "fw_tor", "fw_blech")     # Westseite (Hof)
    n_tore += m.torwand("1WALL_fw_bf", p(W, nu), p(W, L), z0, ze, BF_Z0, "fw_tor", "fw_blech")   # Ostseite (Ausfahrt)
    m.wand("1WALL_fw_bf", "fw_blech", p(W, L), p(0, L), z0, ze, 4.5, 3.6, BF_Z0)        # Nord
    m.wand("1WALL_fw_bf", "fw_band", p(0, nu), p(nv, nu), z0, ze, 4.5, BF_EG, BF_Z0)    # Süd (Eingang/Verwaltung)
    m.wand("1WALL_fw_bf", "fw_band", p(nv, nu), p(W, nu), z0, ze, 4.5, BF_EG, BF_Z0)    # Rückwand unter dem Riegel
    # --- Obergeschosse: Fensterbänder ringsum; der Südost-Vorsprung (u < nu) ist nur das oberste Geschoss (Riegel)
    ring = [p(0, nu), p(nv, nu), p(nv, 0), p(W, 0), p(W, L), p(0, L)]
    zr = zt - BF_OG                                                    # Unterkante des aufgeständerten Riegels
    for pa, pb, zu in ((p(0, L), p(0, nu), ze), (p(0, nu), p(nv, nu), ze), (p(nv, nu), p(nv, 0), zr),
                       (p(nv, 0), p(W, 0), zr), (p(W, 0), p(W, nu), zr), (p(W, nu), p(W, L), ze), (p(W, L), p(0, L), ze)):
        m.wand("fw_bf_og", "fw_band", pa, pb, zu, zt, 4.5, BF_OG, ze)
    m.wand("fw_bf_og", "fw_blech", p(nv, nu), p(W, nu), ze, zr, 4.5, 3.6, ze)           # Wand hinter dem Luftraum
    m.platte("fw_bf_og", "fw_beton", [p(nv, 0), p(W, 0), p(W, nu), p(nv, nu)], zr, 3.0)  # Untersicht
    # --- V-Stützen und Treppenturm unter dem Riegel
    for u in (2.0, 9.5):
        for v in (nv + 2.0, W - 2.0):
            for dv in (-1.6, 1.6):
                fuss, kopf = p(v, u), p(v + dv, u)
                q = 0.22
                e = np.array([[-q, -q], [q, -q], [q, q], [-q, q]])
                P = [[*(fuss + b * e[i, 0] + a * e[i, 1]), z0] for i in range(4)] + [[*(kopf + b * e[i, 0] + a * e[i, 1]), zr] for i in range(4)]
                for i in range(4):
                    j = (i + 1) % 4
                    m.quad("1WALL_fw_stuetze", "fw_beton", [P[i], P[j], P[4 + j], P[4 + i]], [[0, 0], [0.15, 0], [0.15, -2], [0, -2]])
    tt = [p(W - 7.0, 13.0), p(W - 2.5, 13.0), p(W - 2.5, nu), p(W - 7.0, nu)]
    m.kasten("1WALL_fw_bf", "fw_blech", tt, z0, zr, 4.5, 3.6, vbase=BF_Z0)
    # --- Dach
    m.platte("fw_bf_dach", "fw_dach", [p(0, nu), p(W, nu), p(W, L), p(0, L)], zt, 12.0)
    m.platte("fw_bf_dach", "fw_dach", [p(nv, 0), p(W, 0), p(W, nu), p(nv, nu)], zt, 12.0)
    att = 0.5                                                          # Attika
    for i in range(6):
        m.wand("fw_bf_og", "fw_blech", ring[i], ring[(i + 1) % 6], zt, zt + att, 4.5, 3.6, zt)
    m.platte("fw_bf_dach", "fw_pv", [p(nv + 1.5, 2.0), p(W - 1.5, 2.0), p(W - 1.5, 30.0), p(nv + 1.5, 30.0)], zt + 0.35, 4.0)
    for (v0, v1, u0, u1) in ((9.0, 15.0, 74.0, 90.0), (13.0, 17.0, 36.0, 52.0)):         # Lichthöfe (dunkle Fläche)
        m.platte("fw_bf_dach", "fw_glas", [p(v0, u0), p(v1, u0), p(v1, u1), p(v0, u1)], zt + 0.08, 4.0)
    # --- Schlauchturm: Scheibe an der Westseite, Südseite Photovoltaik
    v0, v1, u0, u1, h = BF_TURM
    te = [p(v0, u0), p(v1, u0), p(v1, u1), p(v0, u1)]
    zk = BF_Z0 + h
    m.wand("1WALL_fw_turm", "fw_pv", te[0], te[1], zt + att, zk, 3.0, 4.8, zt)          # Süd, über dem Dach
    m.wand("1WALL_fw_turm", "fw_blech", te[1], te[2], zt, zk, 4.5, 3.6, BF_Z0)
    m.wand("1WALL_fw_turm", "fw_blech", te[2], te[3], zt, zk, 4.5, 3.6, BF_Z0)
    m.wand("1WALL_fw_turm", "fw_blech", te[3], te[0], z0, zk, 4.5, 3.6, BF_Z0)          # West: vom Boden an sichtbar
    m.platte("fw_turm_dach", "fw_beton", te, zk, 3.0)
    return n_tore


def _erweiterungshalle(m):
    z0, z1 = BF_Z0 - 0.3, BF_Z0 + EH_H
    sw, se, ne, nw = EH                                                # Ostseite se -> ne zeigt zum Hof
    tor_w, n = 5.2, 12                                                 # zwölf Felder (Platz für zwölf Abrollbehälter)
    d = (ne - se) / np.linalg.norm(ne - se)
    rest = (np.linalg.norm(ne - se) - n * tor_w) / 2
    m.wand("1WALL_fw_eh", "fw_blech", se, se + d * rest, z0, z1, 4.5, 3.6, BF_Z0)
    m.wand("1WALL_fw_eh", "fw_tor_grau", se + d * rest, ne - d * rest, z0, BF_Z0 + 5.4, tor_w, 5.4, BF_Z0)
    m.wand("1WALL_fw_eh", "fw_blech", se + d * rest, ne - d * rest, BF_Z0 + 5.4, z1, 4.5, 3.6, BF_Z0)
    m.wand("1WALL_fw_eh", "fw_blech", ne - d * rest, ne, z0, z1, 4.5, 3.6, BF_Z0)
    for pa, pb in ((ne, nw), (nw, sw), (sw, se)):
        m.wand("1WALL_fw_eh", "fw_blech", pa, pb, z0, z1, 4.5, 3.6, BF_Z0)
    m.platte("fw_eh_dach", "fw_pv", [sw + (se - sw) * 0.12 + (nw - sw) * 0.03, se - (se - sw) * 0.12 + (ne - se) * 0.03,
                                    ne - (ne - nw) * 0.12 - (ne - se) * 0.03, nw + (ne - nw) * 0.12 - (nw - sw) * 0.03], z1 + 0.25, 4.0)
    m.platte("fw_eh_dach", "fw_blechdach", [sw, se, ne, nw], z1, 6.0)
    return n


def build():
    import textures
    from build import to_ac
    from dds import dds_bc1
    from kn5 import KN5
    from PIL import Image
    pv = paved()
    PAVED.write_bytes(shapely.to_wkb(pv))
    print(f"Hofbelag: {len(pv.geoms)} Flächen, {pv.area:.0f} m² -> {PAVED}")
    m = Netz()
    n1 = _berufsfeuerwehr(m)
    n2 = _erweiterungshalle(m)
    n3 = _handschuhsheim(m) if HSH is not None else 0
    k = KN5("feuerwache")
    bilder = {
        "fw_blech": lambda: _tex_blech(), "fw_band": lambda: _tex_band(), "fw_tor": lambda: _tex_tor(),
        "fw_tor_grau": lambda: _tex_tor(tor=(168, 172, 176), verglast=False), "fw_pv": lambda: _tex_pv(),
        "fw_dach": lambda: _tex_dach(), "fw_putz": lambda: _tex_putz(),
        "fw_tor_rot": lambda: _tex_tor(tor=(178, 32, 28), rahmen=(226, 224, 216)),
        "fw_band_hell": lambda: _tex_band(col=(226, 224, 216)),
    }
    flach = {"fw_beton": (150, 150, 146), "fw_glas": (40, 48, 56), "fw_blechdach": (120, 124, 128), "fw_ziegel": (150, 78, 60)}
    glanz = {"fw_pv": 0.6, "fw_glas": 0.5, "fw_band": 0.25, "fw_blech": 0.15, "fw_tor": 0.15}
    for (name, mat) in m.parts:
        if mat in k._mat_index:
            continue
        k.add_texture(f"{mat}.dds", dds_bc1(Image.fromarray(bilder[mat]())) if mat in bilder else textures.flat_dds(flach[mat]))
        k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.22, "ksDiffuse": 0.55, "ksSpecular": glanz.get(mat, 0.05),
                                           "ksSpecularEXP": 40.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": f"{mat}.dds"})
    ntri = 0
    for (name, mat), (P, T, U, _) in sorted(m.parts.items()):
        P = np.vstack(P)
        k.add_mesh(name, to_ac(P[:, 0], P[:, 1], P[:, 2]), np.vstack(T), mat, uv=np.vstack(U).astype(np.float32),
                   lod_out=LOD_OUT, cast_shadows=True)
        ntri += len(np.vstack(T))
    out = BUILD / "feuerwache.kn5"
    k.write(out)
    print(f"Feuerwachen: {n1} Tore Hauptbau, {n2} Tore Erweiterungshalle, {n3} Tore Handschuhsheim, {ntri} Dreiecke -> {out} "
          f"({out.stat().st_size / 1e3:.0f} kB)")


def _handschuhsheim(m):
    h = HSH
    zb, z0 = h["z0"], h["z0"] - 0.3
    ha, tr, an = (np.asarray(h[k], float) for k in ("halle", "trakt", "anbau"))
    z1 = zb + h["halle_h"]
    n = m.torwand("1WALL_fw_hsh", ha[0], ha[1], z0, z1, zb, "fw_tor_rot", "fw_putz", tor_w=5.0, tor_h=h["halle_h"], n_max=4)
    for i in (1, 2, 3):
        m.wand("1WALL_fw_hsh", "fw_putz", ha[i], ha[(i + 1) % 4], z0, z1, 3.0, 3.0, zb)
    m.platte("fw_hsh_dach", "fw_blechdach", ha, z1, 6.0)
    q = lambda s, t_: ha[0] + (ha[1] - ha[0]) * s + (ha[3] - ha[0]) * t_
    m.platte("fw_hsh_dach", "fw_pv", [q(0.25, 0.2), q(0.92, 0.2), q(0.92, 0.8), q(0.25, 0.8)], z1 + 0.25, 4.0)
    m.kasten("1WALL_fw_hsh", "fw_band_hell", tr, z0, zb + h["trakt_h"], 4.5, h["trakt_h"] / 2, dach=("fw_dach", 12.0), vbase=zb)
    m.kasten("1WALL_fw_hsh", "fw_putz", an, z0, zb + h["anbau_h"], 3.0, 3.0, dach=("fw_blechdach", 6.0), vbase=zb)
    return n


if __name__ == "__main__":
    build()
