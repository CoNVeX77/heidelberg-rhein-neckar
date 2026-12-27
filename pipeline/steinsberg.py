"""Neue Steinsbergschule Sinsheim als eigenes Modell (steinsberg.kn5).

Sonderpädagogisches Bildungs- und Beratungszentrum des Rhein-Neckar-Kreises mit integrativem Kindergarten, Alte
Daisbacher Straße (Bau 2022–2024, Entwurf Rossmann + Partner, Einweihung Oktober 2024). Im Luftbild (vor Fertigstellung)
war noch die Baustelle zu sehen, das amtliche Gebäudemodell hatte nur Klötze plus Baucontainer.

Belegt (Projektseite/Fachartikel der Architekten, IngenieurGruppe Bauen, OSM, LoD2):
  * Umrisse: OSM 1391778019 (Schule), 1391778020 (Verbindungsbau), 1391778018 (Kindergarten, L-Form)
  * Schule zweigeschossig, Kindergarten eingeschossig, beide über die gemeinsame Basisebene (Stahlbeton) verbunden;
    die Eingänge von Schule und Kindergarten liegen auf der oberen Ebene; Hanglage bis 11 m Höhenunterschied
  * Brettsperrholz mit hinterlüfteter Holzlamellen-Fassade, Elementfenster mit Lamellen vor den Lüftungsflügeln,
    außenliegender Sonnenschutz, begrüntes Flachdach, zum Teil mit Photovoltaik
  * Höhen: LoD2-Dachhöhen 185,4 (Schule), 188,1 (Verbindungsbau), 186,7 m (Kindergarten); Wandfüße 176,4 / 180,7 m
ANNAHMEN (keine Quelle): Geschosshöhen (Basis 176,6 m, obere Ebene 181,0 m), Fensterraster und -größen, Farbe der
Lamellen, Glasfassade des Verbindungsbaus, Vordach am Kindergarten, Lage der Photovoltaik, Geländeterrasse auf der
oberen Ebene mit Böschungen (das Geländemodell zeigt noch den alten Hang), Stützmauer am Kindergartengarten,
Gestaltung der Außenflächen im Luftbild (Rasen, Pflaster, Spielflächen).

Bestandteile
  lod2_mask   LoD2-Klötze der Neubauten und drei Baucontainer entfallen (build.add_buildings)
  gelaende    obere Ebene als Terrasse 181,0 m, Böschung 1:1,5 zum alten Hang (flat_areas, keine Befestigung)
  paved       Schulparkplatz (OSM 1105163462) und Parkplatz Nord (1391455911) mit Fahrbahnphysik
  dop_patch   Baustelle im Luftbild übermalt: Rasen, Pflaster, Spielflächen (gezeichnet, kein Foto)
  build       Gebäude -> build/steinsberg.kn5; Zufahrten stehen in extra_wege.WAYS

Keine Fotos als Textur, keine Schriftzüge/Wappen – alle Texturen sind gezeichnet (PIL/numpy).

    python steinsberg.py       baut steinsberg.kn5, schreibt data/osm/steinsberg_paved.wkb + steinsberg_frei.wkb
Danach die Blöcke 491_5456 (und 491_5454 wegen der Zufahrten) neu bauen. Daten © OpenStreetMap-Mitwirkende (ODbL).
"""
import numpy as np
import shapely

from config import BUILD, OSM_DIR

LOD2_TILE = (491, 5456)
# Mittelpunkte der ersetzten LoD2-Körper: drei Neubauten + drei Baucontainer (3 m, ohne OSM-Gebäude)
LOD2_WEG = [(491174.0, 5456407.0), (491185.0, 5456431.0), (491170.0, 5456449.0),
            (491147.0, 5456452.0), (491151.0, 5456386.0), (491151.0, 5456364.0)]
BLOCK = (491, 5456)
LOD_OUT = 1500.0

SCHULE = [(491162.2, 5456386.7), (491190.1, 5456384.4), (491192.1, 5456421.8), (491174.8, 5456422.9),
          (491164.9, 5456423.5), (491163.8, 5456409.3), (491175.8, 5456408.7), (491175.4, 5456400.7),
          (491163.2, 5456401.6)]
VERBINDER = [(491174.8, 5456422.9), (491192.1, 5456421.8), (491193.5, 5456444.2), (491182.2, 5456445.1),
             (491181.4, 5456429.8), (491175.5, 5456430.3)]
KITA = [(491148.9, 5456432.4), (491175.5, 5456430.3), (491181.4, 5456429.8), (491182.2, 5456445.1),
        (491183.9, 5456478.5), (491169.0, 5456479.4), (491166.6, 5456446.4), (491150.7, 5456447.7)]
Z_BASIS, Z_OBEN = 176.6, 181.0
DACH = {"schule": 185.6, "verbinder": 188.1, "kita": 186.7}
SOCKEL = 0.35                                    # Betonsockel über Fußbodenhöhe

GELAENDE = [(491136.1, 5456356.3), (491199.2, 5456351.4), (491207.4, 5456484.6), (491142.8, 5456488.7)]  # OSM 1391432538
PARKPLATZ = [(491199.2, 5456351.4), (491258.5, 5456348.0), (491267.2, 5456480.0), (491207.4, 5456484.6)]  # OSM 1105163462
PARK_NORD = [(491135.7, 5456496.4), (491148.1, 5456495.9), (491149.2, 5456522.7), (491136.8, 5456523.3)]  # OSM 1391455911
OSTSTREIFEN = (491186.0, 5456380.0, 491212.0, 5456446.0)       # bleibt auf dem Hang (untere Ebene, Werkstätten)
TERRASSE_X1 = 491204.0                                         # Ostkante Kindergartengarten (Stützmauer)
BOESCHUNG_MAX = 12.0
PAVED = OSM_DIR / "steinsberg_paved.wkb"
FREI = OSM_DIR / "steinsberg_frei.wkb"


def _poly(p):
    return shapely.geometry.polygon.orient(shapely.Polygon(p), 1.0)


def bauten():
    return {"schule": _poly(SCHULE), "verbinder": _poly(VERBINDER), "kita": _poly(KITA)}


def lod2_mask(ke, kn, c):
    m = np.zeros(len(c), bool)
    if (ke, kn) == LOD2_TILE:
        for e, n in LOD2_WEG:
            m |= (np.abs(c[:, 0] - e) < 2.0) & (np.abs(c[:, 1] - n) < 2.0)
    return m


# ---------------------------------------------------------------- Gelände
_KERN = None


def kern():
    """Terrasse der oberen Ebene (ohne Schule, Verbindungsbau und Oststreifen)."""
    global _KERN
    if _KERN is None:
        b = bauten()
        g = shapely.Polygon(GELAENDE).intersection(shapely.box(491146.0, 5456390.0, TERRASSE_X1, 5456488.0))
        g = g.difference(shapely.box(*OSTSTREIFEN)).difference(b["schule"].buffer(0.05)).difference(b["verbinder"].buffer(0.05))
        _KERN = shapely.union_all([g, b["kita"]]).buffer(0)
    return _KERN


def _strassenraum():
    """Schulzufahrt Nord und Anschlüsse (OSM 223077362, 1391455917, 1391455932) samt 3 m Bankett."""
    import pickle
    import extra_wege
    W = {w["id"]: w for w in pickle.load(open(extra_wege.FILE, "rb"))}
    return shapely.union_all([shapely.LineString(W[i]["xy"]).buffer(extra_wege.WAYS[i] / 2 + 3.0)
                              for i in (223077362, 1391455917, 1391455932) if i in W])


def gelaende():
    """-> (Fläche, z(x, y)) für flat_areas: innen 181,0 m, außen Böschung 1:1,5 (höchstens 12 m) zum alten Hang."""
    import geo
    k = kern()
    b = bauten()
    reg = k.buffer(BOESCHUNG_MAX).intersection(shapely.box(0, 0, TERRASSE_X1, 1e8))
    reg = reg.difference(b["schule"]).difference(b["verbinder"]).difference(shapely.box(*OSTSTREIFEN))
    reg = reg.difference(shapely.Polygon(PARKPLATZ).buffer(1.0)).buffer(0)
    reg = reg.difference(_strassenraum()).buffer(0)                  # Zufahrten behalten ihr Hangprofil
    shapely.prepare(k)

    def z(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        d = shapely.distance(k, shapely.points(x, y))
        zn = geo.sample(x, y)
        dz = zn - Z_OBEN
        breite = np.clip(1.5 * np.abs(dz), 0.5, BOESCHUNG_MAX)
        w = np.clip(d / breite, 0.0, 1.0)
        w = w * w * (3 - 2 * w)
        return Z_OBEN + dz * w
    return reg, z


def paved():
    return shapely.MultiPolygon([shapely.Polygon(PARKPLATZ), shapely.Polygon(PARK_NORD)])


def frei():
    """Baumfrei: Gelände, Terrasse mit Böschung, Parkplätze."""
    reg, _ = gelaende()
    return shapely.union_all([shapely.Polygon(GELAENDE), reg, paved()]).buffer(0)


# ---------------------------------------------------------------- Luftbild
def _flaechen_dop():
    """Gemalte Flächen (Reihenfolge = Malreihenfolge): Rasen, Böschung, Pflaster, Spielflächen."""
    b = bauten()
    alle = shapely.union_all(list(b.values()))
    reg, _ = gelaende()
    baustelle = shapely.union_all([shapely.Polygon(GELAENDE), reg]).buffer(0)
    pfl = [
        shapely.LineString([(491124.9, 5456444.3), (491140.0, 5456437.0), (491147.0, 5456428.0), (491163.5, 5456426.0)]).buffer(1.6),
        shapely.LineString([(491131.4, 5456481.4), (491146.0, 5456483.0), (491166.0, 5456483.5)]).buffer(1.2),
        shapely.box(491153.0, 5456397.0, 491176.0, 5456430.5),                  # Eingangsplatz obere Ebene
        shapely.box(491186.0, 5456384.0, 491201.5, 5456446.0),                  # Andienung Ostseite (untere Ebene)
        shapely.box(491150.0, 5456377.0, 491200.0, 5456387.0),                  # Vorplatz Südseite (Basisebene)
        shapely.LineString([(491144.0, 5456352.0), (491150.0, 5456378.0)]).buffer(1.8),
        shapely.LineString([(491168.0, 5456446.0), (491168.0, 5456430.5)]).buffer(1.5),
    ]
    pflaster = shapely.union_all(pfl).intersection(baustelle).difference(alle)
    spiel = shapely.union_all([shapely.box(491152.0, 5456452.0, 491163.0, 5456462.0),      # Fallschutz Spielgeräte
                               shapely.Point(491157.0, 5456472.0).buffer(3.2)]).difference(alle)  # Sandkasten
    sand = shapely.Point(491157.0, 5456472.0).buffer(3.2)
    boeschung = reg.difference(kern().buffer(0.5))
    return baustelle, boeschung, pflaster, spiel, sand


def dop_patch(ke, kn, im):
    """Malt die Baustelle im Luftbild (Kachel ke/kn, Bild `im`, Zeile 0 = Norden) über."""
    if (ke, kn) != LOD2_TILE or im is None:
        return im
    from PIL import Image
    from rasterio import features
    from rasterio.transform import from_bounds
    from scipy import ndimage
    S = im.size[0]
    tf = from_bounds(ke * 1000.0, kn * 1000.0, ke * 1000.0 + 1000.0, kn * 1000.0 + 1000.0, S, S)
    a = np.asarray(im, np.float32).copy()
    r = np.random.default_rng(1956)
    px = 1000.0 / S

    def maske(g, rand=1.0):
        m = features.rasterize([g], out_shape=(S, S), transform=tf, all_touched=True).astype(np.float32)
        return np.clip(ndimage.gaussian_filter(m, rand / px), 0, 1)[..., None] if rand else m[..., None]

    def flaeche(farbe, streu, korn_m):
        f = ndimage.gaussian_filter(r.random((S, S)), max(0.6, korn_m / px))
        f = (f - f.mean()) / (f.std() + 1e-6)
        return np.array(farbe, np.float32) + f[..., None] * np.array(streu, np.float32) + r.normal(0, 4, (S, S, 1))

    baustelle, boeschung, pflaster, spiel, sand = _flaechen_dop()
    rasen = 0.7 * flaeche((104, 124, 70), (5, 6, 4), 0.6) + 0.3 * flaeche((104, 124, 70), (6, 7, 4), 3.0)
    a = a * (1 - (mb := maske(baustelle, 1.5))) + rasen * mb
    a = a * (1 - (m := maske(boeschung, 2.0))) + flaeche((112, 120, 74), (7, 7, 5), 0.7) * m
    pf = flaeche((138, 134, 126), (3, 3, 3), 0.6)
    a = a * (1 - (m := maske(pflaster, 0.5))) + pf * m
    a = a * (1 - (m := maske(spiel, 0.3))) + flaeche((150, 84, 60), (8, 6, 5), 0.8) * m
    a = a * (1 - (m := maske(sand, 0.3))) + flaeche((176, 160, 124), (6, 6, 5), 0.6) * m
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- Texturen
def _lamellen(H, W, Spx, seed):
    """Senkrechte Holzlamellen (6 cm Lamelle, 2 cm Fuge), Bild W x H m mit Spx px je m."""
    r = np.random.default_rng(seed)
    w, h = int(round(W * Spx)), int(round(H * Spx))
    img = np.empty((h, w, 3), np.float32)
    basis = np.array([186, 146, 104], np.float32)
    x = 0
    while x < w:
        lw = max(2, int(0.06 * Spx))
        f = 0.88 + 0.22 * r.random()
        grau = r.random() * 0.25                                 # vergraut ungleichmäßig
        col = basis * f * (1 - grau) + np.array([160, 152, 140]) * grau
        img[:, x:x + lw] = col
        img[:, x:x + 1] *= 1.12
        img[:, x + lw - 1:x + lw] *= 0.8
        x += lw
        img[:, x:x + max(1, int(0.02 * Spx))] = (70, 58, 46)
        x += max(1, int(0.02 * Spx))
    mas = np.linspace(0, 1, h)[:, None]
    img *= 0.97 + 0.06 * np.sin(mas * 23.0 + r.random() * 6)[..., None] * 0.5
    img += r.normal(0, 3.5, (h, w, 1))
    return img


def _glas(h, w, hell=1.0):
    g = np.empty((h, w, 3), np.float32)
    v = np.linspace(1.0, 0.68, h)[:, None]
    g[:] = (np.array([92, 112, 128]) * hell * v[..., None])
    g[: max(1, h // 3)] += 14
    return g


def _tex_fenster(var=0, H=4.4, W=3.6, Spx=256):
    """Ein Fassadenmodul: Lamellen, Elementfenster (1,9 x 2,3 m) mit Holzrahmen, daneben Lüftungsflügel hinter Lamellen;
    var = Stellung des außenliegenden Sonnenschutzes (0 offen, 1 halb, 2 fast ganz unten)."""
    img = _lamellen(H, W, Spx, 40 + var)
    s = Spx
    x0, x1 = int(0.35 * s), int(2.25 * s)                       # Glas
    xl0, xl1 = int(2.30 * s), int(2.80 * s)                     # Lüftungsflügel
    yb = int((H - 0.95) * s)                                    # Brüstungsoberkante (Zeile 0 = oben)
    yt = int((H - 0.95 - 2.30) * s)
    rah = int(0.07 * s)
    img[yt - rah:yb + rah, x0 - rah:xl1 + rah] = (176, 140, 100)            # Holzrahmen hell
    img[yt:yb, x0:x1] = _glas(yb - yt, x1 - x0)
    img[yt:yb, (x0 + x1) // 2 - 3:(x0 + x1) // 2 + 3] = (176, 140, 100)     # Pfosten
    lam = _lamellen((xl1 - xl0) / s, (yb - yt) / s, s, 77).transpose(1, 0, 2)      # liegende Lamellen
    lam = np.pad(lam, ((0, max(0, yb - yt - lam.shape[0])), (0, max(0, xl1 - xl0 - lam.shape[1])), (0, 0)), "edge")
    img[yt:yb, xl0:xl1] = lam[:yb - yt, :xl1 - xl0] * 0.9
    tief = int(0.12 * s)                                        # Laibung (Schatten oben/links)
    img[yt:yt + tief, x0:x1] *= 0.55
    img[yt:yb, x0:x0 + tief // 2] *= 0.7
    anteil = (0.0, 0.45, 0.85)[var]
    if anteil:
        hh = int((yb - yt) * anteil)
        img[yt:yt + hh, x0:x1] = (118, 120, 122)
        img[yt:yt + hh:5, x0:x1] *= 0.72
    img[yt - rah - int(0.12 * s):yt - rah, x0 - rah:xl1 + rah] = (70, 72, 74)   # Sonnenschutzkasten
    img[yb + rah:yb + rah + int(0.05 * s), x0 - rah - 6:xl1 + rah + 6] = (96, 98, 100)  # Fensterbank Blech
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_glatt(H=4.4, W=3.6, Spx=256):
    return np.clip(_lamellen(H, W, Spx, 40), 0, 255).astype(np.uint8)


def _tex_kita(H=4.45, W=3.0, Spx=256):
    """Kindergarten: bodentiefe Verglasung 2,5 x 2,9 m mit Holzrahmen und Kämpfer, darüber Lamellen."""
    img = _lamellen(H, W, Spx, 60)
    s = Spx
    x0, x1 = int(0.25 * s), int(2.75 * s)
    yb, yt = int((H - 0.15) * s), int((H - 3.05) * s)
    rah = int(0.08 * s)
    img[yt - rah:yb, x0 - rah:x1 + rah] = (176, 140, 100)
    img[yt:yb, x0:x1] = _glas(yb - yt, x1 - x0, 1.05)
    k = yt + int(0.6 * s)
    img[k:k + 6, x0:x1] = (176, 140, 100)                       # Kämpfer (Oberlicht)
    img[yt:yb, (x0 + x1) // 2 - 3:(x0 + x1) // 2 + 3] = (176, 140, 100)
    img[yt:yt + int(0.15 * s), x0:x1] *= 0.6
    img[yb:, :] = (150, 150, 146)                               # Sockelstreifen
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_pfosten(H=4.0, W=1.5, Spx=256):
    """Pfosten-Riegel-Fassade (Verbindungsbau): Raster 1,5 m, Riegel bei 1,0 m und Geschossdecke."""
    h, w = int(H * Spx), int(W * Spx)
    img = _glas(h, w, 1.08)
    d = (52, 54, 58)
    img[:, :6] = d
    img[:, -6:] = d
    img[:10] = d
    img[-int(0.18 * Spx):] = (40, 42, 46)
    img[int((H - 1.0) * Spx) - 3:int((H - 1.0) * Spx) + 3] = d
    return np.clip(img + np.random.default_rng(5).normal(0, 2, img.shape), 0, 255).astype(np.uint8)


def _tex_beton(S=512):
    """Sichtbeton, Schaltafeln 2,4 x 1,2 m mit Ankerlöchern (Kachel 2,4 x 2,4 m)."""
    r = np.random.default_rng(17)
    from scipy import ndimage
    f = ndimage.gaussian_filter(r.random((S, S)), 9, mode="wrap")
    img = np.array([178, 176, 170], np.float32) + (f[..., None] - 0.5) * 40 + r.normal(0, 4, (S, S, 1))
    h = S // 2
    for y in (0, h):
        img[y:y + 2] *= 0.75
        for x in (S // 8, 3 * S // 8, 5 * S // 8, 7 * S // 8):
            for yy in (y + h // 4, y + 3 * h // 4):
                img[yy - 3:yy + 3, x - 3:x + 3] *= 0.55
    img[:, :2] *= 0.78
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_gruen(S=512):
    """Extensive Dachbegrünung (Sedum, Kachel 6 m) mit Kiesstreifen am Rand."""
    r = np.random.default_rng(29)
    from scipy import ndimage
    f1 = ndimage.gaussian_filter(r.random((S, S)), 6, mode="wrap")
    f2 = ndimage.gaussian_filter(r.random((S, S)), 2, mode="wrap")
    f1 = (f1 - f1.min()) / (f1.max() - f1.min())
    a, b, c = np.array([118, 140, 74.]), np.array([164, 152, 88.]), np.array([150, 92, 76.])
    img = a + (b - a) * f1[..., None]
    rot = (f2 > np.quantile(f2, 0.9))[..., None]
    img = np.where(rot, img * 0.5 + c * 0.5, img) + r.normal(0, 7, (S, S, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_kies(S=256):
    r = np.random.default_rng(31)
    img = np.array([162, 158, 150], np.float32) + r.normal(0, 16, (S, S, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- Geometrie
def _dreiecke(m, name, mat, poly, z, tw):
    """Polygon (shapely) als ebene Fläche auf Höhe z, beidseitig."""
    P, T, U, n = m.parts.setdefault((name, mat), ([], [], [], [0]))
    for t in shapely.constrained_delaunay_triangles(poly).geoms:
        c = np.array(t.exterior.coords[:3], float)
        if not poly.buffer(0.01).contains(shapely.Point(c.mean(0))):
            continue
        p, uv = np.column_stack([c, np.full(3, z)]), c / tw
        uv = uv - np.floor(uv.min(axis=0))                 # ganze Kacheln abziehen: Weltkoordinaten sind für float32 zu grob
        P += [p, p]                                        # Rückseite mit eigenen Eckpunkten, sonst heben sich die Normalen auf
        U += [uv, uv]
        T.append(np.array([[0, 1, 2], [3, 5, 4]]) + n[0])
        n[0] += 6


def _module(m, name, pa, pb, z0, z1, vb, H, W, mats, glatt, seed):
    """Wand pa->pb mit Fassadenmodulen der Breite W (Material je Modul zufällig aus mats), Reste beidseits glatt."""
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    L = float(np.linalg.norm(pb - pa))
    if L < 0.05 or z1 <= z0:
        return 0
    d = (pb - pa) / L
    n = int(L // W)
    rest = (L - n * W) / 2
    r = np.random.default_rng(seed)
    if n == 0:
        m.wand(name, glatt, pa, pb, z0, z1, W, H, vb)
        return 0
    if rest > 0.02:
        m.wand(name, glatt, pa, pa + d * rest, z0, z1, W, H, vb)
        m.wand(name, glatt, pb - d * rest, pb, z0, z1, W, H, vb)
    for i in range(n):
        a = pa + d * (rest + i * W)
        m.wand(name, mats[int(r.integers(len(mats)))], a, a + d * W, z0, z1, W, H, vb)
    return n


def modell():
    import geo
    from feuerwache import Netz
    m = Netz()
    b = bauten()
    k = kern()
    info = {}
    nf = 0
    for key, poly in b.items():
        dach = DACH[key]
        ring = np.array(poly.exterior.coords)
        for i in range(len(ring) - 1):
            pa, pb = ring[i], ring[i + 1]
            L = float(np.linalg.norm(pb - pa))
            if L < 0.05:
                continue
            t = (pb - pa) / L
            nrm = np.array([t[1], -t[0]])                       # außen (Ring gegen den Uhrzeigersinn)
            mid = (pa + pb) / 2 + nrm * 0.4
            z_unten = None
            for k2, p2 in b.items():                            # Nachbarbau: Wand erst über dessen Attika
                if k2 != key and p2.contains(shapely.Point(mid)):
                    z_unten = DACH[k2] + 0.35
            seed = int(abs(pa[0] * 7 + pa[1] * 3)) % 10000
            name = f"1WALL_st_{key}"
            if z_unten is not None:
                if z_unten < dach + 0.35:
                    m.wand(name, "st_glatt", pa, pb, z_unten - 0.1, dach + 0.35, 3.6, 4.4, Z_BASIS)
                continue
            s = np.linspace(0, 1, max(2, int(L / 1.5) + 1))
            pts = pa + (pb - pa) * s[:, None] + nrm * 0.8
            zg = geo.sample(pts[:, 0], pts[:, 1])
            an_terr = k.buffer(0.3).contains(shapely.Point(mid))
            if an_terr:
                zg = np.minimum(zg, Z_OBEN)
            z_fuss = float(zg.min()) - 0.6
            # Sockel/Basis aus Beton
            z_sock = (Z_BASIS + SOCKEL) if key != "kita" else (Z_OBEN + SOCKEL)
            if z_fuss < z_sock:
                m.wand(name, "st_beton", pa, pb, z_fuss, z_sock, 2.4, 2.4, Z_BASIS)
            z_att = dach - 0.8
            if key == "schule":
                untere = z_sock
                nf += _module(m, name, pa, pb, untere, Z_OBEN, Z_BASIS, Z_OBEN - Z_BASIS, 3.6,
                              ["st_fenster0", "st_fenster1", "st_fenster2", "st_fenster0"], "st_glatt", seed)
                nf += _module(m, name, pa, pb, Z_OBEN, z_att, Z_OBEN, z_att - Z_OBEN, 3.6,
                              ["st_fensterO0", "st_fensterO1", "st_fensterO2", "st_fensterO0"], "st_glattO", seed + 1)
            elif key == "verbinder":
                m.wand(name, "st_pfosten", pa, pb, z_sock, Z_OBEN, 1.5, Z_OBEN - z_sock, z_sock)
                m.wand(name, "st_pfosten", pa, pb, Z_OBEN, z_att, 1.5, z_att - Z_OBEN, Z_OBEN)
            else:
                nf += _module(m, name, pa, pb, z_sock, z_att, z_sock, z_att - z_sock, 3.0,
                              ["st_kita"], "st_glattK", seed)
            m.wand(name, "st_glattA", pa, pb, z_att, dach + 0.35, 3.6, 1.15, z_att)       # Attika (Lamellen)
            # Attikaabdeckung Blech (0,3 m breit, waagrecht) + Innenseite der Brüstung
            inn = nrm * -0.3
            m.quad(f"st_{key}_dach", "st_blech", [[*pa, dach + 0.36], [*pb, dach + 0.36], [*(pb + inn), dach + 0.36], [*(pa + inn), dach + 0.36]],
                   [[0, 0], [L / 2, 0], [L / 2, 0.15], [0, 0.15]])
            m.wand(f"st_{key}_dach", "st_kies", pa + inn, pb + inn, dach, dach + 0.36, 2.0, 2.0, dach)
        # Dachfläche: Kiesstreifen + Begrünung, Photovoltaik
        innen = poly.buffer(-0.3, join_style="mitre")
        gruen = poly.buffer(-0.9, join_style="mitre")
        _dreiecke(m, f"st_{key}_dach", "st_kies", innen.difference(gruen), dach, 2.0)
        _dreiecke(m, f"st_{key}_dach", "st_gruen", gruen, dach + 0.02, 6.0)
        info[key] = round(poly.area)
    # Photovoltaik auf dem Schuldach (Südteil) und dem Kindergarten-Nordflügel: aufgeständerte Reihen
    npv = 0
    for key, (e0, n0, e1, n1) in (("schule", (491168.0, 5456387.5, 491189.0, 5456399.5)),
                                  ("schule", (491178.0, 5456401.5, 491189.5, 5456420.0)),
                                  ("kita", (491169.5, 5456450.0, 491182.0, 5456476.5))):
        z = DACH[key] + 0.15
        n = n0
        while n + 1.7 <= n1:
            m.quad(f"st_{key}_pv", "st_pv", [[e0, n, z], [e1, n, z], [e1, n + 1.7, z + 0.45], [e0, n + 1.7, z + 0.45]],
                   [[0, 0], [(e1 - e0) / 3.0, 0], [(e1 - e0) / 3.0, 0.567], [0, 0.567]])
            npv += 1
            n += 2.6
    # Vordach am Kindergarten-Eingang (Südseite Westflügel) mit zwei Stützen
    v0, v1 = np.array([491154.0, 5456431.95]), np.array([491162.0, 5456431.3])
    tq = (v1 - v0) / np.linalg.norm(v1 - v0)
    nq = np.array([tq[1], -tq[0]]) * 2.8
    zv = Z_OBEN + 3.0
    for zz, mat in ((zv + 0.25, "st_blech"), (zv, "st_untersicht")):
        m.quad("st_vordach", mat, [[*v0, zz], [*v1, zz], [*(v1 + nq), zz], [*(v0 + nq), zz]], [[0, 0], [2, 0], [2, 0.7], [0, 0.7]])
    for p0, p1 in ((v0, v1), (v1, v1 + nq), (v1 + nq, v0 + nq), (v0 + nq, v0)):
        m.wand("st_vordach", "st_blech", p0, p1, zv, zv + 0.25, 2.0, 0.25, zv)
    for p in (v0 + nq * 0.92 + tq * 0.4, v1 + nq * 0.92 - tq * 0.4):
        q = [p + np.array(o) for o in ((-0.06, -0.06), (0.06, -0.06), (0.06, 0.06), (-0.06, 0.06))]
        m.kasten("1WALL_st_stuetze", "st_blech", q, Z_OBEN - 0.2, zv, 0.5, 3.0)
    # Stützmauer an der Ostkante des Kindergartengartens (Hang zum Parkplatz liegt höher)
    ys = np.arange(5456446.5, 5456488.1, 2.0)
    zz = geo.sample(np.full(len(ys), TERRASSE_X1 + 2.2), ys)
    gpoly = shapely.Polygon(GELAENDE)
    for j in range(len(ys) - 1):
        top = max(zz[j], zz[j + 1]) + 0.15
        if top - Z_OBEN < 0.3:
            continue
        a = np.array([TERRASSE_X1 + 0.1, ys[j]])
        c = np.array([TERRASSE_X1 + 0.1, ys[j + 1]])
        if not gpoly.buffer(1.0).contains(shapely.Point((a + c) / 2)):
            continue
        q = [a, c, c + (0.35, 0), a + (0.35, 0)]
        m.kasten("1WALL_st_mauer", "st_beton", q, Z_OBEN - 0.6, top, 2.4, 2.4, dach=("st_beton", 2.4), vbase=Z_OBEN)
    info.update(fenster=nf, pv_reihen=npv)
    return m, info


# ---------------------------------------------------------------- Parkplatz-Markierung (nach dem Blockbau)
GASSEN = (254790219, 254790221, 254790222)     # Fahrgassen Nord-Süd, Buchten beiderseits senkrecht
QUER = 254790223                               # Quergasse (Buchten-Lücke)
BUCHT_B, BUCHT_L = 2.5, 5.0


def buchten():
    """-> Liste von Strichen (p, q) in UTM: Trennlinien und Kopflinien der Buchten."""
    import pickle
    import extra_wege
    W = {w["id"]: np.asarray(w["xy"], float) for w in pickle.load(open(extra_wege.FILE, "rb"))}
    breite = {i: extra_wege.WAYS[i] for i in W}
    park = shapely.Polygon(PARKPLATZ).buffer(-0.4)
    gassen = shapely.union_all([shapely.LineString(W[i]).buffer(breite[i] / 2 + 0.3, cap_style="flat")
                                for i in GASSEN + (QUER, 254790220, 254790224) if i in W])
    striche = []
    for gid in GASSEN:
        xy = W[gid]
        a, b = xy[0], xy[-1]
        L = float(np.linalg.norm(b - a))
        t = (b - a) / L
        for seite in (1.0, -1.0):
            nrm = np.array([-t[1], t[0]]) * seite
            off = breite[gid] / 2 + 0.4
            s = 6.0
            ok_alt = False
            while s + BUCHT_B <= L - 6.0:
                p0 = a + t * s + nrm * off
                box = shapely.Polygon([p0, p0 + t * BUCHT_B, p0 + t * BUCHT_B + nrm * BUCHT_L, p0 + nrm * BUCHT_L])
                ok = park.contains(box) and not box.intersects(gassen)
                if ok:
                    if not ok_alt:
                        striche.append((p0, p0 + nrm * BUCHT_L))
                    striche.append((p0 + t * BUCHT_B, p0 + t * BUCHT_B + nrm * BUCHT_L))
                    striche.append((p0 + nrm * BUCHT_L, p0 + t * BUCHT_B + nrm * BUCHT_L))
                ok_alt = ok
                s += BUCHT_B
    return striche


def linien(k):
    """Weiße Buchtenlinien auf der gebauten Fahrbahn (Block 491_5456 muss gebaut sein) -> Anzahl Buchten."""
    import teleports
    import textures
    import geo
    from build import to_ac
    st = buchten()
    k.add_texture("st_weiss.dds", textures.flat_dds((228, 228, 222)))
    k.add_material("st_weiss", "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.05, "ksSpecularEXP": 20.0,
                                              "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "st_weiss.dds"})
    V, Tr, fehl = [], [], 0
    for p, q in st:
        r = (q - p) / np.linalg.norm(q - p)
        s = np.array([-r[1], r[0]]) * 0.06
        n = max(1, int(np.ceil(np.linalg.norm(q - p) / 2.5)))
        for i in range(n):
            a, b = p + (q - p) * i / n, p + (q - p) * (i + 1) / n
            cs = (a - s, a + s, b + s, b - s)
            zs = [teleports.surface_height(c, float(geo.sample(np.array([c[0]]), np.array([c[1]]))[0])) for c in cs]
            if any(z is None for z in zs):
                fehl += 1
                continue
            base = len(V)
            V += [(c[0], c[1], z + 0.015) for c, z in zip(cs, zs)]
            Tr += [(base, base + 2, base + 1), (base, base + 3, base + 2)]
    if not V:
        print("  Buchtenlinien: keine Fahrbahn gefunden – Block 491_5456 mit dem Parkplatz gebaut?")
        return 0
    V, Tr = np.array(V), np.array(Tr)
    fn = np.cross(V[Tr[:, 1]] - V[Tr[:, 0]], V[Tr[:, 2]] - V[Tr[:, 0]])
    Tr[fn[:, 2] < 0] = Tr[fn[:, 2] < 0][:, ::-1]
    k.add_mesh("steinsberg_linien", to_ac(V[:, 0], V[:, 1], V[:, 2]), Tr, "st_weiss", cast_shadows=False, lod_out=400.0)
    print(f"  Buchtenlinien: {len(st)} Striche, {fehl} Stücke ohne Fahrbahn")
    return sum(1 for p, q in st if abs(np.linalg.norm(q - p) - BUCHT_L) < 0.01)


def build():
    import textures
    from build import to_ac
    from dds import dds_bc1
    from feuerwache import _tex_pv
    from kn5 import KN5
    from PIL import Image
    PAVED.write_bytes(shapely.to_wkb(paved()))
    FREI.write_bytes(shapely.to_wkb(frei()))
    m, info = modell()
    k = KN5("steinsberg")
    HU, HO = Z_OBEN - Z_BASIS, DACH["schule"] - 0.8 - Z_OBEN
    HK = DACH["kita"] - 0.8 - (Z_OBEN + SOCKEL)
    bilder = {
        "st_fenster0": lambda: _tex_fenster(0, HU), "st_fenster1": lambda: _tex_fenster(1, HU), "st_fenster2": lambda: _tex_fenster(2, HU),
        "st_fensterO0": lambda: _tex_fenster(0, HO), "st_fensterO1": lambda: _tex_fenster(1, HO), "st_fensterO2": lambda: _tex_fenster(2, HO),
        "st_glatt": lambda: _tex_glatt(HU), "st_glattO": lambda: _tex_glatt(HO), "st_glattK": lambda: _tex_glatt(HK, 3.0),
        "st_glattA": lambda: _tex_glatt(1.15), "st_kita": lambda: _tex_kita(HK), "st_pfosten": lambda: _tex_pfosten(),
        "st_beton": lambda: _tex_beton(), "st_gruen": lambda: _tex_gruen(), "st_kies": lambda: _tex_kies(), "st_pv": lambda: _tex_pv(),
    }
    flach = {"st_blech": (74, 76, 78), "st_untersicht": (196, 170, 132)}
    glanz = {"st_pv": 0.6, "st_pfosten": 0.45, "st_blech": 0.3, "st_kita": 0.2}
    for (name, mat) in m.parts:
        if mat in k._mat_index:
            continue
        if mat in bilder:
            im = Image.fromarray(bilder[mat]())
            if im.size[0] != im.size[1] or im.size[0] not in (256, 512, 1024):
                im = im.resize((1024, 1024) if max(im.size) > 600 else (512, 512), Image.LANCZOS)
            k.add_texture(f"{mat}.dds", dds_bc1(im))
        else:
            k.add_texture(f"{mat}.dds", textures.flat_dds(flach[mat]))
        k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.34, "ksDiffuse": 0.6, "ksSpecular": glanz.get(mat, 0.05),
                                           "ksSpecularEXP": 40.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": f"{mat}.dds"})
    ntri = 0
    for (name, mat), (P, T, U, _) in sorted(m.parts.items()):
        P = np.vstack(P)
        k.add_mesh(name, to_ac(P[:, 0], P[:, 1], P[:, 2]), np.vstack(T), mat, uv=np.vstack(U).astype(np.float32),
                   lod_out=LOD_OUT, cast_shadows=True)
        ntri += len(np.vstack(T))
    if (BUILD / "kn5" / f"block_{BLOCK[0]}_{BLOCK[1]}.kn5").exists():
        info["buchten"] = linien(k)
    out = BUILD / "steinsberg.kn5"
    k.write(out)
    print(f"Steinsbergschule: {info}, {ntri} Dreiecke -> {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    build()
