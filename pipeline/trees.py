"""Bäume als Kreuz-Billboards: Standorte aus nDOM (LGL), Texturen aus dem DrivEarth-Baumatlas."""
import pickle
from functools import lru_cache

import numpy as np
import shapely
from rasterio import features
from rasterio import transform as rtf
from scipy import ndimage

import geo
from config import DATA

ATLAS = DATA / "import_assets" / "trees.dds"
S = 4096.0
CONIFER = [(k * 512, 0, 512, 1024) for k in range(8)]
DECID_TALL = [(k * 1024, 1024, 1024, 1024) for k in range(4)]
DECID_BROAD = [(k * 1024, 2048, 1024, 1024) for k in range(4)]
ROAD_CLEAR = 2.5          # m Mindestabstand Baum - Fahrbahnrand
MAX_ROAD_DIST = 120.0     # m: nur Bäume in Sichtweite modellierter Straßen
MIN_H = 3.0
# im Wald dichter, tiefer und mit Unterholz
FOREST_PEAK = 6           # Mindestabstand Baumspitzen im Wald (sonst 9)
FOREST_ROAD_DIST = 180.0  # m Sichttiefe in den Wald hinein (350 ergab 2,2 Mio. Bäume – zu viel)
FILL_STEP = 8.0           # Lückenfüller-Raster im Wald (wo nDOM hoch, aber keine Spitze in der Nähe)
BUSH_ROAD_DIST = 25.0     # Unterholz nur im Blickfeld der Straße
BUSH_STEP = 3.5


@lru_cache(None)
def _forests():
    p = DATA / "bdlm" / "vegwater.pkl"
    if not p.exists():
        return None, []
    d = pickle.load(open(p, "rb"))
    geoms = [shapely.from_wkb(w) for w, _ in d["forests"]]
    return shapely.STRtree(geoms), [v for _, v in d["forests"]]


# Bäume nach Höhenstufe und Art in eigene Materialien, damit die Konfiguration
# sie im Winter verschieden färben kann (Tal kahl-grau, Höhe Raureif). Gleiche Textur, gleiche Werte – im Sommer kein
# Unterschied. Stufe 0 Laub heißt weiter "trees".
STUFEN_M = (200.0, 260.0, 320.0)          # Grenzen in m ü. NN -> 4 Stufen


def mat_name(stufe, nadel):
    return "trees" if (stufe == 0 and not nadel) else f"trees_{'n' if nadel else 'l'}{stufe}"


def material(k):
    k.add_texture("trees.dds", ATLAS.read_bytes())
    for nadel in (False, True):
        for s in range(len(STUFEN_M) + 1):
            k.add_material(mat_name(s, nadel), "ksTree",
                           {"ksAmbient": 0.45, "ksDiffuse": 0.15, "ksSpecular": 0.0, "ksSpecularEXP": 10.0,
                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.3},
                           {"txDiffuse": "trees.dds"}, alpha_tested=True)


def aufteilen(P, I, N, UV):
    """Kachelnetz (je Baum 8 Ecken, 8 Dreiecke) -> [(Materialname, P, I, N, UV)] nach Höhenstufe und Laub/Nadel."""
    nb = len(P) // 8
    fuss = P[0::8, 1] + 0.3 + 100.0                      # AC-y = NN - 100, Fußpunkt liegt 0,3 m tiefer
    stufe = np.searchsorted(np.array(STUFEN_M), fuss)
    nadel = UV[0::8, 1] < 0.26                           # Nadelbäume: oberste Atlaszeile (v 0 … 0,25)
    out = []
    for s in range(len(STUFEN_M) + 1):
        for nd in (False, True):
            b = np.flatnonzero((stufe == s) & (nadel == nd))
            if not len(b):
                continue
            vi = (b[:, None] * 8 + np.arange(8)).ravel()
            ii = (np.arange(len(b))[:, None, None] * 8 + (I[:8] - 0)[None]).reshape(-1, 3)
            out.append((mat_name(s, nd), P[vi], ii, N[vi], UV[vi]))
    assert nb * 8 == len(P) and len(I) == nb * 8
    return out


def detect(ke, kn, road_mask, roofs2d, block_mask=None, road_clear=None):
    """-> Array (x, y, h, r) Baumspitzen in der Kachel.
    road_clear: Abstand je Pixel zur nächsten Fahrbahn AUCH jenseits der Kachelgrenze – sonst standen Bäume
    direkt an Straßen, die knapp in der Nachbarkachel liegen (Kronen über der Fahrbahn, Nachkontrolle Ortsstraßen)."""
    e0, n0 = ke * 1000, kn * 1000
    nd = geo._raw_tile(ke, kn, "ndom")
    if nd is None:
        return np.zeros((0, 6))
    nd = np.nan_to_num(nd, nan=0.0)
    tf = rtf.from_origin(e0, n0 + 1000, 1, 1)
    bmask = np.zeros((1000, 1000), bool)
    if len(roofs2d):
        bmask = features.rasterize(((shapely.Polygon(t), 1) for t in roofs2d), out_shape=(1000, 1000),
                                   transform=tf).astype(bool)
        bmask = ndimage.binary_dilation(bmask, iterations=2)
    veg = np.where(bmask, 0.0, nd)
    sm = ndimage.gaussian_filter(veg, 1.2)
    fmask = _forest_mask(ke, kn, tf)
    peak = (sm == ndimage.maximum_filter(sm, size=9)) & (sm > MIN_H)
    peak_f = (sm == ndimage.maximum_filter(sm, size=FOREST_PEAK)) & (sm > MIN_H) & fmask
    peak |= peak_f
    dist = ndimage.distance_transform_edt(~road_mask) if road_mask.any() else np.full(road_mask.shape, 1e9)
    clear = dist if road_clear is None else np.minimum(dist, road_clear)
    if block_mask is not None and block_mask.any():       # zusätzliche Sperrflächen (Feld-/Waldwege)
        clear = np.minimum(clear, ndimage.distance_transform_edt(~block_mask))
    reach = np.where(fmask, FOREST_ROAD_DIST, MAX_ROAD_DIST)
    peak &= (clear > ROAD_CLEAR) & (dist < reach)
    rr, cc = np.nonzero(peak)
    # Lückenfüller im Wald: Rasterpunkte mit hoher Vegetation ohne Baumspitze im Umkreis von 4 m
    rng = np.random.default_rng(ke * 31 + kn)
    gy, gx = np.mgrid[int(FILL_STEP / 2):1000:int(FILL_STEP), int(FILL_STEP / 2):1000:int(FILL_STEP)]
    gy = np.clip(gy + rng.integers(-2, 3, gy.shape), 0, 999)
    gx = np.clip(gx + rng.integers(-2, 3, gx.shape), 0, 999)
    near = ndimage.maximum_filter(peak.astype(np.uint8), size=9).astype(bool)
    fill = fmask[gy, gx] & (veg[gy, gx] > 6.0) & ~near[gy, gx] & (clear[gy, gx] > ROAD_CLEAR + 1)         & (dist[gy, gx] < 120.0)
    rr = np.r_[rr, gy[fill]]
    cc = np.r_[cc, gx[fill]]
    if len(rr) == 0:
        return np.zeros((0, 6))
    h = np.maximum(veg[rr, cc], MIN_H)
    x = e0 + cc + 0.5
    y = n0 + 1000 - rr - 0.5
    # Kronenradius: halber Abstand zum Nachbarbaum, begrenzt durch die Höhe
    from scipy.spatial import cKDTree
    if len(x) > 1:
        d, _ = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)
        nn = d[:, 1]
    else:
        nn = np.full(len(x), 12.0)
    rad = np.minimum(0.6 * nn, 0.42 * h)
    out = np.column_stack([x, y, h, np.clip(rad, 1.5, 8.0), clear[rr, cc], np.zeros(len(x))])
    # Unterholz (Kind 1): Büsche im Wald, nahe der Straße, nicht auf Wegen
    by, bx = np.mgrid[1:1000:int(BUSH_STEP), 1:1000:int(BUSH_STEP)]
    by = np.clip(by + rng.integers(-1, 2, by.shape), 0, 999)
    bx = np.clip(bx + rng.integers(-1, 2, bx.shape), 0, 999)
    ok = fmask[by, bx] & (clear[by, bx] > ROAD_CLEAR + 0.8) & (dist[by, bx] < BUSH_ROAD_DIST)         & (rng.random(by.shape) < 0.40)
    if ok.any():
        bh = rng.uniform(1.0, 2.6, int(ok.sum()))
        bxx = e0 + bx[ok] + 0.5
        byy = n0 + 1000 - by[ok] - 0.5
        out = np.vstack([out, np.column_stack([bxx, byy, bh, bh * 0.6, clear[by[ok], bx[ok]], np.ones(len(bh))])])
    return out


def _forest_mask(ke, kn, tf):
    tree, kinds = _forests()
    if tree is None:
        return np.zeros((1000, 1000), bool)
    tb = shapely.box(ke * 1000, kn * 1000, ke * 1000 + 1000, kn * 1000 + 1000)
    gs = [tree.geometries[i] for i in tree.query(tb)]
    if not gs:
        return np.zeros((1000, 1000), bool)
    return features.rasterize([(g, 1) for g in gs], out_shape=(1000, 1000), transform=tf).astype(bool)


def tile_geometry(ke, kn, road_mask, roofs2d, to_ac, block_mask=None, road_clear=None):
    """-> (P, I, N, UV) aller Bäume einer Kachel in AC-Koordinaten oder None."""
    T = detect(ke, kn, road_mask, roofs2d, block_mask, road_clear)
    if len(T):                                      # Sichtschneisen (sichtachsen.py)
        import sichtachsen
        T = T[sichtachsen.baeume_bleiben(T[:, 0], T[:, 1], geo.sample(T[:, 0], T[:, 1]) + T[:, 2])]
    if len(T) == 0:
        return None
    tree, kinds = _forests()
    conifer_share = np.zeros(len(T))
    if tree is not None:
        pi, gi = tree.query(shapely.points(T[:, :2]), predicate="within")
        share = {"1100": 0.05, "1200": 0.85, "1300": 0.45}
        conifer_share[pi] = [share.get(kinds[g], 0.2) for g in gi]
    rng = np.random.default_rng(ke * 7919 + kn)
    import gehweg_dz                                # ebene Gehwege – Fußpunkt auf gebaute Höhe
    zg = geo.sample(T[:, 0], T[:, 1]) + gehweg_dz.lookup(T[:, 0], T[:, 1])
    V, UV, N, I = [], [], [], []
    for (x, y, h, r, dd, kind), z, cs in zip(T, zg, conifer_share):
        if kind == 1:                                   # Busch: kleine breite Laubkarte
            cell = DECID_BROAD[rng.integers(4)]
            w = h * 1.4
        elif rng.random() < cs:
            cell = CONIFER[rng.integers(len(CONIFER))]
            w = h * 0.5
        else:
            cell = (DECID_BROAD if r / h > 0.32 else DECID_TALL)[rng.integers(4)]
            w = max(h * 0.85, 2 * r * 1.15)
        w = min(w, max(1.5, 2.0 * (dd - 1.0)))         # Karte reicht nie bis auf die Fahrbahn
        u0, v0, cw, ch = cell[0] / S, cell[1] / S, cell[2] / S, cell[3] / S
        a = rng.random() * np.pi
        base = len(V)
        for ang in (a, a + np.pi / 2):                      # zwei gekreuzte Karten
            dx, dy = np.cos(ang) * w / 2, np.sin(ang) * w / 2
            quad = [(x - dx, y - dy, z - 0.3), (x + dx, y + dy, z - 0.3), (x + dx, y + dy, z + h), (x - dx, y - dy, z + h)]
            V.extend(quad)
            UV.extend([(u0, v0 + ch), (u0 + cw, v0 + ch), (u0 + cw, v0), (u0, v0)])
            nx, ny = -np.sin(ang), np.cos(ang)
            N.extend([(nx * 0.3, ny * 0.3, 0.95)] * 4)       # weiches Licht: Normalen nach oben gekippt
            b = len(V) - 4
            I.extend([(b, b + 1, b + 2), (b, b + 2, b + 3), (b, b + 2, b + 1), (b, b + 3, b + 2)])
    V, UV, N, I = np.array(V), np.array(UV, np.float32), np.array(N), np.array(I)
    P = to_ac(V[:, 0], V[:, 1], V[:, 2])
    Nn = N / np.linalg.norm(N, axis=1, keepdims=True)
    Nac = np.column_stack([Nn[:, 0], Nn[:, 2], -Nn[:, 1]]).astype(np.float32)
    return P, I, Nac, UV, len(T)
