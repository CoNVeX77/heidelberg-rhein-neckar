"""Fassadentypen (aus ALKIS-Gebäudefunktion), Farbpalette und prozedurale Texturen."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor
from scipy import ndimage

from dds import dds_bc1

PALETTE = np.array([
    (236, 233, 225),  # 0 weiß
    (234, 222, 192),  # 1 creme
    (232, 214, 150),  # 2 hellgelb
    (214, 172, 105),  # 3 ocker
    (222, 168, 140),  # 4 lachs
    (208, 192, 165),  # 5 beige
    (200, 200, 196),  # 6 hellgrau
    (150, 150, 148),  # 7 mittelgrau
    (85, 88, 92),     # 8 anthrazit
    (150, 170, 188),  # 9 blaugrau
    (190, 206, 168),  # 10 hellgrün
    (192, 118, 88),   # 11 terrakotta
    (152, 78, 58),    # 12 klinker
    (170, 102, 86),   # 13 roter Sandstein
    (128, 95, 70),    # 14 braun/Holz
    (215, 218, 222),  # 15 silber
], np.float32)

# Typ: (Achsbreite m, Geschosshöhe m)
CATS = {
    "res": (3.0, 3.0), "office": (3.5, 3.5), "industrial": (5.0, 5.0), "plain": (4.0, 3.0),
    "barn": (4.0, 4.0), "church": (2.0, 2.0), "parking": (5.0, 2.8), "shopgf": (4.0, 4.0),
    "math": (2.5, 3.8), "mathgf": (3.5, 4.0), "lab": (3.2, 3.5),
    "burgwall": (4.0, 3.0), "burghouse": (3.0, 3.0),
    "castle": (4.0, 4.5),
    "nsburg": (4.0, 4.0),                   # Burgen Neckarsteinach (ns_burgen.py), Bruchstein
}
GF_H = 4.0   # Höhe Laden-Erdgeschoss

DEFAULT_COLORS = {
    "res": ([0, 1, 2, 5, 6, 4, 3, 9, 10, 11, 12], [25, 20, 12, 10, 10, 7, 5, 4, 3, 2, 2]),
    "office": ([0, 6, 7, 8, 5, 9, 15], [25, 25, 12, 10, 10, 8, 10]),
    "industrial": ([6, 15, 9, 8, 10, 12, 0], [25, 25, 15, 10, 8, 7, 10]),
    "plain": ([0, 6, 5, 1, 7], [30, 25, 20, 15, 10]),
    "barn": ([14], [1]), "church": ([13], [1]), "parking": ([7], [1]), "castle": ([13], [1]),
}


def category(func):
    """ALKIS-Gebäudefunktion (z. B. '31001_1010') -> (Typ, Laden-EG?)."""
    if not func:
        return "res", False
    pre, _, code = func.partition("_")
    try:
        c = int(code)
    except ValueError:
        return "res", False
    if pre == "51007":
        return "castle", False                      # historische Bauwerke (Burg-/Stadtmauern)
    if pre != "31001":
        return "plain", False                       # Überdachungen, Bauwerke
    if c in (3031, 3038):
        return "castle", False                      # Schloss, Burg/Festung -> Sandstein-Quader
    if c in (1120, 1123):
        return "res", True
    if 1000 <= c < 1300:
        return "res", False
    if c in (1313, 1310, 1311, 1312, 2463, 2464, 2465):
        return "plain", False
    if c in (2460, 2461, 2462):
        return "parking", False
    if 2010 <= c <= 2019 or 2050 <= c <= 2089:
        return "office", True
    if 2020 <= c <= 2049 or 2090 <= c <= 2099:
        return "office", False
    if 2700 <= c <= 2799:
        return "barn", False
    if 2100 <= c <= 2699:
        return "industrial", False
    if c in (3041, 3042, 3043, 3045, 3046, 3047, 3048):
        return "church", False
    if c in (3210, 3211, 3220, 3221):
        return "industrial", False
    if 3000 <= c < 4000:
        return "office", False
    return "res", False


# Anzeigepalette: 16 Mess-/OSM-Farben -> 8 Materialfarben (weniger Meshes = mehr FPS)
DISPLAY = {0: 0, 1: 1, 2: 2, 3: 2, 4: 4, 5: 1, 6: 6, 7: 6, 8: 8, 9: 9, 10: 6, 11: 11, 12: 13, 13: 13,
           14: 11, 15: 6}


def display_color(ci):
    return DISPLAY.get(int(ci), int(ci))


def nearest_color(rgb):
    d = ((PALETTE - np.asarray(rgb, np.float32)) ** 2 * [0.3, 0.59, 0.11]).sum(1)
    return int(np.argmin(d))


def parse_osm_colour(s):
    s = s.strip().lower().replace(" ", "")
    alias = {"grey": "gray", "lightgrey": "lightgray", "darkgrey": "darkgray", "cream": "#ede1c2",
             "sandstone": "#aa6656", "brick": "#984e3a", "anthracite": "#55585c", "ochre": "#d6ac69"}
    s = alias.get(s, s)
    try:
        return nearest_color(ImageColor.getrgb(s))
    except ValueError:
        return None


def default_color(cat, seed):
    cols, w = DEFAULT_COLORS.get(cat, DEFAULT_COLORS["res"])
    w = np.cumsum(w) / np.sum(w)
    r = ((seed * 2654435761) % 10007) / 10007
    return cols[int(np.searchsorted(w, r))]


# ---------------------------------------------------------------- Texturen
def _noise(S, scales, seed):
    rng = np.random.default_rng(seed)
    out = np.zeros((S, S), np.float32)
    for sigma, amp in scales:
        n = ndimage.gaussian_filter(rng.standard_normal((S, S)).astype(np.float32), sigma, mode="wrap")
        out += amp * n / (n.std() + 1e-9)
    return out


def _glass(h, w, seed):
    g = np.linspace(75, 35, h)[:, None, None] * np.array([0.82, 0.92, 1.05])
    g = np.broadcast_to(g, (h, w, 3)).copy()
    g += _noise(max(h, w), [(3, 4)], seed)[:h, :w, None]
    return g


_ASSETS = Path(__file__).resolve().parent.parent / "data" / "import_assets"


@lru_cache(None)
def _base(name, S):
    """Grauwert-Struktur (Mittel 1.0) aus übernommener Textur, sonst None."""
    p = _ASSETS / f"{name}.png"
    if not p.exists():
        return None
    g = np.asarray(Image.open(p).convert("L").resize((S, S), Image.LANCZOS), np.float32)
    return g / max(g.mean(), 1.0)


@lru_cache(None)
def _brick(S):
    p = _ASSETS / "brick_red.png"
    return np.asarray(Image.open(p).convert("RGB").resize((S, S), Image.LANCZOS), np.float32) if p.exists() else None


def _sky_glass(h, w, seed, interior=0):
    """Glas mit Himmelsspiegelung (oben hell, unten dunkel) und angedeutetem Innenraum/Vorhang."""
    y = np.linspace(0, 1, h)[:, None]
    sky = (np.array([150, 170, 190]) * (1 - y[..., None]) + np.array([38, 44, 52]) * y[..., None])
    g = np.broadcast_to(sky, (h, w, 3)).astype(np.float32).copy()
    rng = np.random.default_rng(seed)
    xx = np.linspace(0, 1, w)[None, :]
    g *= (0.88 + 0.12 * np.sin(xx * 3.1 + rng.uniform(0, 3)))[..., None]       # schräge Spiegelung
    if interior == 1:                                                         # heller Vorhang oben
        g[: int(h * 0.30)] = g[: int(h * 0.30)] * 0.35 + np.array([205, 200, 188]) * 0.65
    elif interior == 2:                                                       # Gardine seitlich
        g[:, : int(w * 0.22)] = g[:, : int(w * 0.22)] * 0.4 + np.array([196, 190, 176]) * 0.6
        g[:, -int(w * 0.22):] = g[:, -int(w * 0.22):] * 0.4 + np.array([196, 190, 176]) * 0.6
    g += _noise(max(h, w), [(2, 3)], seed)[:h, :w, None]
    return g


def _window(img, S, x0, x1, y0, y1, wall, seed, interior=0, cross=True, shutter=None):
    """Gemaltes Fenster mit Tiefe: Faschen, Laibung mit Schatten, Rahmen, Sprossen, Fensterbank + Schlagschatten."""
    def px(v):
        return int(round(v * S))
    X0, X1, Y0, Y1 = px(x0), px(x1), px(y0), px(y1)
    b = max(2, S // 64)                                   # Faschenbreite
    img[Y0 - b:Y1 + b, X0 - b:X1 + b] = np.clip(wall * 1.10 + 6, 0, 255)          # Faschen (heller)
    img[Y0 - b:Y0 - b + 1, X0 - b:X1 + b] *= 0.85
    rv = max(3, S // 48)                                  # Laibung (Tiefe)
    img[Y0:Y1, X0:X1] = wall * 0.62                       # Laibung im Schatten
    img[Y0:Y0 + rv, X0:X1] = wall * 0.45                  # obere Laibung: Sturzschatten
    img[Y0:Y1, X1 - rv:X1] = wall * 0.78                  # rechte Laibung: Licht
    fx0, fx1, fy0, fy1 = X0 + rv, X1 - rv, Y0 + rv, Y1
    fr = max(2, S // 96)                                  # Rahmen
    img[fy0:fy1, fx0:fx1] = (236, 236, 232)
    img[fy0:fy0 + 1, fx0:fx1] = (150, 150, 148)
    gx0, gx1, gy0, gy1 = fx0 + fr, fx1 - fr, fy0 + fr, fy1 - fr
    img[gy0:gy1, gx0:gx1] = _sky_glass(gy1 - gy0, gx1 - gx0, seed, interior)
    if cross:                                             # Mittelpfosten + Kämpfer
        mx = (gx0 + gx1) // 2
        img[gy0:gy1, mx - fr // 2 - 1:mx + fr // 2 + 1] = (232, 232, 228)
        ky = gy0 + int((gy1 - gy0) * 0.30)
        img[ky - fr // 2:ky + fr // 2 + 1, gx0:gx1] = (232, 232, 228)
    sb = max(3, S // 64)                                  # Fensterbank
    img[Y1:Y1 + sb, X0 - b - 2:X1 + b + 2] = (196, 194, 188)
    img[Y1 + sb - 1:Y1 + sb, X0 - b - 2:X1 + b + 2] = (120, 118, 114)
    for k in range(S // 24):                              # weicher Schlagschatten unter der Bank
        a = 1 - 0.35 * (1 - k / (S // 24))
        img[Y1 + sb + k, X0 - b:X1 + b] *= a
    if shutter is not None:                               # Klappläden links/rechts
        sw = int((X1 - X0) * 0.42)
        for (a, c) in ((X0 - b - sw - 2, X0 - b - 2), (X1 + b + 2, X1 + b + sw + 2)):
            a, c = max(0, a), min(S, c)
            img[Y0 - b:Y1 + b, a:c] = shutter
            for yy in range(Y0 - b, Y1 + b, max(3, S // 80)):
                img[yy, a:c] *= 0.80


def _weathering(img, S, seed, amount=1.0):
    """Leichte Verschmutzung: Regenfahnen und Unterkante dunkler."""
    rng = np.random.default_rng(seed)
    streak = ndimage.gaussian_filter1d(rng.standard_normal(S).astype(np.float32), S / 64)
    streak = (streak - streak.min()) / (np.ptp(streak) + 1e-9)
    y = np.linspace(0, 1, S)[:, None]
    img *= (1 - amount * (0.05 * streak[None, :] * y + 0.06 * y ** 3))[..., None]


def _tex(cat, ci):
    if cat == "nsburg":                     # Bruchstein ohne Fenster (ns_burgen.textur)
        import ns_burgen
        return ns_burgen.textur()
    if cat in ("res", "office", "plain", "shopgf"):
        return _tex_v2(cat, ci)
    S = 256
    col = PALETTE[ci]
    img = np.zeros((S, S, 3), np.float32)
    img[:] = col
    stucco = _base("stucco_light", S)
    if cat in ("res", "office", "plain", "shopgf", "parking", "math", "mathgf", "lab", "burghouse") and stucco is not None:
        img *= (0.75 + 0.25 * stucco)[..., None]               # echte Putzstruktur
        if ci == 13 and _brick(S) is not None and cat == "res":
            img = _brick(S).copy()                             # Klinker/Rotsandstein -> Ziegel
    else:
        img += _noise(S, [(0.7, 4), (8, 3)], ci * 13 + len(cat))[..., None]

    def rect(y0, y1, x0, x1, val):
        img[int(y0 * S):int(y1 * S), int(x0 * S):int(x1 * S)] = val

    if cat == "burgroof":
        # Kleinteilige, verwitterte Biberschwanz-Ziegel.
        img[:] = (122, 71, 60)
        img += _noise(S, [(0.7, 5), (5, 4), (22, 2)], 453)[..., None]
        for row in range(16):
            y0 = row * S // 16
            img[y0:y0 + 2] *= .70
            shift = 8 if row % 2 else 0
            for x0 in range(shift, S, 16):
                img[y0:min(y0 + S // 16, S), x0:x0 + 1] *= .82
    elif cat == "burgwall":
        # Rustikaler roter Neckartäler Sandstein, mit versetzten Lagerfugen.
        rng = np.random.default_rng(421)
        img[:] = (151, 104, 88)
        img += _noise(S, [(0.8, 5), (6, 3), (28, 3)], 431)[..., None]
        rows = 10
        for row in range(rows):
            y0, y1 = row * S // rows, (row + 1) * S // rows
            img[y0:y0 + 2] *= .64
            step = S // 4
            shift = (step // 2) if row % 2 else 0
            for x0 in range(-shift, S, step):
                left, right = max(0, x0), min(S, x0 + step)
                img[y0+2:y1, left:right] += rng.uniform(-13, 13)
                if 0 <= x0 < S:
                    img[y0:y1, x0:min(x0+2,S)] *= .62
    elif cat == "burghouse":
        # Verputztes Haus im Burghof mit kleinen, gerahmten Fenstern.
        rect(.19, .75, .30, .70, (126, 83, 68))
        rect(.23, .71, .34, .66, (45, 49, 49))
        rect(.23, .71, .49, .51, (185, 174, 149))
        rect(.46, .48, .34, .66, (185, 174, 149))
        rect(.75, .78, .27, .73, (142, 101, 82))
    elif cat == "res":
        rect(0.20, 0.72, 0.28, 0.72, (232, 230, 225))
        img[int(.23 * S):int(.69 * S), int(.31 * S):int(.69 * S)] = _glass(int(.69 * S) - int(.23 * S),
                                                                            int(.69 * S) - int(.31 * S), 1)
        rect(0.23, 0.69, 0.495, 0.505, (225, 225, 220))
        rect(0.72, 0.75, 0.25, 0.75, col * 0.8)
        rect(0.975, 1.0, 0, 1, col * 0.75)
    elif cat == "office":
        rect(0.18, 0.78, 0, 1, (0, 0, 0))
        img[int(.18 * S):int(.78 * S)] = _glass(int(.78 * S) - int(.18 * S), S, 2)
        for x in (0.0, 0.5):
            rect(0.18, 0.78, x, x + 0.025, col * 0.7)
    elif cat == "math":
        # Heller Naturstein mit stehenden Fenstern statt Büro-Fensterband.
        rect(0.04, 0.065, 0, 1, col * 0.90)
        rect(0.12, 0.90, 0.31, 0.69, col * 0.68)
        h = int(.88 * S) - int(.14 * S)
        w = int(.67 * S) - int(.33 * S)
        img[int(.14 * S):int(.88 * S), int(.33 * S):int(.67 * S)] = _glass(h, w, 21)
        rect(0.14, 0.88, 0.49, 0.505, col * 0.7)
    elif cat == "mathgf":
        rect(0.08, 0.94, 0.08, 0.92, (70, 76, 79))
        h = int(.90 * S) - int(.12 * S)
        w = int(.90 * S) - int(.10 * S)
        img[int(.12 * S):int(.90 * S), int(.10 * S):int(.90 * S)] = _glass(h, w, 22)
        rect(0.08, 0.94, 0.49, 0.52, col * 0.65)
    elif cat == "lab":
        # Laborgebäude INF 582/583: helle Metallbänder und Fensterreihen.
        rect(0.08, 0.10, 0, 1, col * 0.75)
        rect(0.22, 0.76, 0.09, 0.91, (65, 72, 76))
        h = int(.73 * S) - int(.25 * S)
        w = int(.89 * S) - int(.11 * S)
        img[int(.25 * S):int(.73 * S), int(.11 * S):int(.89 * S)] = _glass(h, w, 23)
        rect(0.22, 0.76, 0.49, 0.515, col * 0.75)
    elif cat == "industrial":
        x = np.arange(S)
        rib = 0.85 + 0.15 * np.cos(x / S * 2 * np.pi * 24)
        img *= rib[None, :, None]
        rect(0.0, 0.02, 0, 1, col * 0.6)
    elif cat == "plain":
        rect(0.93, 1.0, 0, 1, col * 0.7)
    elif cat == "barn":
        x = np.arange(S)
        boards = 0.8 + 0.2 * ((x // 16) % 2) + 0.05 * np.sin(x)
        img *= boards[None, :, None]
        img[:, ::16] *= 0.55
    elif cat == "church":
        for r in range(4):
            y0 = r * S // 4
            img[y0:y0 + 3] *= 0.65
            off = (S // 4) if r % 2 else 0
            for c in range(0, S, S // 2):
                img[y0:y0 + S // 4, (c + off) % S:(c + off) % S + 3] *= 0.65
    elif cat == "castle":
        # Roter Sandstein: Quaderlagen (10 je Geschoss), Kreuzstockfenster mit Steingewände
        rng = np.random.default_rng(31)
        img *= np.float32([0.86, 0.80, 0.80])                      # dunkler, brauner als Palette
        course = S // 10
        for r in range(10):
            y0 = r * course
            x = -int(rng.integers(0, 40))
            while x < S:
                w = int(rng.integers(36, 80))
                a, b = max(0, x), min(S, x + w)
                img[y0:y0 + course, a:b] *= rng.uniform(0.84, 1.10)
                if x >= 0:
                    img[y0:y0 + course, x:x + 1] *= 0.80          # Stoßfuge
                x += w
            img[y0:y0 + 2] *= 0.84                                 # Lagerfuge
        img += _noise(S, [(0.6, 5)], 77)[..., None]
        rect(0.13, 0.79, 0.31, 0.69, col * 0.80)                    # Gewände
        h = int(.76 * S) - int(.16 * S)
        w = int(.66 * S) - int(.34 * S)
        img[int(.16 * S):int(.76 * S), int(.34 * S):int(.66 * S)] = _glass(h, w, 31) * 0.8
        rect(0.16, 0.76, 0.49, 0.51, col * 0.78)                    # Mittelpfosten
        rect(0.36, 0.385, 0.34, 0.66, col * 0.78)                   # Kämpfer
        rect(0.79, 0.83, 0.29, 0.71, col * 0.68)                    # Sohlbank
    elif cat == "parking":
        rect(0.30, 0.82, 0, 1, (40, 40, 42))
        rect(0.30, 0.82, 0.0, 0.04, col)
    elif cat == "shopgf":
        rect(0.0, 0.12, 0, 1, col)                                    # Putz oben
        rect(0.12, 0.26, 0, 1, (45, 48, 55))                          # Schildband
        rect(0.16, 0.22, 0.15, 0.85, (225, 225, 215))                 # Schrift-Andeutung
        rect(0.28, 0.93, 0.03, 0.97, (60, 62, 66))                    # Rahmen
        g = _glass(int(.91 * S) - int(.30 * S), int(.95 * S) - int(.05 * S), 3) * 0.9
        img[int(.30 * S):int(.91 * S), int(.05 * S):int(.95 * S)] = g
        rect(0.30, 0.91, 0.70, 0.72, (60, 62, 66))                    # Tür
        rect(0.93, 1.0, 0, 1, (110, 110, 112))                        # Sockel
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_v2(cat, ci):
    """512 px, Fenster mit gemalter Tiefe, Fensterbänke, Faschen,
    Verwitterung. Kachel = eine Fensterachse x ein Geschoss (CATS)."""
    S = 512
    col = PALETTE[ci].astype(np.float32)
    img = np.zeros((S, S, 3), np.float32)
    img[:] = col
    stucco = _base("stucco_light", S)
    if stucco is not None:
        img *= (0.80 + 0.20 * stucco)[..., None]
    img += _noise(S, [(0.6, 3), (10, 3)], ci * 17 + len(cat))[..., None]
    if cat == "res" and ci == 13 and _brick(S) is not None:
        img = _brick(S).copy()
    wall = img.copy()
    if cat == "res":
        style = ci % 3                                         # 0 Sprossenfenster, 1 mit Läden, 2 modern ohne Sprossen
        shutter = np.array([92, 104, 86]) if style == 1 else None
        img[S - S // 40:] *= 0.86                               # Geschossfuge/Gesims
        img[S - S // 40:S - S // 40 + 2] = np.clip(col * 1.15, 0, 255)
        _window(img, S, 0.31, 0.69, 0.22, 0.70, wall[S // 2, S // 2], ci * 3 + 1,
                interior=(ci % 3), cross=(style != 2), shutter=shutter)
        _weathering(img, S, ci + 5, 0.8)
    elif cat == "office":
        img[int(.20 * S):int(.80 * S)] = (70, 76, 82)          # Fensterband-Rahmen
        n = 3
        for i in range(n):
            x0, x1 = i / n + 0.012, (i + 1) / n - 0.012
            img[int(.22 * S):int(.78 * S), int(x0 * S):int(x1 * S)] = _sky_glass(
                int(.78 * S) - int(.22 * S), int(x1 * S) - int(x0 * S), ci * 7 + i, interior=(i % 3 == 1))
        img[int(.80 * S):int(.83 * S)] = col * 0.72             # Brüstungs-Schatten
        img[int(.18 * S):int(.20 * S)] = col * 1.08
        _weathering(img, S, ci + 9, 0.6)
    elif cat == "plain":
        _weathering(img, S, ci + 13, 1.4)
        img[int(.95 * S):] *= 0.80
    elif cat == "shopgf":
        sign = PALETTE[(ci * 5 + 3) % len(PALETTE)] * 0.55 + np.array([20, 22, 28])
        img[: int(.10 * S)] = wall[: int(.10 * S)]
        img[int(.10 * S):int(.24 * S)] = sign                    # Schild-/Markisenband
        img[int(.22 * S):int(.24 * S)] *= 0.6
        img[int(.14 * S):int(.20 * S), int(.18 * S):int(.82 * S)] = np.clip(sign * 2.4 + 60, 0, 255)
        img[int(.26 * S):int(.93 * S), int(.03 * S):int(.97 * S)] = (58, 60, 64)   # Rahmen
        g = _sky_glass(int(.90 * S) - int(.29 * S), int(.68 * S) - int(.06 * S), ci + 31, interior=0)
        img[int(.29 * S):int(.90 * S), int(.06 * S):int(.68 * S)] = g * 0.95
        img[int(.29 * S):int(.90 * S), int(.72 * S):int(.94 * S)] = _sky_glass(
            int(.90 * S) - int(.29 * S), int(.94 * S) - int(.72 * S), ci + 32) * 0.7            # Tür
        img[int(.58 * S):int(.60 * S), int(.74 * S):int(.80 * S)] = (190, 190, 186)            # Griff
        img[int(.26 * S):int(.29 * S)] *= 0.55                                             # Schatten unter Band
        img[int(.93 * S):] = (112, 112, 114)                                               # Sockel
        img[int(.93 * S):int(.935 * S)] = (150, 150, 152)
    return np.clip(img, 0, 255).astype(np.uint8)


@lru_cache(None)
def texture_dds(cat, ci):
    return dds_bc1(Image.fromarray(_tex(cat, ci)))


def material_name(cat, ci):
    return f"fac_{cat}_{ci}"


def ensure_material(k, cat, ci):
    name = material_name(cat, ci)
    tex = f"{name}.dds"
    k.add_texture(tex, texture_dds(cat, ci))
    spec = 0.25 if cat in ("office",) else 0.05
    k.add_material(name, "ksPerPixel",
                   {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": spec, "ksSpecularEXP": 20.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                   {"txDiffuse": tex})
    return name
