"""Höhenmodell- und Luftbildzugriff über 1-km-Kacheln."""
from functools import lru_cache
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
from PIL import Image
from scipy import ndimage

from config import DGM_DIR, DOP_DIR

Image.MAX_IMAGE_PIXELS = None
FALLBACK_H = 97.0   # Rheinebene, für Lücken außerhalb BW


DOM_DIR = DGM_DIR.parent / "dom"

# ---- Ersatzgelände für Zonen ohne DGM (Hessen, Rheinland-Pfalz). -------------------------------
# Vorher nutzten Gelände (nächster Pixel im Fenster bzw. 97 m bei leerem Fenster), Straßenprofil (Rand halten /
# Ringsuche) und Brücken (97 m) verschiedene Ersatzhöhen -> zerrissene Straßen (L 535, L 3410). Jetzt EIN globales
# Raster: 10-m-Mittel aller vorhandenen Kacheln, Lücken = nächster gültiger Wert, mit wachsendem Abstand zur
# Datenkante geglättet. `python geo.py fill` baut data/dgm_fill.npy (+ .json) – vor parallelen Bauten einmal ausführen.
FILL_CELL = 10
FILL_FILE = DGM_DIR.parent / "dgm_fill.npy"
_FILLG = None


def build_fill():
    import json
    import re
    tiles = {}
    for p in DGM_DIR.glob("*.npy"):
        m = re.fullmatch(r"(\d+)_(\d+)", p.stem)
        if m:
            tiles[(int(m.group(1)), int(m.group(2)))] = p
    e0, e1 = min(k[0] for k in tiles) - 2, max(k[0] for k in tiles) + 3
    n0, n1 = min(k[1] for k in tiles) - 2, max(k[1] for k in tiles) + 3
    c = 1000 // FILL_CELL
    g = np.full(((n1 - n0) * c, (e1 - e0) * c), np.nan, np.float32)          # Zeile 0 = Norden
    for (ke, kn), _ in tiles.items():
        t = _raw_tile(ke, kn)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                b = np.nanmean(t.reshape(c, FILL_CELL, c, FILL_CELL), axis=(1, 3))
        r0, c0 = (n1 - kn - 1) * c, (ke - e0) * c
        g[r0:r0 + c, c0:c0 + c] = b
    bad = np.isnan(g)
    d, idx = ndimage.distance_transform_edt(bad, return_distances=True, return_indices=True)
    near = g[tuple(idx)]
    far = ndimage.gaussian_filter(near, 30.0)                                # 300 m
    mid = ndimage.gaussian_filter(near, 6.0)                                 # 60 m
    dm = d * FILL_CELL
    t1 = np.clip(dm / 150.0, 0, 1)                                           # 0-150 m: nächster Wert -> 60-m-Glättung
    t2 = np.clip((dm - 150.0) / 600.0, 0, 1)                                 # 150-750 m: -> 300-m-Glättung
    f = near * (1 - t1) + mid * t1
    f = f * (1 - t2) + far * t2
    out = np.where(bad, f, g).astype(np.float32)
    np.save(FILL_FILE, out)
    FILL_FILE.with_suffix(".json").write_text(json.dumps(dict(e0=e0 * 1000, ytop=n1 * 1000, cell=FILL_CELL,
                                                              tiles=len(tiles), luecke=float(bad.mean()))))
    print(f"Ersatzgelände: {out.shape[1]}x{out.shape[0]} Zellen à {FILL_CELL} m aus {len(tiles)} Kacheln, "
          f"{bad.mean() * 100:.1f} % gefüllt -> {FILL_FILE}")


def fill_at(x, y):
    """Ersatzhöhe (bilinear aus dem globalen Füllraster) an Punkten; FALLBACK_H, falls das Raster fehlt."""
    global _FILLG
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if _FILLG is None:
        import json
        if not FILL_FILE.exists():
            _FILLG = False
        else:
            meta = json.loads(FILL_FILE.with_suffix(".json").read_text())
            _FILLG = (np.load(FILL_FILE, mmap_mode="r"), meta["e0"], meta["ytop"], meta["cell"])
    if _FILLG is False:
        return np.full(x.shape, FALLBACK_H, np.float32)
    a, e0, ytop, cell = _FILLG
    c = np.clip((x - e0) / cell - 0.5, 0, a.shape[1] - 1)
    r = np.clip((ytop - y) / cell - 0.5, 0, a.shape[0] - 1)
    return ndimage.map_coordinates(a, [r.ravel(), c.ravel()], order=1, mode="nearest").reshape(x.shape).astype(np.float32)


_nav_tiles = ContextVar("nav_tiles", default=None)


@contextmanager
def navi_tiles():
    # 1.852 aktive Kacheln plus Ränder, nur für den einzelnen Navi-Prozess.
    cache = lru_cache(maxsize=2048)(_read_tile)
    token = _nav_tiles.set(cache)
    try:
        yield cache
    finally:
        _nav_tiles.reset(token)
        cache.cache_clear()


def _raw_tile(ke, kn, src="dgm"):
    reader = _nav_tiles.get() if src == "dgm" else None
    return (reader or _normal_tiles)(ke, kn, src)


def _read_tile(ke, kn, src):
    p = {"dgm": DGM_DIR, "dom": DOM_DIR, "ndom": DGM_DIR.parent / "ndom"}[src] / f"{ke}_{kn}.npy"
    if not p.exists():
        return None
    t = np.load(p)
    if t.shape != (1000, 1000):              # Randkachel: auf 1x1 km auffüllen
        full = np.full((1000, 1000), np.nan, np.float32)
        full[:min(1000, t.shape[0]), :min(1000, t.shape[1])] = t[:1000, :1000]
        t = full
    return t


_normal_tiles = lru_cache(maxsize=256)(_read_tile)


def dgm_window(x0, y0, x1, y1, smooth=0.0, src="dgm", fill=True):
    """Liefert Raster (Zeile 0 = Norden, 1 m) für [x0,x1)x[y0,y1) in m, Lücken gefüllt.

    Rückgabe: (array, x_origin, y_top). Pixelmitte (r,c) = (x_origin + c + .5, y_top - r - .5)
    """
    x0, y0 = int(np.floor(x0)), int(np.floor(y0))
    x1, y1 = int(np.ceil(x1)), int(np.ceil(y1))
    out = np.full((y1 - y0, x1 - x0), np.nan, np.float32)
    for ke in range(x0 // 1000, (x1 - 1) // 1000 + 1):
        for kn in range(y0 // 1000, (y1 - 1) // 1000 + 1):
            t = _raw_tile(ke, kn, src)
            if t is None:
                continue
            tx0, ty1 = ke * 1000, kn * 1000 + 1000
            ax0, ax1 = max(x0, tx0), min(x1, tx0 + 1000)
            ay0, ay1 = max(y0, kn * 1000), min(y1, ty1)
            if ax0 >= ax1 or ay0 >= ay1:
                continue
            out[y1 - ay1:y1 - ay0, ax0 - x0:ax1 - x0] = t[ty1 - ay1:ty1 - ay0, ax0 - tx0:ax1 - tx0]
    bad = np.isnan(out)
    if not fill:
        return out, x0, y1
    if src == "dgm" and bad.any():           # globales Ersatzgelände statt nächstem Pixel / 97 m
        rr, cc = np.nonzero(bad)
        F = fill_at(x0 + cc + 0.5, y1 - rr - 0.5)
        if bad.all():
            out[rr, cc] = F
        else:                                 # an der Datenkante 30 m weich an den letzten echten Wert anschließen
            d, idx = ndimage.distance_transform_edt(bad, return_distances=True, return_indices=True)
            near = out[tuple(idx)][rr, cc]
            w = np.clip(1.0 - d[rr, cc] / 30.0, 0, 1)
            out[rr, cc] = w * near + (1 - w) * F
    elif bad.all():
        out[:] = FALLBACK_H
    elif bad.any():
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        out = out[tuple(idx)]
    if smooth > 0:
        out = ndimage.gaussian_filter(out, smooth)
    return out, x0, y1


def sample(x, y, src="dgm", nan=False):
    """Bilineare DGM-Abfrage für beliebige Punkte über Kachelgrenzen hinweg (ohne Fenster).
    nan=False: Lücken im DGM aus dem Ersatzgelände (fill_at), bei anderen Quellen FALLBACK_H."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    gx, gy = x - 0.5, y - 0.5
    i0, j0 = np.floor(gx).astype(np.int64), np.floor(gy).astype(np.int64)
    fx, fy = gx - i0, gy - j0

    def val(I, J):
        out = np.full(I.shape, np.nan, np.float32)
        ke, kn = I // 1000, J // 1000
        keys = ke * 100000 + kn
        for key in np.unique(keys):
            m = keys == key
            t = _raw_tile(int(key // 100000), int(key % 100000), src)
            if t is not None:
                out[m] = t[999 - (J[m] % 1000), I[m] % 1000]
        return out
    v00, v10 = val(i0, j0), val(i0 + 1, j0)
    v01, v11 = val(i0, j0 + 1), val(i0 + 1, j0 + 1)
    z = (v00 * (1 - fx) * (1 - fy) + v10 * fx * (1 - fy) + v01 * (1 - fx) * fy + v11 * fx * fy)
    if nan:
        return z
    if src == "dgm":
        bad = np.isnan(z)
        if bad.any():
            z = np.array(z, np.float32)
            z[bad] = fill_at(x[bad], y[bad])
        return z
    return np.where(np.isnan(z), FALLBACK_H, z)


class Field:
    """Bilineare Abfrage auf einem DGM-Fenster."""

    def __init__(self, x0, y0, x1, y1, smooth=0.0, src="dgm", fill=True):
        self.a, self.x0, self.ytop = dgm_window(x0, y0, x1, y1, smooth, src, fill)

    def __call__(self, x, y):
        c = np.asarray(x) - self.x0 - 0.5
        r = self.ytop - np.asarray(y) - 0.5
        return ndimage.map_coordinates(self.a, [r, c], order=1, mode="nearest", cval=np.nan)


def dop_tile(ke, kn, size):
    p = DOP_DIR / f"{ke}_{kn}.jpg"
    if not p.exists():
        return None
    im = Image.open(p).convert("RGB")
    if im.size[0] != size:
        im = im.resize((size, size), Image.LANCZOS)
    return im


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["fill"]:
        build_fill()
