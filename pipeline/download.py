"""Lädt DGM1, DOP20 und LoD2 vom LGL Open GeoData Portal und verdichtet sie.

Datenquelle: LGL, www.lgl-bw.de, dl-de/by-2-0
Wiederaufnehmbar: fertige Kacheln werden übersprungen.
Aufruf: python download.py [dgm|dop|lod2 ...]
"""
import io
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from PIL import Image

from config import DATA, DGM_DIR, DOP_DIR, LOD2_DIR, RAW, tiles_2km

DOM_DIR = DATA / "dom"

BASE = "https://opengeodata.lgl-bw.de/data"
Image.MAX_IMAGE_PIXELS = None
S = requests.Session()
S.headers["User-Agent"] = "ac-track-builder/1.0"


def fetch(url, retries=4):
    for i in range(retries):
        try:
            r = S.get(url, timeout=300)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except Exception as ex:  # noqa: BLE001
            if i == retries - 1:
                raise
            time.sleep(5 * (i + 1))
    return None


KM_RE = re.compile(r"_32_(\d{3})_(\d{4})_1_")


def do_dgm(e, n):
    want = [DGM_DIR / f"{e+de}_{n+dn}.npy" for de in (0, 1) for dn in (0, 1)]
    if all(p.exists() for p in want) or (DGM_DIR / f"missing_{e}_{n}").exists():
        return "skip"
    blob = fetch(f"{BASE}/dgm/dgm1_32_{e}_{n}_2_bw.zip")
    if blob is None:
        (DGM_DIR / f"missing_{e}_{n}").touch()
        return "404"
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            if not name.endswith(".xyz"):
                continue
            m = KM_RE.search(name)
            ke, kn = int(m.group(1)), int(m.group(2))
            arr = np.loadtxt(io.BytesIO(z.read(name)), dtype=np.float64)
            grid = np.full((1000, 1000), np.nan, np.float32)
            # Pixelmitten: x = ke*1000 + 0.5 .. ; Zeile 0 = Norden
            col = np.floor(arr[:, 0] - ke * 1000).astype(int)
            row = 999 - np.floor(arr[:, 1] - kn * 1000).astype(int)
            ok = (col >= 0) & (col < 1000) & (row >= 0) & (row < 1000)
            grid[row[ok], col[ok]] = arr[ok, 2]
            np.save(DGM_DIR / f"{ke}_{kn}.npy", grid)
    return "ok"


def do_dop(e, n):
    want = [DOP_DIR / f"{e+de}_{n+dn}.jpg" for de in (0, 1) for dn in (0, 1)]
    if all(p.exists() for p in want) or (DOP_DIR / f"missing_{e}_{n}").exists():
        return "skip"
    blob = fetch(f"{BASE}/dop20/dop20rgb_32_{e}_{n}_2_bw.zip")
    if blob is None:
        (DOP_DIR / f"missing_{e}_{n}").touch()
        return "404"
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            if not name.endswith(".tif"):
                continue
            m = KM_RE.search(name)
            ke, kn = int(m.group(1)), int(m.group(2))
            img = Image.open(io.BytesIO(z.read(name))).convert("RGB")
            img = img.resize((2000, 2000), Image.LANCZOS)
            img.save(DOP_DIR / f"{ke}_{kn}.jpg", quality=90)
    return "ok"


def do_dop_hi(e, n, size=4096):
    """DOP20 in hoher Auflösung (ca. 24 cm/px) für Detailgebiete -> data/dop_hi/<km>.jpg"""
    out = DOP_DIR.parent / "dop_hi"
    out.mkdir(parents=True, exist_ok=True)
    want = [out / f"{e+de}_{n+dn}.jpg" for de in (0, 1) for dn in (0, 1)]
    if all(p.exists() for p in want):
        return "skip"
    blob = fetch(f"{BASE}/dop20/dop20rgb_32_{e}_{n}_2_bw.zip")
    if blob is None:
        return "404"
    Image.MAX_IMAGE_PIXELS = None
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            if not name.endswith(".tif"):
                continue
            m = KM_RE.search(name)
            ke, kn = int(m.group(1)), int(m.group(2))
            img = Image.open(io.BytesIO(z.read(name))).convert("RGB")
            img.resize((size, size), Image.LANCZOS).save(out / f"{ke}_{kn}.jpg", quality=92)
    return "ok"


def do_lod2(e, n):
    out = LOD2_DIR / f"LoD2_32_{e}_{n}_2_bw.zip"
    if out.exists() or (LOD2_DIR / f"missing_{e}_{n}").exists():
        return "skip"
    blob = fetch(f"{BASE}/lod2/LoD2_32_{e}_{n}_2_bw.zip")
    if blob is None:
        (LOD2_DIR / f"missing_{e}_{n}").touch()
        return "404"
    out.write_bytes(blob)
    return "ok"


def do_ndom(e, n):
    return do_dom(e, n, product="ndom1", outdir=DATA / "ndom")


def do_dom(e, n, product="dom1", outdir=None):
    """DOM1 (Oberfläche inkl. Brücken) bzw. nDOM1 (Objekthöhe) -> <dir>/<km>.npy wie DGM."""
    DOM_DIR = outdir or DATA / "dom"
    DOM_DIR.mkdir(parents=True, exist_ok=True)
    want = [DOM_DIR / f"{e+de}_{n+dn}.npy" for de in (0, 1) for dn in (0, 1)]
    if all(p.exists() for p in want) or (DOM_DIR / f"missing_{e}_{n}").exists():
        return "skip"
    blob = fetch(f"{BASE}/{product}/{product}_32_{e}_{n}_2_bw.zip")
    if blob is None:
        (DOM_DIR / f"missing_{e}_{n}").touch()
        return "404"
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            m = KM_RE.search(name)
            if not m:
                continue
            ke, kn = int(m.group(1)), int(m.group(2))
            if name.endswith(".xyz"):
                arr = np.loadtxt(io.BytesIO(z.read(name)), dtype=np.float64)
                grid = np.full((1000, 1000), np.nan, np.float32)
                col = np.floor(arr[:, 0] - ke * 1000).astype(int)
                row = 999 - np.floor(arr[:, 1] - kn * 1000).astype(int)
                ok = (col >= 0) & (col < 1000) & (row >= 0) & (row < 1000)
                grid[row[ok], col[ok]] = arr[ok, 2]
            elif name.endswith(".tif"):
                import rasterio
                with rasterio.open(io.BytesIO(z.read(name))) as src:
                    grid = src.read(1).astype(np.float32)[:1000, :1000]
            else:
                continue
            np.save(DOM_DIR / f"{ke}_{kn}.npy", grid)
    return "ok"


def bridge_blocks():
    """2-km-Blöcke mit Straßen- oder Bahnbrücken."""
    import pickle
    from config import OSM_DIR
    pts = []
    for f, key in (("roads.pkl", None), ("rail.pkl", "rails")):
        p = OSM_DIR / f
        if not p.exists():
            continue
        d = pickle.load(open(p, "rb"))
        for r in (d[key] if key else d):
            if r["bridge"]:
                pts.extend(r["xy"].tolist())
    out = set()
    for x, y in pts:
        ke, kn = int(x // 1000), int(y // 1000)
        e2 = ke if ke % 2 == 1 else ke - 1
        n2 = kn if kn % 2 == 0 else kn - 1
        out.add((e2, n2))
    return out


JOBS = {"dgm": (do_dgm, 6), "lod2": (do_lod2, 6), "dop": (do_dop, 4), "dom": (do_dom, 6), "ndom": (do_ndom, 6)}


def main():
    kinds = sys.argv[1:] or ["dgm", "lod2", "dop"]
    for d in (DGM_DIR, DOP_DIR, LOD2_DIR, RAW, DOM_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        tiles = list(tiles_2km())
        if kind == "dom":
            bb = bridge_blocks()
            tiles = [t for t in tiles if t in bb]
        fn, workers = JOBS[kind]
        t0 = time.time()
        stats = {}
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(fn, e, n): (e, n) for e, n in tiles}
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    res = f.result()
                except Exception as exc:  # noqa: BLE001
                    res = "err"
                    print(f"[{kind}] FEHLER {futs[f]}: {exc}", flush=True)
                stats[res] = stats.get(res, 0) + 1
                if i % 10 == 0 or i == len(tiles):
                    print(f"[{kind}] {i}/{len(tiles)} {stats} {time.time()-t0:.0f}s", flush=True)
    print("fertig")


if __name__ == "__main__":
    main()
