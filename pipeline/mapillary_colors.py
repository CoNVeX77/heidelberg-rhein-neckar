"""Fassadenfarben aus Mapillary-Straßenbildern (CC BY-SA 4.0) messen.

Token: Datei mapillary_token.txt im Projektordner (Client Token "MLY|...").
Ergebnis: data/mapillary/colors/<ke>_<kn>.npz  (bid, rgb) – wird von build.py übernommen.

python mapillary_colors.py test 477 5472     # eine Kachel + Kontrollbilder
python mapillary_colors.py all               # alle Kacheln mit Ortslage
"""
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import shapely
from PIL import Image, ImageDraw
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import lod2
from config import DATA, ROOT, tiles_1km
from geo import Field

OUT = DATA / "mapillary"
API = "https://graph.mapillary.com/images"
FIELDS = "id,computed_geometry,computed_rotation,camera_type,camera_parameters,thumb_256_url,width,height,captured_at"
TO_UTM = Transformer.from_crs(4326, 25832, always_xy=True)
TO_LL = Transformer.from_crs(25832, 4326, always_xy=True)
S = requests.Session()
S.headers["User-Agent"] = "ac-track-builder/1.0"


def token():
    return (ROOT / "mapillary_token.txt").read_text(encoding="utf-8").strip()


def fetch_images(e0, n0, tok, cell=250):
    """Bilder einer 1-km-Kachel (Metadaten), in 250-m-Zellen abgefragt, ausgedünnt."""
    cache = OUT / "meta" / f"{e0 // 1000}_{n0 // 1000}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    imgs = {}
    for x in range(e0, e0 + 1000, cell):
        for y in range(n0, n0 + 1000, cell):
            lo0, la0 = TO_LL.transform(x, y)
            lo1, la1 = TO_LL.transform(x + cell, y + cell)
            for attempt in range(4):
                try:
                    r = S.get(API, params=dict(access_token=tok, fields=FIELDS, limit=2000,
                                               bbox=f"{lo0},{la0},{lo1},{la1}"), timeout=60)
                    if r.status_code == 429:
                        time.sleep(20)
                        continue
                    r.raise_for_status()
                    break
                except requests.RequestException:
                    time.sleep(5 * (attempt + 1))
            else:
                continue
            for d in r.json().get("data", []):
                if "computed_geometry" in d and "computed_rotation" in d and d.get("thumb_256_url"):
                    imgs[d["id"]] = d
    # ausdünnen: je 8-m-Raster das neueste Bild
    best = {}
    for d in imgs.values():
        lon, lat = d["computed_geometry"]["coordinates"]
        x, y = TO_UTM.transform(lon, lat)
        d["x"], d["y"] = x, y
        k = (int(x // 8), int(y // 8))
        if k not in best or d.get("captured_at", 0) > best[k].get("captured_at", 0):
            best[k] = d
    res = list(best.values())
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(res))
    return res


def project(img, P, C):
    """Weltpunkte P (Nx3, ENU-Meter) -> Pixel (Nx2) im 256er-Thumbnail, NaN wenn unsichtbar."""
    R = Rotation.from_rotvec(img["computed_rotation"]).as_matrix()
    d = (R @ (P - C).T).T                    # Kamera: x rechts, y unten, z vorwärts
    w, h = img.get("width") or 4000, img.get("height") or 3000
    tw, th = 256, int(round(256 * h / w))
    out = np.full((len(P), 2), np.nan)
    if img.get("camera_type") in ("spherical", "equirectangular"):
        lon = np.arctan2(d[:, 0], d[:, 2])
        lat = np.arctan2(-d[:, 1], np.hypot(d[:, 0], d[:, 2]))
        out[:, 0] = (lon / (2 * np.pi) + 0.5) * tw
        out[:, 1] = (0.5 - lat / np.pi) * th
        return out, (tw, th)
    cp = img.get("camera_parameters") or [0.85, 0, 0]
    f, k1, k2 = (list(cp) + [0, 0])[:3]
    ok = d[:, 2] > 0.5
    xn, yn = d[ok, 0] / d[ok, 2], d[ok, 1] / d[ok, 2]
    r2 = xn * xn + yn * yn
    dist = 1 + k1 * r2 + k2 * r2 * r2
    s = max(tw, th)
    out[ok, 0] = tw / 2 + f * dist * xn * s
    out[ok, 1] = th / 2 + f * dist * yn * s
    inside = (out[:, 0] >= 2) & (out[:, 0] < tw - 2) & (out[:, 1] >= 2) & (out[:, 1] < th - 2)
    out[~inside] = np.nan
    return out, (tw, th)


def thumb(img):
    p = OUT / "thumbs" / f"{img['id']}.jpg"
    if p.exists():
        return Image.open(p).convert("RGB")
    for attempt in range(3):
        try:
            r = S.get(img["thumb_256_url"], timeout=60)
            r.raise_for_status()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(r.content)
            return Image.open(io.BytesIO(r.content)).convert("RGB")
        except requests.RequestException:
            time.sleep(3)
    return None


def good(rgb):
    r, g, b = rgb
    lum = 0.3 * r + 0.59 * g + 0.11 * b
    if lum < 40 or lum > 250:
        return False
    if g > r + 12 and g > b + 8:            # Vegetation
        return False
    if b > r + 20 and b > g + 5 and lum > 140:   # Himmel
        return False
    return True


def tile_colors(ke, kn, tok, debug=False):
    e0, n0 = ke * 1000, kn * 1000
    b = lod2.parse(ke, kn)
    nb = len(b["centers"])
    if nb == 0:
        return 0
    imgs = fetch_images(e0, n0, tok)
    if not imgs:
        return 0
    ground = Field(e0 - 60, n0 - 60, e0 + 1060, n0 + 1060, smooth=1.0)
    cxy = np.array([[d["x"], d["y"]] for d in imgs])
    cz = ground(cxy[:, 0], cxy[:, 1]) + 2.3
    C = np.column_stack([cxy, cz])
    kd = cKDTree(cxy)

    W, bid = b["walls"], b["wall_bid"]
    zmin = np.full(nb, np.inf)
    np.minimum.at(zmin, bid, W[:, :, 2].min(1))
    n = np.cross(W[:, 1] - W[:, 0], W[:, 2] - W[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    cen = W.mean(1)
    rel = cen[:, 2] - zmin[bid]
    cand = (area > 3) & (np.abs(n[:, 2]) < 0.2) & (rel > 4) & (rel < 12)
    samples = {}                                   # img-index -> Liste (bid, punkt)
    for i in np.where(cand)[0]:
        p = cen[i]
        idx = kd.query_ball_point(p[:2], 35)
        hits = 0
        for j in sorted(idx, key=lambda j: np.linalg.norm(cxy[j] - p[:2])):
            v = C[j] - p
            dd = np.linalg.norm(v)
            if dd < 6 or (n[i] @ v) / dd < 0.3:
                continue
            samples.setdefault(j, []).append((bid[i], p))
            hits += 1
            if hits >= 3:
                break
    if not samples:
        return 0
    with ThreadPoolExecutor(8) as ex:
        thumbs = dict(zip(samples.keys(), ex.map(lambda j: thumb(imgs[j]), samples.keys())))
    colors = {}
    for j, lst in samples.items():
        im = thumbs.get(j)
        if im is None:
            continue
        arr = np.asarray(im).astype(np.float32)
        P = np.array([p for _, p in lst])
        uv, (tw, th) = project(imgs[j], P, C[j])
        if arr.shape[1] != tw:
            continue
        dbg = ImageDraw.Draw(im) if debug else None
        for (bb, _), (u, v) in zip(lst, uv):
            if np.isnan(u):
                continue
            ui, vi = int(u), int(v)
            patch = arr[max(0, vi - 1):vi + 2, max(0, ui - 1):ui + 2].reshape(-1, 3)
            rgb = np.median(patch, 0)
            if good(rgb):
                colors.setdefault(int(bb), []).append((rgb, j))
            if dbg:
                dbg.ellipse([u - 2, v - 2, u + 2, v + 2], outline=(255, 0, 0))
        if debug:
            (OUT / "debug").mkdir(parents=True, exist_ok=True)
            im.save(OUT / "debug" / f"{ke}_{kn}_{imgs[j]['id']}.jpg")
    bids, rgbs = [], []
    for bb, cl in colors.items():
        if len(cl) >= 3 and len({j for _, j in cl}) >= 2:
            bids.append(bb)
            m = np.median(np.array([c for c, _ in cl]), 0)
            lum = 0.3 * m[0] + 0.59 * m[1] + 0.11 * m[2]
            rgbs.append(np.clip(m * min(1.5, max(1.0, 185 / max(lum, 1))), 0, 255))   # Schatten aufhellen
    (OUT / "colors").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "colors" / f"{ke}_{kn}.npz", bid=np.array(bids, int), rgb=np.array(rgbs).reshape(-1, 3))
    return len(bids)


def main():
    tok = token()
    if sys.argv[1] == "test":
        ke, kn = int(sys.argv[2]), int(sys.argv[3])
        print(f"{tile_colors(ke, kn, tok, debug=True)} Gebäude mit Farbe")
        return
    p = DATA / "bdlm" / "ortslage.wkb"
    ort = shapely.from_wkb(p.read_bytes())
    tiles = [(e, n) for e, n in tiles_1km() if ort.intersects(shapely.box(e * 1000, n * 1000, e * 1000 + 1000, n * 1000 + 1000))]
    tiles = [t for t in tiles if not (OUT / "colors" / f"{t[0]}_{t[1]}.npz").exists()]
    tiles.sort(key=lambda t: (t[0] - 477) ** 2 + (t[1] - 5474) ** 2)      # HD-Kern zuerst
    t0 = time.time()

    def job(t):
        try:
            return t, tile_colors(t[0], t[1], tok)
        except Exception as ex:  # noqa: BLE001
            return t, f"FEHLER {ex}"
    with ThreadPoolExecutor(10) as ex:
        for i, ((ke, kn), c) in enumerate(ex.map(job, tiles), 1):
            print(f"[{i}/{len(tiles)}] {ke}_{kn}: {c}  {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
