"""Gelände- (DGM1) und Oberflächenmodell (DOM1) der Nachbarländer für die Kartenlücken laden.

Die Karte reicht im Westen nach Rheinland-Pfalz und im Norden/Osten nach Hessen; das LGL liefert dort nichts
(bisher: 10-m-Füllraster data/dgm_fill.npy, Brücken ohne DOM geschätzt).

Quellen (beide Datenlizenz Deutschland – Namensnennung – 2.0, Höhen DHHN2016, UTM32, 1-km-Kacheln als GeoTIFF):
  Rheinland-Pfalz  ©GeoBasis-DE / LVermGeoRP – https://geobasis-rlp.de/data/{dgm1,dom1}/current/ (Metalink-Liste)
  Hessen           © HVBG (Hessische Verwaltung für Bodenmanagement und Geoinformation) – gds.hessen.de,
                   Gemeinde-Pakete; per HTTP-Range werden nur die benötigten Kacheln aus dem ZIP gelesen.

Ablage NUR im Zwischenlager data/nachbar/{dgm,dom}/<ke>_<kn>.npy (1000x1000 float32, Zeile 0 = Norden, NaN = leer,
wie data/dgm). Die Bau-Eingangsdaten data/dgm, data/dom bleiben unberührt; das Einmischen macht
`python nachbar_download.py merge` (erst nach Ankündigung im MEMORY, danach `python geo.py fill`, `build.py prepare`).

python nachbar_download.py liste          # benötigte Kacheln zeigen
python nachbar_download.py rlp            # Rheinland-Pfalz laden
python nachbar_download.py hessen         # Hessen laden
python nachbar_download.py lgl            # beschnittene LGL-Randkacheln (dom/ndom) mit richtiger Lage neu laden
python nachbar_download.py pruefen        # Abdeckung + Höhenversatz an der Landesgrenze
python nachbar_download.py merge          # ins Bau-Verzeichnis einmischen (Sicherung der Teilkacheln)
"""
import hashlib
import io
import json
import re
import shutil
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import requests

from config import DATA, tiles_1km

OUT = DATA / "nachbar"
S = requests.Session()
S.headers["User-Agent"] = "ac-track-builder/1.0"
KM_RE = re.compile(r"_32_?(\d{3})_(\d{4})")
RLP = "https://geobasis-rlp.de/data/{p}/current/meta4/{p}_tif_07.meta4"
HE_BASE = "https://gds.hessen.de/downloadcenter/{d}/3D-Daten/"
HE_PROD = {"dgm": ("Digitales Geländemodell (DGM1)", "DGM1"), "dom": ("Digitales Oberflächenmodell (DOM1)", "DOM1")}
HE_GEM = [("Landkreis Bergstraße", g) for g in (
    "Gemarkung Michelbuch (gemeindefrei)", "Neckarsteinach", "Hirschhorn (Neckar)", "Abtsteinach", "Gorxheimertal",
    "Birkenau", "Wald-Michelbach", "Viernheim", "Lampertheim")] + [("Odenwaldkreis", "Oberzent")]


def _bad(a):
    a = np.asarray(a)
    return ~np.isfinite(a) | (a < -100)


def needed():
    """-> {(ke, kn): Anteil leerer Pixel} für alle Kartenkacheln ohne oder mit unvollständigem DGM."""
    out = {}
    for e, n in sorted(set(tiles_1km())):
        p = DATA / "dgm" / f"{e}_{n}.npy"
        if not p.exists():
            out[(e, n)] = 1.0
            continue
        f = float(_bad(np.load(p, mmap_mode="r")).mean())
        if f > 0.001:
            out[(e, n)] = f
    return out


def _to_grid(blob, e, n):
    """GeoTIFF-Bytes -> (1000, 1000) float32 mit NaN; prüft Lage und Raster."""
    import rasterio
    with rasterio.open(io.BytesIO(blob)) as src:
        t = src.transform
        if abs(t.a - 1) > 1e-6 or abs(t.e + 1) > 1e-6:
            raise ValueError(f"Rasterweite {t.a}/{t.e}")
        a = src.read(1).astype(np.float32)
        nod = src.nodata
        c0, r0 = round(t.c - e * 1000), round((n + 1) * 1000 - t.f)
    if nod is not None:
        a[a == np.float32(nod)] = np.nan
    a[_bad(a)] = np.nan
    g = np.full((1000, 1000), np.nan, np.float32)
    # Kachel kann um eine Pixelzeile überstehen (1001x1001, Gitterpunkte) oder versetzt sein
    h, w = a.shape
    rs, cs = max(0, -r0), max(0, -c0)
    rd, cd = max(0, r0), max(0, c0)
    hh, ww = min(h - rs, 1000 - rd), min(w - cs, 1000 - cd)
    if hh <= 0 or ww <= 0:
        raise ValueError(f"Kachel liegt nicht bei {e}_{n}: Ursprung {t.c}, {t.f}")
    g[rd:rd + hh, cd:cd + ww] = a[rs:rs + hh, cs:cs + ww]
    return g


def _store(kind, e, n, g):
    d = OUT / kind
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{e}_{n}.npy"
    if p.exists():                                     # zweite Quelle (Gemeindegrenze): Lücken ergänzen
        old = np.load(p)
        m = np.isnan(old)
        old[m] = g[m]
        g = old
    np.save(p, g)
    return float(np.isnan(g).mean())


def _log(src, kind, e, n, leer, name):
    f = OUT / "quellen.json"
    d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    d.setdefault(f"{kind}/{e}_{n}", []).append(dict(quelle=src, datei=name, leer=round(leer, 4), geladen=str(date.today())))
    f.write_text(json.dumps(d, ensure_ascii=False, indent=0), encoding="utf-8")


# ---------------------------------------------------------------- Rheinland-Pfalz
def rlp(need):
    ns = {"m": "urn:ietf:params:xml:ns:metalink"}
    for kind, prod in (("dgm", "dgm1"), ("dom", "dom1")):
        r = S.get(RLP.format(p=prod), timeout=300)
        r.raise_for_status()
        jobs = []
        for f in ET.fromstring(r.content).findall("m:file", ns):
            name = f.get("name")
            m = KM_RE.search(name)
            if not name.endswith(".tif") or not m:
                continue
            key = (int(m.group(1)), int(m.group(2)))
            if key in need and not (OUT / kind / f"{key[0]}_{key[1]}.npy").exists():
                jobs.append((key, name, f.find("m:url", ns).text.strip(), f.find("m:hash", ns).text.strip()))
        print(f"RLP {prod}: {len(jobs)} Kacheln zu laden", flush=True)

        def one(j):
            (e, n), name, url, sha = j
            for i in range(4):
                try:
                    b = S.get(url, timeout=300)
                    b.raise_for_status()
                    if hashlib.sha256(b.content).hexdigest() != sha:
                        raise ValueError("Prüfsumme stimmt nicht")
                    return (e, n), name, _to_grid(b.content, e, n), len(b.content)
                except Exception as ex:  # noqa: BLE001
                    if i == 3:
                        return (e, n), name, ex, 0
                    time.sleep(5 * (i + 1))

        tot = 0
        with ThreadPoolExecutor(4) as ex:
            for (e, n), name, g, size in ex.map(one, jobs):
                if isinstance(g, Exception):
                    print(f"  FEHLER {name}: {g!r}", flush=True)
                    continue
                tot += size
                _log("RLP", kind, e, n, _store(kind, e, n, g), name)
        print(f"RLP {prod}: {tot / 1e6:.0f} MB geladen", flush=True)


# ---------------------------------------------------------------- Hessen
class RangeFile(io.RawIOBase):
    """Datei-Objekt über HTTP-Range, damit zipfile nur Verzeichnis + gewünschte Einträge lädt."""
    BLOCK = 1 << 20

    def __init__(self, url):
        self.url, self.pos, self.cache, self.loaded = url, 0, {}, 0
        r = S.get(url, headers={"Range": "bytes=0-0"}, timeout=120)
        if r.status_code != 206:
            raise OSError(f"kein Teilabruf: {r.status_code}")
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            a, b = i * self.BLOCK, min((i + 1) * self.BLOCK, self.size) - 1
            for k in range(4):
                try:
                    r = S.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=300)
                    r.raise_for_status()
                    break
                except Exception:  # noqa: BLE001
                    if k == 3:
                        raise
                    time.sleep(5 * (k + 1))
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = r.content
            self.loaded += len(r.content)
        return self.cache[i]

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            i, o = divmod(self.pos, self.BLOCK)
            chunk = self._block(i)[o:o + n - len(out)]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def hessen(need, day=None):
    base = HE_BASE.format(d=day or date.today().strftime("%Y%m%d"))
    for kind, (folder, tag) in HE_PROD.items():
        tot = 0
        for kreis, gem in HE_GEM:
            url = base + urllib.parse.quote(f"{folder}/{kreis}/{gem} - {tag}.zip")
            try:
                rf = RangeFile(url)
                z = zipfile.ZipFile(rf)
            except Exception as ex:  # noqa: BLE001
                print(f"  HE {tag} {gem}: nicht lesbar ({ex!r})", flush=True)
                continue
            names = [i for i in z.infolist() if i.filename.lower().endswith((".tif", ".tiff"))]
            done = json.loads((OUT / "quellen.json").read_text(encoding="utf-8")) if (OUT / "quellen.json").exists() else {}
            hit = 0
            for info in names:
                m = KM_RE.search(info.filename)
                if not m:
                    continue
                e, n = int(m.group(1)), int(m.group(2))
                if (e, n) not in need:
                    continue
                if any(q["datei"] == f"{gem}/{info.filename}" for q in done.get(f"{kind}/{e}_{n}", [])):
                    continue
                try:
                    g = _to_grid(z.read(info), e, n)
                except Exception as ex:  # noqa: BLE001
                    print(f"  FEHLER {gem}/{info.filename}: {ex!r}", flush=True)
                    continue
                _log("HE", kind, e, n, _store(kind, e, n, g), f"{gem}/{info.filename}")
                hit += 1
            tot += rf.loaded
            print(f"  HE {tag} {gem}: {len(names)} Kacheln im Paket ({rf.size / 1e6:.0f} MB), {hit} übernommen, "
                  f"{rf.loaded / 1e6:.0f} MB geladen", flush=True)
        print(f"HE {tag}: {tot / 1e6:.0f} MB geladen", flush=True)


# ---------------------------------------------------------------- LGL-Randkacheln richtig einpassen
def odd_tiles():
    """Randkacheln, die download.do_dom als beschnittenes GeoTIFF OHNE Lage abgelegt hat (geo._raw_tile setzt sie
    oben links ein -> Oberflächen-/Objekthöhen dort um bis zu mehrere hundert Meter verschoben)."""
    out = []
    for kind in ("dom", "ndom"):
        for p in sorted((DATA / kind).glob("*.npy")):
            if np.load(p, mmap_mode="r").shape != (1000, 1000):
                e, n = map(int, p.stem.split("_"))
                out.append((kind, e, n))
    return out


def lgl_fix():
    """Betroffene 2-km-Pakete beim LGL neu laden und jede Kachel nach ihrer Georeferenz einpassen
    -> data/nachbar/lgl/{dom,ndom}/<ke>_<kn>.npy (Zwischenlager)."""
    todo = {}
    for kind, e, n in odd_tiles():
        if (OUT / "lgl" / kind / f"{e}_{n}.npy").exists():
            continue
        todo.setdefault((kind, e if e % 2 else e - 1, n - n % 2), []).append((e, n))
    tot = 0
    for (kind, be, bn), tiles in sorted(todo.items()):
        prod = kind + "1"
        r = S.get(f"https://opengeodata.lgl-bw.de/data/{prod}/{prod}_32_{be}_{bn}_2_bw.zip", timeout=600)
        if r.status_code != 200:
            print(f"  LGL {prod} {be}_{bn}: HTTP {r.status_code}", flush=True)
            continue
        tot += len(r.content)
        z = zipfile.ZipFile(io.BytesIO(r.content))
        for name in z.namelist():
            m = re.search(r"_32_(\d{3})_(\d{4})_1_", name)
            if not m or not name.endswith(".tif") or (int(m.group(1)), int(m.group(2))) not in tiles:
                continue
            e, n = int(m.group(1)), int(m.group(2))
            g = _to_grid(z.read(name), e, n)
            d = OUT / "lgl" / kind
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{e}_{n}.npy", g)
            old = np.load(DATA / kind / f"{e}_{n}.npy", mmap_mode="r")
            rr, cc = np.where(~np.isnan(g))
            print(f"  LGL {prod} {e}_{n}: alt {old.shape} oben links, richtig Zeilen {rr.min()}..{rr.max()}, "
                  f"Spalten {cc.min()}..{cc.max()}", flush=True)
    print(f"LGL: {tot / 1e6:.0f} MB geladen", flush=True)


def _old(kind, e, n):
    """Bisherige Bau-Kachel als (1000,1000) mit NaN; beschnittene Randkacheln nur in der berichtigten Fassung."""
    fx = OUT / "lgl" / kind / f"{e}_{n}.npy"
    if fx.exists():
        return np.load(fx)
    p = DATA / kind / f"{e}_{n}.npy"
    if not p.exists():
        return None
    a = np.load(p).astype(np.float32)
    if a.shape != (1000, 1000):
        return None
    a[_bad(a)] = np.nan
    return a


# ---------------------------------------------------------------- Prüfung / Einmischen
def pruefen(need):
    rows, off = [], []
    for kind in ("dgm", "dom"):
        got = cov = 0
        for (e, n), leer in need.items():
            p = OUT / kind / f"{e}_{n}.npy"
            if not p.exists():
                rows.append((kind, e, n, "FEHLT"))
                continue
            got += 1
            new = np.load(p)
            old_p = DATA / kind / f"{e}_{n}.npy"
            old = _old(kind, e, n)
            if old is not None:
                both = ~np.isnan(old) & ~np.isnan(new)
                if kind == "dgm" and both.sum() > 500:
                    d = new[both] - old[both]
                    off.append((e, n, int(both.sum()), float(np.median(d)), float(np.percentile(np.abs(d), 95))))
                rest = float((np.isnan(old) & np.isnan(new)).mean())
            else:
                rest = float(np.isnan(new).mean())
            cov += 1 - rest
            if rest > 0.02:
                rows.append((kind, e, n, f"noch {rest * 100:.0f} % leer"))
        print(f"{kind}: {got} von {len(need)} Kacheln vorhanden, mittlere Abdeckung danach {cov / max(len(need), 1) * 100:.1f} %")
    for r in rows:
        print("  ", *r)
    if off:
        print("Höhenvergleich an der Landesgrenze (Nachbar − BW, wo beide Daten haben):")
        for e, n, k, med, p95 in off:
            print(f"   {e}_{n}: {k} Pixel, Median {med:+.3f} m, 95 % unter {p95:.2f} m")
        print(f"   gesamt: Median der Mediane {np.median([o[3] for o in off]):+.3f} m")


def merge(need):
    bak = OUT / "vorher"
    for kind in ("dgm", "dom"):
        k = 0
        for (e, n) in need:
            p = OUT / kind / f"{e}_{n}.npy"
            if not p.exists():
                continue
            dst = DATA / kind / f"{e}_{n}.npy"
            new = np.load(p)
            if dst.exists():
                (bak / kind).mkdir(parents=True, exist_ok=True)
                if not (bak / kind / dst.name).exists():
                    shutil.copy2(dst, bak / kind / dst.name)
            old = _old(kind, e, n)
            if old is not None:
                m = np.isnan(old)
                old[m] = new[m]
                new = old
            if np.isnan(new).all():
                continue
            np.save(dst, new)
            k += 1
        print(f"{kind}: {k} Kacheln eingemischt (Sicherung der Teilkacheln: {bak / kind})")
    # Objekthöhe (nDOM) = Oberfläche − Gelände der Nachbarländer; berichtigte LGL-Randkacheln haben Vorrang
    keys = set(need) | {(e, n) for kind, e, n in odd_tiles() if kind == "ndom"}
    k = 0
    for e, n in sorted(keys):
        dst = DATA / "ndom" / f"{e}_{n}.npy"
        base = _old("ndom", e, n)
        a, b = OUT / "dom" / f"{e}_{n}.npy", OUT / "dgm" / f"{e}_{n}.npy"
        nd = np.clip(np.load(a) - np.load(b), 0, None) if a.exists() and b.exists() else None
        if base is None and nd is None:
            continue
        if base is None:
            base = nd
        elif nd is not None:
            m = np.isnan(base)
            base[m] = nd[m]
        if np.isnan(base).all():
            continue
        if dst.exists():
            (bak / "ndom").mkdir(parents=True, exist_ok=True)
            if not (bak / "ndom" / dst.name).exists():
                shutil.copy2(dst, bak / "ndom" / dst.name)
        np.save(dst, base.astype(np.float32))
        k += 1
    print(f"ndom: {k} Kacheln eingemischt")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "liste"
    cache = OUT / "bedarf.json"
    if cmd in ("liste", "rlp") or not cache.exists():
        need = needed()
        OUT.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([[e, n, f] for (e, n), f in need.items()]), encoding="utf-8")
    else:                                                # nach dem Einmischen wäre der Bedarf sonst leer
        need = {(e, n): f for e, n, f in json.loads(cache.read_text(encoding="utf-8"))}
    if cmd == "liste":
        print(len(need), "Kacheln:", sorted(need))
    elif cmd == "rlp":
        rlp(need)
    elif cmd == "hessen":
        hessen(need, sys.argv[2] if len(sys.argv) > 2 else None)
    elif cmd == "lgl":
        lgl_fix()
    elif cmd == "pruefen":
        pruefen(need)
    elif cmd == "merge":
        merge(need)
