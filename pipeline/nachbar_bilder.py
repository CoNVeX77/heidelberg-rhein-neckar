"""Luftbild (DOP20) und Gebäude (LoD2) der Nachbarländer für die Kartenlücken laden.

Ergänzt nachbar_download.py (Gelände/Oberfläche).
Quellen (dl-de/by-2-0): Rheinland-Pfalz ©GeoBasis-DE / LVermGeoRP (geobasis-rlp.de), Hessen © HVBG (gds.hessen.de).

Ablage nur im Zwischenlager, die Bau-Eingangsdaten bleiben unberührt:
  data/nachbar/dop/<ke>_<kn>.jpg                     2000 px je km wie data/dop (aus 20-cm-Bild, LANCZOS, Qualität 90)
  data/nachbar/lod2/rlp/LoD2_32_<E>_<N>_2_RP.zip     CityGML 1.0 (AdV-Profil wie BW), 2-km-Kacheln, E und N gerade
  data/nachbar/lod2/he/<Gemeinde>-LoD2.zip           CityGML 1.0, eine Datei je Gemeinde

python nachbar_bilder.py rlp_dop | he_dop | rlp_lod2 | he_lod2 | pruefen
"""
import hashlib
import io
import json
import re
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np

from nachbar_download import KM_RE, OUT, RangeFile, S, _log

RLP_META = "https://geobasis-rlp.de/data/{p}/current/meta4/{f}_07.meta4"
HE_ROOT = "https://gds.hessen.de/downloadcenter/{d}/"
HE_DOP = "Luftbildinformationen/Digitale Orthophotos DOP20"
HE_DOP_GEM = [("Landkreis Bergstraße", g) for g in (
    "Gemarkung_Michelbuch_(gemeindefrei)", "Neckarsteinach", "Hirschhorn_(Neckar)", "Abtsteinach", "Gorxheimertal",
    "Birkenau", "Wald-Michelbach")] + [("Odenwaldkreis", "Oberzent")]
HE_LOD2 = "3D-Daten/3D-Gebäudemodelle/3D-Gebäudemodelle LoD2"
HE_LOD2_GEM = [("Landkreis Bergstrasse", g) for g in (
    "Michelbuch", "Neckarsteinach", "Hirschhorn (Neckar)", "Abtsteinach", "Gorxheimertal", "Birkenau",
    "Wald-Michelbach")] + [("Odenwaldkreis", "Oberzent")]


def _need():
    return {(e, n) for e, n, f in json.loads((OUT / "bedarf.json").read_text(encoding="utf-8"))}


def _rlp_files(prod, fname, ext, need):
    """Metalink -> [(be, bn, name, url, sha, size)] der 2-km-Kacheln (E, N gerade), die Bedarfskacheln enthalten."""
    ns = {"m": "urn:ietf:params:xml:ns:metalink"}
    r = S.get(RLP_META.format(p=prod, f=fname), timeout=300)
    r.raise_for_status()
    want = {(e - e % 2, n - n % 2) for e, n in need}
    out = []
    for f in ET.fromstring(r.content).findall("m:file", ns):
        name = f.get("name")
        m = re.search(r"_32_(\d{3})_(\d{4})_2_", name)
        if name.endswith(ext) and m and (int(m.group(1)), int(m.group(2))) in want:
            out.append((int(m.group(1)), int(m.group(2)), name, f.find("m:url", ns).text.strip(),
                        f.find("m:hash", ns).text.strip(), int(f.find("m:size", ns).text)))
    return sorted(out)


def _get_checked(url, sha):
    for i in range(4):
        try:
            b = S.get(url, timeout=900)
            b.raise_for_status()
            if sha and hashlib.sha256(b.content).hexdigest() != sha:
                raise ValueError("Prüfsumme stimmt nicht")
            return b.content
        except Exception:  # noqa: BLE001
            if i == 3:
                raise
            time.sleep(10 * (i + 1))


def _save_dop(img, e, n):
    from PIL import Image
    d = OUT / "dop"
    d.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").resize((2000, 2000), Image.LANCZOS).save(d / f"{e}_{n}.jpg", quality=90)


def rlp_dop(need):
    import rasterio
    from PIL import Image
    files = [f for f in _rlp_files("dop20rgb", "dop20rgb_jp2", ".jp2", need)
             if any((f[0] + de, f[1] + dn) in need and not (OUT / "dop" / f"{f[0] + de}_{f[1] + dn}.jpg").exists()
                    for de in (0, 1) for dn in (0, 1))]
    print(f"RLP DOP20: {len(files)} Bilder, {sum(f[5] for f in files) / 1e6:.0f} MB", flush=True)

    def load(f):
        try:
            return f, _get_checked(f[3], f[4])
        except Exception as ex:  # noqa: BLE001
            return f, ex

    with ThreadPoolExecutor(2) as ex:
        for (be, bn, name, *_), blob in ex.map(load, files):
            if isinstance(blob, Exception):
                print(f"  FEHLER {name}: {blob!r}", flush=True)
                continue
            with rasterio.open(io.BytesIO(blob)) as src:
                t = src.transform
                if abs(t.a - 0.2) > 1e-6 or round(t.c) != be * 1000 or round(t.f) != (bn + 2) * 1000 or src.count < 3:
                    print(f"  FEHLER {name}: unerwartete Lage {t.c}, {t.f}, {t.a}, Kanäle {src.count}", flush=True)
                    continue
                a = src.read([1, 2, 3])
            for de in (0, 1):
                for dn in (0, 1):
                    e, n = be + de, bn + dn
                    if (e, n) in need:
                        r0 = (1 - dn) * 5000
                        part = np.ascontiguousarray(np.moveaxis(a[:, r0:r0 + 5000, de * 5000:de * 5000 + 5000], 0, 2))
                        _save_dop(Image.fromarray(part), e, n)
                        _log("RLP", "dop", e, n, 0.0, name)
            print(f"  {name} ok", flush=True)


def he_dop(need, day=None):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    base = HE_ROOT.format(d=day or date.today().strftime("%Y%m%d"))
    for kreis, gem in HE_DOP_GEM:
        url = base + urllib.parse.quote(f"{HE_DOP}/{kreis}/{gem}-DOP20.zip")
        try:
            rf = RangeFile(url)
            z = zipfile.ZipFile(rf)
        except Exception as ex:  # noqa: BLE001
            print(f"  HE DOP20 {gem}: nicht lesbar ({ex!r})", flush=True)
            continue
        hit = 0
        for info in z.infolist():
            m = KM_RE.search(info.filename)
            if not m or not info.filename.lower().endswith(".jpg"):
                continue
            e, n = int(m.group(1)), int(m.group(2))
            if (e, n) not in need or (OUT / "dop" / f"{e}_{n}.jpg").exists():
                continue
            img = Image.open(io.BytesIO(z.read(info)))
            if img.size[0] != img.size[1]:
                print(f"  FEHLER {info.filename}: Größe {img.size}", flush=True)
                continue
            _save_dop(img, e, n)
            _log("HE", "dop", e, n, 0.0, f"{gem}/{info.filename}")
            hit += 1
        print(f"  HE DOP20 {gem}: Paket {rf.size / 1e6:.0f} MB, {hit} Kacheln übernommen, "
              f"{rf.loaded / 1e6:.0f} MB geladen", flush=True)


def rlp_lod2(need):
    d = OUT / "lod2" / "rlp"
    d.mkdir(parents=True, exist_ok=True)
    files = [f for f in _rlp_files("geb3dlo", "geb3dlo_gml", ".gml", need) if not (d / (f[2][:-4] + ".zip")).exists()]
    print(f"RLP LoD2: {len(files)} Dateien, {sum(f[5] for f in files) / 1e6:.0f} MB", flush=True)

    def one(f):
        try:
            blob = _get_checked(f[3], f[4])
            tmp = d / (f[2][:-4] + ".tmp")
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
                z.writestr(f[2], blob)
            tmp.replace(d / (f[2][:-4] + ".zip"))
            return f[2], blob.count(b"<bldg:Building ")
        except Exception as ex:  # noqa: BLE001
            return f[2], ex

    tot = 0
    with ThreadPoolExecutor(3) as ex:
        for name, k in ex.map(one, files):
            if isinstance(k, Exception):
                print(f"  FEHLER {name}: {k!r}", flush=True)
            else:
                tot += k
    print(f"RLP LoD2: {tot} Gebäude", flush=True)


def he_lod2(day=None):
    d = OUT / "lod2" / "he"
    d.mkdir(parents=True, exist_ok=True)
    base = HE_ROOT.format(d=day or date.today().strftime("%Y%m%d"))
    for kreis, gem in HE_LOD2_GEM:
        dst = d / f"{gem}-LoD2.zip"
        if dst.exists():
            continue
        try:
            blob = _get_checked(base + urllib.parse.quote(f"{HE_LOD2}/{kreis}/{gem}-LoD2.zip"), None)
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                k = sum(z.read(i).count(b"<bldg:Building ") for i in z.infolist() if i.filename.endswith(".gml"))
            dst.write_bytes(blob)
            print(f"  HE LoD2 {gem}: {len(blob) / 1e6:.1f} MB, {k} Gebäude", flush=True)
        except Exception as ex:  # noqa: BLE001
            print(f"  FEHLER HE LoD2 {gem}: {ex!r}", flush=True)


def pruefen(need):
    from PIL import Image
    from config import DATA
    have = sorted((e, n) for e, n in need if (OUT / "dop" / f"{e}_{n}.jpg").exists())
    miss = sorted(set(need) - set(have))
    blank = []
    for e, n in have:
        a = np.asarray(Image.open(OUT / "dop" / f"{e}_{n}.jpg").resize((100, 100)))
        f = float(((a.min(2) > 250) | (a.max(2) < 5)).mean())
        if f > 0.02:
            blank.append((e, n, round(f, 2)))
    old = [k for k in miss if (DATA / "dop" / f"{k[0]}_{k[1]}.jpg").exists()]
    print(f"Luftbild: {len(have)} von {len(need)} Kacheln im Zwischenlager; ohne neues Bild {len(miss)} "
          f"(davon {len(old)} mit vorhandenem BW-Bild): {miss}")
    print(f"  mit weißer/schwarzer Fläche (außerhalb des Landes): {blank}")
    for sub in ("rlp", "he"):
        fs = sorted((OUT / "lod2" / sub).glob("*.zip"))
        print(f"Gebäude {sub}: {len(fs)} Dateien, {sum(f.stat().st_size for f in fs) / 1e6:.0f} MB")


def dop_merge(need, test=False):
    """Nachbar-Luftbild in data/dop einmischen – nur Kacheln OHNE vorhandenes Bild (das LGL-Bild reicht an der
    Grenze über das Land hinaus, Teilkacheln sind dort schon vollständig). Farbe je Land an das BW-Bild angleichen:
    Mittelwert/Streuung je Kanal aus den Kacheln, für die beide Bilder vorliegen."""
    from PIL import Image
    from config import DATA
    src = json.loads((OUT / "quellen.json").read_text(encoding="utf-8"))
    land = {tuple(map(int, k[4:].split("_"))): v[0]["quelle"] for k, v in src.items() if k.startswith("dop/")}
    stat = {}
    for L in ("RLP", "HE"):
        A, B = [], []
        for (e, n) in sorted(need):
            p0, p1 = DATA / "dop" / f"{e}_{n}.jpg", OUT / "dop" / f"{e}_{n}.jpg"
            if land.get((e, n)) == L and p0.exists() and p1.exists() and not (OUT / "dop_neu.json").exists():
                A.append(np.asarray(Image.open(p1).convert("RGB").resize((250, 250), Image.BOX), np.float32).reshape(-1, 3))
                B.append(np.asarray(Image.open(p0).convert("RGB").resize((250, 250), Image.BOX), np.float32).reshape(-1, 3))
        if not A:
            raise SystemExit(f"keine Vergleichskacheln für {L} (schon eingemischt? dann dop_neu.json löschen)")
        a, b = np.vstack(A), np.vstack(B)
        gain = np.clip(b.std(0) / a.std(0), 0.7, 1.5)
        stat[L] = dict(n=len(A), gain=gain, off=b.mean(0) - gain * a.mean(0), vor=a.mean(0), ziel=b.mean(0))
        print(f"{L}: {len(A)} Vergleichskacheln, Mittel Nachbar {a.mean(0).round(1)} -> BW {b.mean(0).round(1)}, "
              f"Verstärkung {gain.round(2)}, Versatz {stat[L]['off'].round(1)}", flush=True)
    new = []
    for (e, n) in sorted(need):
        dst, p1 = DATA / "dop" / f"{e}_{n}.jpg", OUT / "dop" / f"{e}_{n}.jpg"
        if dst.exists() or not p1.exists():
            continue
        st = stat[land[(e, n)]]
        a = np.asarray(Image.open(p1).convert("RGB"), np.float32)
        img = Image.fromarray(np.clip(a * st["gain"] + st["off"], 0, 255).astype(np.uint8))
        if test:
            return img, Image.open(p1), (e, n)
        img.save(dst, quality=90)
        new.append([e, n])
    (OUT / "dop_neu.json").write_text(json.dumps(new), encoding="utf-8")
    print(f"Luftbild: {len(new)} Kacheln nach data/dop geschrieben (Liste data/nachbar/dop_neu.json)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "pruefen"
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    need = _need()
    if cmd == "rlp_dop":
        rlp_dop(need)
    elif cmd == "he_dop":
        he_dop(need, arg)
    elif cmd == "rlp_lod2":
        rlp_lod2(need)
    elif cmd == "he_lod2":
        he_lod2(arg)
    elif cmd == "dop_merge":
        dop_merge(need)
    else:
        pruefen(need)
