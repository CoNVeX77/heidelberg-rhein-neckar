"""Randkacheln der Ost-Erweiterung (config.OST_BLOCKS) an der hessischen Grenze ergänzen.

Wie nord_nachbar.py, mit EIGENER Bedarfsliste (nur 1-km-Kacheln der Ost-Blöcke); data/nachbar/bedarf.json der
ersten Randaktion bleibt unberührt.
  lgl     beschnittene LGL-Randkacheln (dom/ndom) lagerichtig neu laden und nach data/dom, data/ndom übernehmen
  hessen  DGM1/DOM1 Hessen (Hirschhorn, Oberzent) -> data/nachbar, dann in data/dgm, data/dom, data/ndom einmischen
          (nur Lücken)
  dop     Luftbild Hessen für Kacheln OHNE LGL-Bild -> data/dop (+ data/dop_hi)
  lod2    Hessen-Gebäude (vorhandene Gemeindepakete data/nachbar/lod2/he) NUR für Ost-Kacheln ohne bisherige
          Nachbardatei -> data/raw/lod2_nachbar/LoD2_32_<ke>_<kn>_1_NB.zip (bestehende Dateien bleiben unberührt)
Quellen: LGL, www.lgl-bw.de; © HVBG (gds.hessen.de); beide dl-de/by-2-0

python ost_nachbar.py lgl | hessen | dop | lod2 | zeigen
"""
import shutil
import sys

import numpy as np

import nachbar_download as ND
from config import DATA, OST_BLOCKS

TILES = sorted({(e + de, n + dn) for e, n in OST_BLOCKS for de in (0, 1) for dn in (0, 1)})
HE_GEM = [("Landkreis Bergstraße", "Hirschhorn (Neckar)"), ("Odenwaldkreis", "Oberzent")]
HE_DOP_GEM = [("Landkreis Bergstraße", "Hirschhorn_(Neckar)"), ("Odenwaldkreis", "Oberzent")]


def need():
    out = {}
    for e, n in TILES:
        p = DATA / "dgm" / f"{e}_{n}.npy"
        f = float(ND._bad(np.load(p, mmap_mode="r")).mean()) if p.exists() else 1.0
        if f > 0.001:
            out[(e, n)] = f
    return out


def lgl():
    odd = [(k, e, n) for k, e, n in ND.odd_tiles() if (e, n) in TILES]
    print("beschnittene Kacheln:", odd)
    if odd:
        ND.lgl_fix()
    for kind, e, n in odd:
        fx = ND.OUT / "lgl" / kind / f"{e}_{n}.npy"
        if fx.exists():
            np.save(DATA / kind / f"{e}_{n}.npy", np.load(fx))
            print(f"  {kind} {e}_{n} lagerichtig übernommen")
    for kind in ("dom", "ndom"):
        for e, n in TILES:
            p = DATA / kind / f"{e}_{n}.npy"
            if p.exists():
                a = np.load(p)
                bad = ND._bad(a) & ~np.isnan(a)
                if a.shape == (1000, 1000) and bad.any():
                    a[bad] = np.nan
                    np.save(p, a)
                    print(f"  {kind} {e}_{n}: {int(bad.sum())} Fehlwerte -> NaN")


def hessen():
    nd = need()
    print("Bedarf:", {k: round(v, 2) for k, v in nd.items()})
    if not nd:
        return
    ND.HE_GEM = HE_GEM
    ND.hessen(nd)
    for kind in ("dgm", "dom"):
        for (e, n) in nd:
            p = ND.OUT / kind / f"{e}_{n}.npy"
            if not p.exists():
                continue
            new = np.load(p)
            dst = DATA / kind / f"{e}_{n}.npy"
            if dst.exists():
                old = np.load(dst).astype(np.float32)
                if old.shape == (1000, 1000):
                    old[ND._bad(old)] = np.nan
                    m = np.isnan(old)
                    old[m] = new[m]
                    new = old
            if np.isnan(new).all():
                continue
            np.save(dst, new)
            print(f"  {kind} {e}_{n}: jetzt {100 * np.isfinite(new).mean():.1f} % gefüllt")
    for (e, n) in nd:
        a, b = ND.OUT / "dom" / f"{e}_{n}.npy", ND.OUT / "dgm" / f"{e}_{n}.npy"
        if not (a.exists() and b.exists()):
            continue
        ndm = np.clip(np.load(a) - np.load(b), 0, None)
        dst = DATA / "ndom" / f"{e}_{n}.npy"
        if dst.exists():
            old = np.load(dst).astype(np.float32)
            if old.shape == (1000, 1000):
                old[ND._bad(old)] = np.nan
                m = np.isnan(old)
                old[m] = ndm[m]
                ndm = old
        np.save(dst, ndm.astype(np.float32))
    print("Rest-Lücken DGM:", {k: round(v, 3) for k, v in need().items()})


def dop():
    from PIL import Image
    import nachbar_bilder as NB
    miss = {(e, n) for e, n in TILES if not (DATA / "dop" / f"{e}_{n}.jpg").exists()}
    print("ohne Luftbild:", sorted(miss))
    if not miss:
        return
    NB.HE_DOP_GEM = HE_DOP_GEM
    NB.he_dop(miss)
    for e, n in sorted(miss):
        p = ND.OUT / "dop" / f"{e}_{n}.jpg"
        if p.exists():
            shutil.copy2(p, DATA / "dop" / f"{e}_{n}.jpg")
            hi = DATA / "dop_hi" / f"{e}_{n}.jpg"
            if not hi.exists():
                Image.open(p).resize((4096, 4096), Image.LANCZOS).save(hi, quality=92)
            print(f"  dop {e}_{n} übernommen")


def lod2():
    import zipfile

    from lxml import etree

    import nachbar_lod2 as NL
    todo = {t for t in TILES if not (NL.DST / f"LoD2_32_{t[0]}_{t[1]}_1_NB.zip").exists()}
    parts = {}
    for zp in sorted((NL.SRC / "he").glob("*.zip")):
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if not name.endswith(".gml"):
                    continue
                with z.open(name) as fh:
                    for _, el in etree.iterparse(fh, tag=NL.MEMBER, huge_tree=True):
                        pl = next(el.iter(NL.POS), None)
                        if pl is not None and pl.text:
                            a = np.array(pl.text.split(), np.float64).reshape(-1, 3)
                            key = (int(a[:, 0].mean() // 1000), int(a[:, 1].mean() // 1000))
                            if key in todo:
                                parts.setdefault(key, []).append(etree.tostring(el, with_tail=False) + b"\n")
                        el.clear()
                        while el.getprevious() is not None:
                            del el.getparent()[0]
        print(f"  {zp.name}: bisher {sum(len(v) for v in parts.values())} Gebäude", flush=True)
    for (e, n), lst in sorted(parts.items()):
        dst = NL.DST / f"LoD2_32_{e}_{n}_1_NB.zip"
        tmp = dst.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            z.writestr(f"LoD2_32_{e}_{n}_1_NB.gml", NL.HEAD + b"".join(lst) + NL.TAIL)
        tmp.replace(dst)
        print(f"  {dst.name}: {len(lst)} Gebäude")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "zeigen"
    {"lgl": lgl, "hessen": hessen, "dop": dop, "lod2": lod2}.get(cmd, lambda: (
        print("Bedarf DGM:", {k: round(v, 2) for k, v in need().items()}),
        print("ohne Luftbild:", sorted((e, n) for e, n in TILES if not (DATA / "dop" / f"{e}_{n}.jpg").exists()))))()
