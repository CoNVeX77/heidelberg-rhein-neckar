"""Randkacheln der Nord-Erweiterung (config.NORD_BLOCKS) an der hessischen Grenze ergänzen
.

Nutzt die Funktionen aus nachbar_download.py / nachbar_bilder.py, aber mit EIGENER Bedarfsliste (nur Kacheln der
Nord-Blöcke) – data/nachbar/bedarf.json und dop_neu.json der ersten Randaktion bleiben unberührt.
  lgl     beschnittene LGL-Randkacheln (dom/ndom) lagerichtig neu laden und nach data/dom, data/ndom übernehmen
  hessen  DGM1/DOM1 Hessen (Viernheim, Birkenau, Gorxheimertal, Heppenheim) -> data/nachbar, dann in data/dgm,
          data/dom, data/ndom einmischen (nur Lücken)
  dop     Luftbild Hessen für Kacheln ohne Bild -> data/dop
Quellen: LGL, www.lgl-bw.de; © HVBG (gds.hessen.de); beide dl-de/by-2-0

python nord_nachbar.py lgl | hessen | dop | zeigen
"""
import shutil
import sys

import numpy as np

import nachbar_download as ND
from config import DATA, NORD_BLOCKS

TILES = sorted({(e + de, n + dn) for e, n in NORD_BLOCKS for de in (0, 1) for dn in (0, 1)})
GEM = ["Viernheim", "Birkenau", "Gorxheimertal", "Heppenheim (Bergstraße)", "Heppenheim"]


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
    ND.lgl_fix()
    for kind, e, n in odd:
        fx = ND.OUT / "lgl" / kind / f"{e}_{n}.npy"
        if fx.exists():
            np.save(DATA / kind / f"{e}_{n}.npy", np.load(fx))
            print(f"  {kind} {e}_{n} lagerichtig übernommen")
    for kind in ("dom", "ndom"):                       # Fehlwerte (-9999, -3.4e38) in vollständigen Kacheln -> NaN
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
    ND.HE_GEM = [("Landkreis Bergstraße", g) for g in GEM]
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
            print(f"  {kind} {e}_{n}: jetzt {100 * np.isfinite(new).mean():.0f} % gefüllt")
    for (e, n) in nd:                                   # Objekthöhe = Oberfläche − Gelände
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


def dop():
    import nachbar_bilder as NB
    miss = {(e, n) for e, n in TILES if not (DATA / "dop" / f"{e}_{n}.jpg").exists()}
    print("ohne Luftbild:", sorted(miss))
    NB.HE_DOP_GEM = [("Landkreis Bergstraße", g.replace(" ", "_")) for g in GEM]
    NB.he_dop(miss)
    for e, n in sorted(miss):
        p = ND.OUT / "dop" / f"{e}_{n}.jpg"
        if p.exists():
            shutil.copy2(p, DATA / "dop" / f"{e}_{n}.jpg")
            print(f"  dop {e}_{n} übernommen")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "zeigen"
    if cmd == "lgl":
        lgl()
    elif cmd == "hessen":
        hessen()
    elif cmd == "dop":
        dop()
    else:
        print("Bedarf DGM:", {k: round(v, 2) for k, v in need().items()})
        print("ohne Luftbild:", sorted((e, n) for e, n in TILES if not (DATA / "dop" / f"{e}_{n}.jpg").exists()))
