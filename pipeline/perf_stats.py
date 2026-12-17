"""Bildraten-Analyse der installierten Strecke.

Liest alle KN5 des Layouts `komplett` aus dem Spielordner und schreibt je Netz (= ein Zeichenaufruf) Datei, Name,
Material/Shader, Dreiecke, LOD-Grenzen, Mittelpunkt, Radius, Schattenwurf nach build/perf/meshes.npz.
Auswertung an Kamerapunkten: wie viele Netze/Dreiecke liegen innerhalb ihrer LOD-Grenzen (ohne Sichtkegel –
der blendet grob 2/3 aus, aber der Schattenpass und die Spiegelungen zeichnen zusätzlich).

python perf_stats.py scan [prozesse]      # einmal nach jeder Installation (ca. 2 min)
python perf_stats.py orte                 # Tabelle für feste Testpunkte
python perf_stats.py ort E N              # Aufschlüsselung an einem Punkt (UTM)
python perf_stats.py raster               # Karte der Last je 500 m -> build/perf/last.png + schlimmste Stellen
"""
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from config import AC_ROOT, BUILD, ORIGIN_E, ORIGIN_N, TRACK_NAME

TRACK = AC_ROOT / "content" / "tracks" / TRACK_NAME
OUT = BUILD / "perf"
ORTE = {
    "Heidelberg Bismarckplatz": (477350, 5473330),
    "Heidelberg Hbf": (476560, 5472700),
    "Heidelberg Altstadt/Neckar": (478900, 5473600),
    "Handschuhsheim": (477250, 5475100),
    "Mannheim Wasserturm": (462300, 5481800),
    "Mannheim Hbf/Schloss": (461700, 5481000),
    "A 656 Seckenheim": (468500, 5477600),
    "A 5 Kreuz Heidelberg": (474200, 5472900),
    "A 6 Kreuz Walldorf": (474400, 5462400),
    "Hockenheimring": (467900, 5464300),
    "Schwetzingen": (467300, 5470900),
    "Weinheim": (476600, 5488000 - 2500),
    "Sinsheim A 6": (489000, 5455500),
    "Bonfeld": (506844, 5451243),
    "Neckargemünd": (485700, 5471700),
    "Landstraße Odenwald": (484000, 5478500),
}


def _scan(path):
    from kn5_read import read
    _, mats, meshes, _ = read(path)
    rows = []
    for m in meshes:
        mt = mats[m["mat"]] if m["mat"] < len(mats) else dict(name="?", shader="?")
        c = np.asarray(m["center"], np.float64)
        v = m["v"]
        if len(v):
            lo, hi = v[:, :3].min(0), v[:, :3].max(0)
            c = (lo + hi) / 2
            rad = float(np.linalg.norm(hi - lo) / 2)
        else:
            rad = 0.0
        rows.append((Path(path).name, m["name"], mt["name"], mt["shader"], len(m["i"]), len(v), float(m["lod_in"]),
                     float(m["lod_out"]), float(c[0]), float(c[1]), float(c[2]), rad, bool(m["renderable"]),
                     bool(m["cast_shadows"]), bool(m["transparent"])))
    return rows


def scan(procs=8):
    ini = (TRACK / "models_komplett.ini").read_text(encoding="utf-8", errors="replace")
    files = [TRACK / f for f in re.findall(r"FILE=(.+\.kn5)", ini)]
    files = [f for f in files if f.exists()]
    rows = []
    with Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(_scan, files), 1):
            rows.extend(r)
            if i % 50 == 0:
                print(f"{i}/{len(files)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cols = list(zip(*rows))
    np.savez_compressed(
        OUT / "meshes.npz", datei=np.array(cols[0]), name=np.array(cols[1]), mat=np.array(cols[2]),
        shader=np.array(cols[3]), tris=np.array(cols[4], np.int32), verts=np.array(cols[5], np.int32),
        lod_in=np.array(cols[6], np.float32), lod_out=np.array(cols[7], np.float32),
        c=np.array(list(zip(cols[8], cols[9], cols[10])), np.float32), rad=np.array(cols[11], np.float32),
        rend=np.array(cols[12]), shadow=np.array(cols[13]), transp=np.array(cols[14]))
    print(f"{len(rows)} Netze aus {len(files)} Dateien, {sum(cols[4]) / 1e6:.1f} Mio. Dreiecke -> {OUT / 'meshes.npz'}")


def load():
    d = np.load(OUT / "meshes.npz")
    return {k: d[k] for k in d.files}


def kind(D):
    """Grobe Kategorie je Netz aus Datei- und Materialname."""
    f, mat, name = D["datei"], D["mat"], D["name"]
    k = np.full(len(f), "sonstiges", "U14")
    blk = np.char.startswith(f, "block_")
    lowm = np.char.lower(mat)
    k[blk] = "Block-Rest"
    k[blk & np.char.startswith(lowm, "terrain")] = "Gelände"
    k[blk & np.char.startswith(lowm, "far")] = "Ferngelände"
    k[blk & (np.char.startswith(lowm, "fac") | np.char.startswith(lowm, "roof") | (np.char.find(lowm, "wall") >= 0))] = "Gebäude"
    k[blk & ((lowm == "road") | (lowm == "paint") | (lowm == "sidewalk") | (np.char.find(lowm, "road") >= 0))] = "Straße"
    k[blk & np.char.startswith(np.char.upper(name), "1")] = "Kollision"
    for pre, lab in (("trees", "Bäume"), ("roadside_trees", "Bäume"), ("lamps", "Laternen"), ("motorway", "Autobahn-Ausst."),
                     ("signs", "Schilder"), ("guardrails", "Leitplanken"), ("landmarks", "Landmarken"),
                     ("hockenheim", "Hockenheimring"), ("sites", "Bahn/Tankst."), ("tunnels", "Tunnel"), ("far_", "Ferngelände")):
        k[np.char.startswith(f, pre)] = lab
    return k


def active(D, e, n, h=None):
    x, z = e - ORIGIN_E, -(n - ORIGIN_N)
    c = D["c"]
    d = np.hypot(c[:, 0] - x, c[:, 2] - z)
    lo = np.where(D["lod_in"] > 0, D["lod_in"], 0.0)
    hi = np.where(D["lod_out"] > 0, D["lod_out"], 1e9)
    return D["rend"] & (d + D["rad"] >= lo) & (d - D["rad"] <= hi), d


def table(D, pts):
    K = kind(D)
    cats = sorted(set(K))
    print(f"{'Ort':30s} {'Netze':>7s} {'Mio.Dr.':>8s} | " + " ".join(f"{c[:10]:>10s}" for c in cats))
    for name, (e, n) in pts.items():
        a, _ = active(D, e, n)
        row = " ".join(f"{int(a[K == c].sum()):>10d}" for c in cats)
        print(f"{name:30s} {int(a.sum()):>7d} {D['tris'][a].sum() / 1e6:>8.2f} | {row}")
    print("(je Kategorie: Zahl der Netze innerhalb ihrer LOD-Grenzen)")


def ort(D, e, n):
    K = kind(D)
    a, d = active(D, e, n)
    print(f"E{e:.0f} N{n:.0f}: {int(a.sum())} Netze, {D['tris'][a].sum() / 1e6:.2f} Mio. Dreiecke, "
          f"davon Schattenwerfer {int((a & D['shadow']).sum())} Netze / {D['tris'][a & D['shadow']].sum() / 1e6:.2f} Mio.")
    for c in sorted(set(K), key=lambda c: -D["tris"][a & (K == c)].sum()):
        m = a & (K == c)
        if not m.any():
            continue
        near = m & (d < 300)
        print(f"  {c:16s} {int(m.sum()):6d} Netze {D['tris'][m].sum() / 1e6:7.2f} Mio. Dr.   (< 300 m: {int(near.sum())} Netze, "
              f"{D['tris'][near].sum() / 1e6:.2f} Mio.)  LOD-out Median {np.median(D['lod_out'][m]):.0f} m, max {D['lod_out'][m].max():.0f} m")
    top = np.argsort(-(D["tris"] * a))[:12]
    print("  größte aktive Netze:")
    for i in top:
        print(f"    {D['tris'][i]:>8d} Dr.  {D['datei'][i]} / {D['name'][i]} ({D['mat'][i]}, {D['shader'][i]}) LOD {D['lod_in'][i]:.0f}..{D['lod_out'][i]:.0f} m, Abstand {d[i]:.0f} m")


def raster(D, step=500):
    from config import map_bounds_km, in_map
    e0, e1, n0, n1 = map_bounds_km()
    E = np.arange(e0 * 1000 + step / 2, e1 * 1000, step)
    N = np.arange(n0 * 1000 + step / 2, n1 * 1000, step)
    G = np.zeros((len(N), len(E), 2), np.float32)
    for j, n in enumerate(N):
        for i, e in enumerate(E):
            if not in_map(e, n):
                continue
            a, _ = active(D, e, n)
            G[j, i] = a.sum(), D["tris"][a].sum() / 1e6
    np.save(OUT / "last.npy", G)
    flat = [(G[j, i, 0], G[j, i, 1], E[i], N[j]) for j in range(len(N)) for i in range(len(E))]
    flat.sort(reverse=True)
    print("Höchste Last (Netze, Mio. Dreiecke, E, N):")
    for a, t, e, n in flat[:15]:
        print(f"  {a:6.0f} {t:6.2f}  E{e:.0f} N{n:.0f}")
    v = G[:, :, 0][G[:, :, 0] > 0]
    print(f"Netze: Median {np.median(v):.0f}, 90 % {np.percentile(v, 90):.0f}, max {v.max():.0f}; "
          f"Dreiecke: Median {np.median(G[:, :, 1][G[:, :, 1] > 0]):.2f} Mio., max {G[:, :, 1].max():.2f} Mio.")
    try:
        from PIL import Image
        img = (np.clip(G[::-1, :, 0] / max(v.max(), 1), 0, 1) * 255).astype(np.uint8)
        Image.fromarray(img).resize((len(E) * 6, len(N) * 6), Image.NEAREST).save(OUT / "last.png")
    except Exception as ex:  # noqa: BLE001
        print("kein Bild:", ex)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "orte"
    if cmd == "scan":
        scan(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    elif cmd == "orte":
        table(load(), ORTE)
    elif cmd == "ort":
        ort(load(), float(sys.argv[2]), float(sys.argv[3]))
    elif cmd == "raster":
        raster(load())
