"""Prüft, ob Flächen unter einem Punkt ausgeblendet würden, wenn die Kamera genau dort ist
(AC-Sichtweite lod_out gemessen zum Mittelpunkt der Mesh-Bounding-Sphere).

python audit_lod.py [installiert|build]
"""
import sys
from collections import defaultdict

import numpy as np
import shapely

from config import AC_ROOT, BUILD, ORIGIN_E, ORIGIN_N, TRACK_NAME
from kn5_read import read
from roads import load_roads

src = sys.argv[1] if len(sys.argv) > 1 else "installiert"
base = AC_ROOT / "content" / "tracks" / TRACK_NAME if src == "installiert" else BUILD / "kn5"
names = ("rottmannstraße", "steubenstraße", "handschuhsheimer landstraße")
roads = load_roads()
sel = [r for r in roads if r["name"].lower() in names and 475000 < r["line"].centroid.x < 479000
       and 5473000 < r["line"].centroid.y < 5479000]
sel += [r for r in roads if r["hw"] == "motorway_link" and 473500 < r["line"].centroid.x < 475500
        and 5476500 < r["line"].centroid.y < 5478500]
pts = []
lateral = len(sys.argv) > 2 and sys.argv[2] == "quer"
for r in sel:
    for s in np.arange(0, r["len"], 4.0):
        p = r["line"].interpolate(s)
        if not lateral:
            pts.append((r["name"] or r["hw"], p.x, p.y))
            continue
        q = r["line"].interpolate(min(r["len"], s + 1.0))
        t = np.array([q.x - p.x, q.y - p.y])
        t /= max(np.linalg.norm(t), 1e-9)
        nrm = np.array([-t[1], t[0]])
        for o in (-r["w"] / 2 - 2.0, -r["w"] / 2 - 0.2, -r["w"] / 4, r["w"] / 4, r["w"] / 2 + 0.2, r["w"] / 2 + 2.0):
            pts.append((r["name"] or r["hw"], p.x + nrm[0] * o, p.y + nrm[1] * o))
blocks = defaultdict(list)
for i, (_, x, y) in enumerate(pts):
    e2 = int(x // 1000)
    e2 = e2 if e2 % 2 == 1 else e2 - 1
    n2 = int(y // 1000)
    n2 = n2 - n2 % 2
    blocks[(e2, n2)].append(i)

culled = defaultdict(int)
covered = np.zeros(len(pts), bool)
examples = []
for (e2, n2), idx in sorted(blocks.items()):
    _, _, meshes, _ = read(base / f"block_{e2}_{n2}.kn5")
    P = np.array([[pts[i][1] - ORIGIN_E, -(pts[i][2] - ORIGIN_N)] for i in idx])   # AC x, z
    for m in meshes:
        if not m["name"].startswith(("1ROAD", "1GRASS")):
            continue
        v = m["v"]
        tri = v[m["i"].astype(int)][:, :, [0, 2]]
        # Punkt-in-Dreieck (Projektion x/z)
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        for k, p in enumerate(P):
            d1 = (b[:, 0] - a[:, 0]) * (p[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p[0] - a[:, 0])
            d2 = (c[:, 0] - b[:, 0]) * (p[1] - b[:, 1]) - (c[:, 1] - b[:, 1]) * (p[0] - b[:, 0])
            d3 = (a[:, 0] - c[:, 0]) * (p[1] - c[:, 1]) - (a[:, 1] - c[:, 1]) * (p[0] - c[:, 0])
            hit = ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))
            if not hit.any():
                continue
            gi = idx[k]
            covered[gi] = True
            cx, _, cz = m["center"]
            dist = float(np.hypot(p[0] - cx, p[1] - cz))
            if m["lod_out"] > 0 and dist > m["lod_out"]:
                culled[gi] += 1
                if len(examples) < 12:
                    examples.append((pts[gi][0], round(pts[gi][1]), round(pts[gi][2]), m["name"],
                                     round(dist), m["lod_out"], round(m["radius"])))
n_cull = sum(1 for i in range(len(pts)) if culled[i])
print(f"{len(pts)} Punkte, {covered.sum()} mit Fläche, {n_cull} davon unter einer AUSGEBLENDETEN Fläche "
      f"(Kamera am Punkt) – {src}")
for ex in examples:
    print("  ", ex)
