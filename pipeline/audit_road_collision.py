"""Prüft Stichproben der benannten Straßen auf vorhandene Boden- und Straßenflächen."""
from collections import defaultdict
import sys

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from config import AC_ROOT, BUILD, ORIGIN_E, ORIGIN_N, TRACK_NAME
from kn5_read import read
from roads import load_roads

names = ("rottmannstraße", "steubenstraße", "handschuhsheimer landstraße")
roads = [r for r in load_roads() if r["name"].lower() in names
         and 475000 < r["line"].centroid.x < 479000 and 5473000 < r["line"].centroid.y < 5479000]
roads += [r for r in load_roads() if r["hw"] == "motorway_link"
          and 474000 < r["line"].centroid.x < 474700 and 5477000 < r["line"].centroid.y < 5478000]
directory = AC_ROOT / "content" / "tracks" / TRACK_NAME if "--installed" in sys.argv[1:] else BUILD / "kn5"
print(f"Prüfquelle: {directory}")
points = defaultdict(list)
seams = []
for r in roads:
    for s in np.linspace(0, r["len"], max(2, int(r["len"] / 5) + 1)):
        p = r["line"].interpolate(s)
        before = r["line"].interpolate(max(0, s - 0.5))
        after = r["line"].interpolate(min(r["len"], s + 0.5))
        tangent = np.array([after.x - before.x, after.y - before.y])
        length = np.linalg.norm(tangent)
        normal = np.array([-tangent[1], tangent[0]]) / length if length else np.zeros(2)
        for offset in (-0.3, 0, 0.3):
            x, y = np.array([p.x, p.y]) + normal * (r["w"] * offset)
            e = int((x / 1000 - 1) // 2) * 2 + 1
            n = int(y // 2000) * 2
            points[(e, n)].append((r["name"] or r["hw"], x, y))
    minx, miny, maxx, maxy = r["line"].bounds
    boundaries = [LineString([(x, miny - 1), (x, maxy + 1)])
                  for x in range(int(minx // 1000 + 1) * 1000, int(maxx) + 1, 1000)]
    boundaries += [LineString([(minx - 1, y), (maxx + 1, y)])
                   for y in range(int(miny // 1000 + 1) * 1000, int(maxy) + 1, 1000)]
    for boundary in boundaries:
        hit = r["line"].intersection(boundary)
        for p in ([hit] if hit.geom_type == "Point" else getattr(hit, "geoms", [])):
            if p.geom_type != "Point":
                continue
            s = r["line"].project(p)
            if not 0.15 < s < r["line"].length - 0.15:
                continue
            samples = [r["line"].interpolate(s - 0.1), r["line"].interpolate(s + 0.1)]
            ids = []
            for q in samples:
                e = int((q.x / 1000 - 1) // 2) * 2 + 1
                n = int(q.y // 2000) * 2
                ids.append((e, n, len(points[(e, n)])))
                points[(e, n)].append((r["name"], q.x, q.y))
            seams.append((r["name"] or r["hw"], p.x, p.y, ids))

heights = {}
for (e, n), pp in sorted(points.items()):
    path = directory / f"block_{e}_{n}.kn5"
    _, _, meshes, _ = read(path)
    triangles, elevations = [], []
    for mesh in meshes:
        if not mesh["name"].startswith(("1ROAD", "1GRASS")) or "curb" in mesh["name"]:
            continue
        v = mesh["v"]
        xy = np.column_stack((v[:, 0] + ORIGIN_E, ORIGIN_N - v[:, 2]))
        tri = xy[mesh["i"]]
        a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        valid = cross > 1e-5
        elevations.extend(v[mesh["i"][valid], 1])
        tri = tri[valid]
        triangles.extend(shapely.polygons(tri))
    tree = shapely.STRtree(triangles)
    missing = []
    for j, (name, x, y) in enumerate(pp):
        hits = tree.query(Point(x, y), predicate="intersects")
        if not len(hits):
            missing.append((name, round(x, 1), round(y, 1)))
        else:
            zs = []
            for idx in hits:
                xy = np.asarray(triangles[idx].exterior.coords)[:3]
                weights = np.linalg.solve(np.vstack((xy.T, np.ones(3))), [x, y, 1])
                zs.append(weights @ elevations[idx])
            heights[e, n, j] = max(zs)
    print(f"block {e} {n}: {len(pp)} samples, {len(missing)} ohne Kollisionsfläche")
    for p in missing[:30]:
        print(" ", *p)

print("Kachelübergänge auf Straßenmitte:")
for name, x, y, ids in seams:
    a, b = (heights.get(i) for i in ids)
    if a is not None and b is not None:
        kind = "Blockgrenze" if ids[0][:2] != ids[1][:2] else "Kachelgrenze"
        print(f" {kind}: {name} E {x:.1f} N {y:.1f}: {abs(a-b)*100:.1f} cm auf 20 cm Strecke")
    else:
        print(f" Fehlende Fläche am Übergang: {name} E {x:.1f} N {y:.1f}")
