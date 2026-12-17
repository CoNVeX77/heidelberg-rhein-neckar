"""Prüft stichprobenartig Straßenquerungen auf Wasser über der Fahrbahn."""
from collections import defaultdict

import numpy as np
import shapely

from audit_neckar import height, surface, tile
from build_neckar_water import water_area
from config import AC_ROOT, BUILD, DATA, TRACK_NAME
from kn5_read import read
from roads import load_roads

axis = shapely.from_wkb((DATA / 'water' / 'neckar_axis.wkb').read_bytes())
osm = shapely.from_wkb((DATA / 'water' / 'neckar_osm.wkb').read_bytes())
area, _, _ = water_area(axis, osm, clear_roads=False)
points = defaultdict(list)
for road in load_roads():
    if not road['line'].intersects(area):
        continue
    inter = road['line'].intersection(area)
    for line in shapely.get_parts(inter):
        if line.geom_type != 'LineString' or line.length < 2:
            continue
        for s in np.arange(1, line.length, 10):
            p = line.interpolate(float(s))
            points[tile(p.x, p.y)].append((p, road['name'] or road['ref'] or road['hw'], road['id']))

_, overlay_mats, overlay_meshes, _ = read(BUILD / 'neckar_water.kn5')
track = AC_ROOT / 'content' / 'tracks' / TRACK_NAME
total = submerged = 0
for (e, n), samples in sorted(points.items()):
    block = track / f'block_{e}_{n}.kn5'
    if not block.exists():
        continue
    _, mats, meshes, _ = read(block)
    shift = len(mats)
    mats.extend(overlay_mats)
    meshes.extend(dict(m, mat=m['mat'] + shift) for m in overlay_meshes)
    bounds = (min(p.x for p, _, _ in samples)-2, min(p.y for p, _, _ in samples)-2,
              max(p.x for p, _, _ in samples)+2, max(p.y for p, _, _ in samples)+2)
    water = surface(meshes, mats, lambda m, mat: mat['name'] == 'water' and m['name'].startswith('neckar_'), bounds)
    road = surface(meshes, mats, lambda m, mat: m['name'].startswith('1ROAD_'), bounds)
    for p, label, road_id in samples:
        wz, rz = height(water, p), height(road, p)
        if wz is None or rz is None:
            continue
        total += 1
        if wz > rz + .1:
            submerged += 1
            print(f'Wasser über Straße: {label} ({road_id}), E {p.x:.0f} N {p.y:.0f}, Wasser {wz:.2f} m / Straße {rz:.2f} m')
print(f'{total} Querungspunkte geprüft, davon {submerged} mit Wasser über Straße')
