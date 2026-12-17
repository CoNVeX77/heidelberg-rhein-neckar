"""AssettoServer-Fahrspuren am Teleport A5 bei Heidelberg (OSM und installierte KN5)."""
import struct
import zipfile
from collections import defaultdict

import numpy as np
from shapely.geometry import Point

from audit_neckar import height, surface, tile
from config import AC_ROOT, BUILD, ORIGIN_E, ORIGIN_N, TRACK_NAME
from kn5_read import read
from roads import load_roads


def lane(road, track):
    line = road['line']
    assert road['oneway'] == 'yes' and road['lanes'] == '2'
    points = []
    groups = defaultdict(list)
    for d in np.arange(2, line.length - 2, 2):
        p = line.interpolate(d)
        if not 5470970 <= p.y <= 5472205:
            continue
        direction = np.subtract(line.interpolate(d+1).coords[0], line.interpolate(d-1).coords[0])
        dx, dy = direction / np.linalg.norm(direction)
        # Mittelpunkt der rechten der zwei Fahrspuren.
        p = Point(p.x + 1.875 * dy, p.y - 1.875 * dx)
        groups[tile(p.x, p.y)].append((len(points), p))
        points.append([p.x - ORIGIN_E, np.nan, ORIGIN_N - p.y])
    for (e, n), group in groups.items():
        _, mats, meshes, _ = read(track / f'block_{e}_{n}.kn5')
        xy = np.array([p.coords[0] for _, p in group])
        bounds = (*xy.min(axis=0)-2, *xy.max(axis=0)+2)
        ground = surface(meshes, mats, lambda m, _: m['name'].startswith('1ROAD_block_'), bounds)
        for i, p in group:
            z = height(ground, p)
            if z is None:
                raise ValueError(f'Keine Fahrbahn bei {p}')
            points[i][1] = z - 100
    pts = np.array(points)
    step = np.diff(pts, axis=0)
    planar = np.linalg.norm(step[:, [0, 2]], axis=1)
    if len(pts) < 500 or planar.min() < 1.5 or planar.max() > 2.5 or max(abs(step[:, 1])/planar) > .09:
        raise ValueError('Unterbrechung oder auffälliges Gefälle in der KI-Spur')
    # Lokaler Kurvenradius aus jeweils drei über ca. 20 m verteilten Punkten.
    horizontal = pts[:, [0, 2]]
    left, right = horizontal[5:-5]-horizontal[:-10], horizontal[10:]-horizontal[5:-5]
    cross = left[:, 0]*right[:, 1] - left[:, 1]*right[:, 0]
    radius = np.prod([np.linalg.norm(v, axis=1) for v in (left, right, left+right)], axis=0)
    radius = np.pad(np.minimum(10000, radius/(2*np.maximum(abs(cross), 1e-8))), 5, mode='edge')
    records = np.column_stack((pts, radius, np.zeros(len(pts)))).astype('<f4')
    return struct.pack('<ii', -1, len(pts)) + records.tobytes(), planar.sum(), len(pts)


if __name__ == '__main__':
    roads = {r['id']: r for r in load_roads()}
    track = AC_ROOT / 'content' / 'tracks' / TRACK_NAME
    package = BUILD / 'traffic_pilot' / 'fast_lane.aip'
    package.parent.mkdir(parents=True, exist_ok=True)
    tmp = package.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, wid in [('nord', 306704163), ('sued', 97483076)]:
            payload, length, count = lane(roads[wid], track)
            archive.writestr(f'fast_lane_{name}.ai', payload)
            print(f'A5 {name}: {length:.0f} m, {count} Punkte auf Fahrbahn')
        archive.writestr('config.yml', 'Author: Heidelberg\nVersion: 1\nSplines:\n'
                         '- Name: fast_lane_nord.ai\n- Name: fast_lane_sued.ai\n')
    tmp.replace(package)
