"""Stichprobenprüfung: sichtbare Wasserflächen und Boden entlang der Neckarachse."""
from collections import defaultdict
import sys

import numpy as np
import osmium
import shapely
from pyproj import Transformer
from shapely.geometry import LineString, Point

from config import AC_ROOT, BUILD, OSM_DIR, ORIGIN_E, ORIGIN_N, TRACK_NAME
from kn5_read import read


class Neckar(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.lines = []
        self.tr = Transformer.from_crs(4326, 25832, always_xy=True)

    def way(self, w):
        if w.tags.get('waterway') != 'river' or w.tags.get('name', '').casefold() != 'neckar':
            return
        xy = [self.tr.transform(n.lon, n.lat) for n in w.nodes if n.location.valid()]
        if len(xy) > 1:
            line = LineString(xy)
            if line.intersects(shapely.box(457000, 5452000, 495000, 5486000)):
                self.lines.append(line)


def tile(x, y):
    return int((x / 1000 - 1) // 2) * 2 + 1, int(y // 2000) * 2


def surface(meshes, mats, material_filter, bounds):
    xmin, ymin, xmax, ymax = bounds
    polys, elevations = [], []
    for mesh in meshes:
        if not mesh['visible'] or not mesh['renderable'] or not material_filter(mesh, mats[mesh['mat']]):
            continue
        v = mesh['v']
        xy = np.column_stack((v[:, 0] + ORIGIN_E, ORIGIN_N - v[:, 2]))
        t = mesh['i']
        tri = xy[t]
        good = ((tri[:, :, 0].max(1) >= xmin) & (tri[:, :, 0].min(1) <= xmax) &
                (tri[:, :, 1].max(1) >= ymin) & (tri[:, :, 1].min(1) <= ymax))
        tri = tri[good]
        z = v[t[good], 1] + 100
        a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        good = area > 1e-4
        polys.extend(shapely.polygons(tri[good]))
        elevations.extend(z[good])
    return polys, elevations, shapely.STRtree(polys)


def height(surface_data, pt):
    polys, elevations, tree = surface_data
    hits = tree.query(pt, predicate='intersects')
    zs = []
    for i in hits:
        xy = np.asarray(polys[i].exterior.coords)[:3]
        weights = np.linalg.solve(np.vstack((xy.T, np.ones(3))), [pt.x, pt.y, 1])
        zs.append(weights @ elevations[i])
    return max(zs) if zs else None


def main():
    h = Neckar()
    h.apply_file(str(OSM_DIR / 'karlsruhe-regbez.osm.pbf'), locations=True)
    samples = defaultdict(list)
    for line in h.lines:
        for s in np.arange(20, line.length, 40):
            p = line.interpolate(s)
            key = tile(p.x, p.y)
            if 457 <= key[0] < 495 and 5452 <= key[1] < 5486:
                samples[key].append(p)
    track = AC_ROOT / 'content' / 'tracks' / TRACK_NAME
    extra = None
    if '--overlay' in sys.argv[1:]:
        _, extra_mats, extra_meshes, _ = read(BUILD / 'neckar_water.kn5')
        extra = extra_mats, extra_meshes
    total, covered, obscured = 0, 0, 0
    for key, pts in sorted(samples.items()):
        f = track / f'block_{key[0]}_{key[1]}.kn5'
        if not f.exists():
            continue
        _, mats, meshes, _ = read(f)
        if extra:
            extra_mats, extra_meshes = extra
            shift = len(mats)
            mats.extend(extra_mats)
            meshes.extend(dict(m, mat=m['mat'] + shift) for m in extra_meshes)
        bounds = (min(p.x for p in pts)-5, min(p.y for p in pts)-5,
                  max(p.x for p in pts)+5, max(p.y for p in pts)+5)
        water = surface(meshes, mats, lambda m, mat: mat['name'] == 'water', bounds)
        terrain = surface(meshes, mats, lambda m, mat: m['name'].startswith(('1GRASS_', '1ROAD_'))
                          and not m['name'].startswith('1ROAD_br_'), bounds)
        nw, hidden = 0, 0
        examples = []
        for p in pts:
            z = height(water, p)
            g = height(terrain, p)
            if z is not None:
                nw += 1
                if g is not None and g > z + .05:
                    hidden += 1
                    if len(examples) < 3:
                        examples.append((round(p.x), round(p.y), round(z, 2), round(g, 2)))
        total += len(pts)
        covered += nw
        obscured += hidden
        print(f'{key}: {len(pts)} Punkte, Wasser {nw}, von Boden verdeckt {hidden}',
              f'Beispiele E,N,Wasser,Gelände={examples}' if examples else '', flush=True)
    print(f'GESAMT: {total} Punkte; Wasser {covered}; davon verdeckt {obscured}')


if __name__ == '__main__':
    main()
