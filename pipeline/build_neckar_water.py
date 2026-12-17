"""Eigenständige Neckaroberfläche aus LGL-Ufern, OSM-Lücken und DGM-Wasserhöhen.

Die neue Datei enthält keine Kollisionsflächen; bestehende Kartenkacheln bleiben
unangetastet. Gewässerdaten: LGL BW (dl-de/by-2-0), OSM-Mitwirkende (ODbL).
"""
import pickle

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from build import to_ac
from config import BUILD, DATA, E_MIN, E_MAX, N_MIN, N_MAX
from dds import dds_bc1
from geo import sample
from kn5 import KN5

REGION = shapely.box(E_MIN * 1000, N_MIN * 1000, E_MAX * 1000, N_MAX * 1000)
CORRIDOR = 150.0
HEIGHT_LIFT = .25


def lines(g):
    if g.geom_type == 'LineString':
        return [g]
    return [x for x in shapely.get_parts(g) if x.geom_type == 'LineString']


def polys(g):
    if g.geom_type == 'Polygon':
        return [g]
    return [x for x in shapely.get_parts(g) if x.geom_type == 'Polygon']


def build_axis(axis):
    coords, heights = [], []
    for line in lines(axis.intersection(REGION)):
        if line.length < 5:
            continue
        d = np.linspace(0, line.length, max(2, int(np.ceil(line.length / 10)) + 1))
        points = np.array([line.interpolate(float(s)).coords[0] for s in d])
        h = sample(points[:, 0], points[:, 1], nan=True)
        valid = np.isfinite(h)
        if not valid.any():
            continue
        # Keine Fantasie-Höhen in längeren Lücken: auf benachbarte gültige
        # Proben maximal 500 m entlang desselben OSM-Wegs begrenzen.
        near = cKDTree(d[valid, None]).query(d[:, None])[0]
        h = np.interp(d, d[valid], h[valid])
        h = ndimage.median_filter(h, size=5, mode='nearest')
        valid = near <= 500
        coords.append(points[valid])
        heights.append(h[valid])
    if not coords:
        raise RuntimeError('Keine gültigen Höhen entlang der Neckarachse')
    return np.vstack(coords), np.concatenate(heights)


def water_area(axis, osm, clear_roads=True):
    all_water = pickle.load(open(DATA / 'bdlm' / 'vegwater.pkl', 'rb'))['waters']
    geoms = [shapely.make_valid(shapely.from_wkb(w)) for w, _, _ in all_water]
    tree = shapely.STRtree(geoms)
    near = axis.buffer(30)
    ids = tree.query(near, predicate='intersects')
    authoritative = shapely.union_all([geoms[i] for i in ids]).intersection(REGION)
    corridor = axis.buffer(CORRIDOR).intersection(REGION)
    # OSM ergänzt die Löcher der amtlichen Flächen. In gemeinsamen Bereichen
    # sollen amtliche Ufer Vorrang haben; OSM wird erst ab 5 m Abstand ergänzt.
    fallback = osm.intersection(corridor).difference(authoritative.buffer(5))
    # Die schmale Trennzone wird geschlossen, damit keine Lücke an Datenübergängen entsteht.
    merged = shapely.union_all([authoritative, fallback]).buffer(2.6).buffer(-2.6)
    merged = shapely.make_valid(merged.intersection(corridor))
    if clear_roads:
        from roads import load_roads
        from shapely.geometry import LineString
        # Nur gemessene Konfliktstellen ausschneiden; Brücken über dem Fluss
        # behalten ansonsten das Wasser darunter. Abstände in UTM-Metern.
        locations = {
            353671944: [(492832, 5477483), (492882, 5477458)],
            1445461014: [(492567, 5476147), (492624, 5476188)],
            144573696: [(493129, 5476356), (493209, 5476356)],
        }
        cuts = []
        for road in load_roads():
            if road['id'] in locations:
                zone = LineString(locations[road['id']]).buffer(22)
                cuts.append(road['line'].buffer(road['w'] / 2 + 2).intersection(zone))
        if cuts:
            merged = shapely.make_valid(merged.difference(shapely.union_all(cuts)))
    return merged, authoritative, fallback


def texture():
    # Zurückhaltendes Blaugrün als Fallback ohne CSP; mit CSP übernimmt der
    # Water-Shader Normalen und Reflexionen anhand des Materials "water".
    rng = np.random.default_rng(193)
    n = ndimage.gaussian_filter(rng.standard_normal((256, 256)), (1.0, 5.0), mode='wrap')
    n /= max(n.std(), 1e-6)
    rgb = np.zeros((256, 256, 3), np.float32)
    rgb[:] = (64, 95, 99)
    rgb += n[..., None] * 3
    return dds_bc1(Image.fromarray(np.clip(rgb, 0, 255).astype('uint8')))


def main():
    folder = DATA / 'water'
    axis = shapely.from_wkb((folder / 'neckar_axis.wkb').read_bytes())
    osm = shapely.from_wkb((folder / 'neckar_osm.wkb').read_bytes())
    coords, h = build_axis(axis)
    tree = cKDTree(coords)
    area, official, fallback = water_area(axis, osm)
    print(f'Uferdaten: amtlich {official.area/1e6:.2f} km²; OSM-Ergänzung {fallback.area/1e6:.2f} km²')
    k = KN5('neckar_water')
    k.add_texture('neckar_water.dds', texture())
    k.add_material('water', 'ksPerPixel', {'ksAmbient': .45, 'ksDiffuse': .45, 'ksSpecular': .08,
                                           'ksSpecularEXP': 20., 'ksEmissive': (0., 0., 0.),
                                           'ksAlphaRef': 0.}, {'txDiffuse': 'neckar_water.dds'})
    total_tri = cells = missing = 0
    for e in range(E_MIN, E_MAX):
        for n in range(N_MIN, N_MAX):
            region = shapely.box(e*1000, n*1000, (e+1)*1000, (n+1)*1000)
            if not area.intersects(region):
                continue
            fragment = shapely.make_valid(area.intersection(region))
            cell_tri = 0
            for poly in polys(fragment):
                if poly.area < 10:
                    continue
                dense = shapely.segmentize(poly, 12.)
                tris = shapely.constrained_delaunay_triangles(dense)
                xy = np.array([np.asarray(t.exterior.coords)[:3] for t in shapely.get_parts(tris)])
                if not len(xy):
                    continue
                pts = xy.reshape(-1, 2)
                dist, idx = tree.query(pts)
                # Nur dort Oberflächen bauen, wo Flussachsen-Höhen verfügbar sind.
                valid = (dist.reshape(-1, 3) <= CORRIDOR + 30).all(1)
                missing += int((~valid).sum())
                xy = xy[valid]
                z = (h[idx].reshape(-1, 3) + HEIGHT_LIFT)[valid]
                if not len(xy):
                    continue
                # Orientierung der Flächen in UTM korrigieren.
                a, b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
                reverse = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0] < 0
                xy[reverse] = xy[reverse][:, ::-1]
                z[reverse] = z[reverse][:, ::-1]
                v = xy.reshape(-1, 2)
                xyz = to_ac(v[:, 0], v[:, 1], z.ravel())
                ind = np.arange(len(xyz)).reshape(-1, 3)
                uv = ((v - [e*1000, n*1000]) / 20).astype(np.float32)
                k.add_mesh(f'neckar_{e}_{n}', xyz, ind, 'water', uv=uv,
                           normals=np.tile(np.float32([0, 1, 0]), (len(xyz), 1)),
                           lod_out=4000, cast_shadows=False, group=f'neckar_{e}_{n}')
                cell_tri += len(ind)
            if cell_tri:
                cells += 1
                total_tri += cell_tri
    target = BUILD / 'neckar_water.kn5'
    k.write(target)
    print(f'Neckar: {cells} km-Kacheln, {total_tri} Dreiecke, {missing} Dreiecke ohne gesicherte Höhe ausgelassen -> {target}')


if __name__ == '__main__':
    main()
