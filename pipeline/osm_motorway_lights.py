"""Erfasst kartierte Straßenlaternen nahe der Autobahn aus dem lokalen OSM-Extrakt."""
import json

import numpy as np
import osmium
import shapely
from pyproj import Transformer

from config import BUILD, OSM_DIR
from roads import load_roads

transform = Transformer.from_crs(4326, 25832, always_xy=True)
motorways = [r for r in load_roads() if r['hw'] in ('motorway', 'motorway_link')]
tree = shapely.STRtree([r['line'] for r in motorways])


class Lamps(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.points = []
        self.lit_ways = []

    def node(self, node):
        if node.tags.get('highway') != 'street_lamp' or not node.location.valid():
            return
        x, y = transform.transform(node.location.lon, node.location.lat)
        point = shapely.Point(x, y)
        candidates = tree.query(point, predicate='dwithin', distance=25)
        if not len(candidates):
            return
        best = min(candidates, key=lambda i: motorways[i]['line'].distance(point))
        road = motorways[best]
        distance = road['line'].distance(point)
        # Punkte auf der Fahrbahn sind meist Ortsungenauigkeit oder andere Objekte.
        if distance < road['w'] / 2 + 0.4:
            return
        self.points.append({'id': int(node.id), 'x': x, 'y': y,
                            'road_id': int(road['id']), 'distance': round(distance, 2)})

    def way(self, way):
        if way.tags.get('highway') in ('motorway', 'motorway_link') and way.tags.get('lit') == 'yes':
            self.lit_ways.append(int(way.id))


def main():
    h = Lamps()
    for pbf in (OSM_DIR / 'karlsruhe-regbez.osm.pbf', BUILD / 'bonfeld' / 'stuttgart-regbez.osm.pbf'):
        if pbf.exists():
            h.apply_file(str(pbf))
    seen = set()
    h.points = [v for v in h.points if not (v['id'] in seen or seen.add(v['id']))]
    target = OSM_DIR / 'motorway_lamps.json'
    target.write_text(json.dumps(h.points, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'{len(h.points)} kartierte Laternen nahe Autobahn -> {target}')
    lit_path = OSM_DIR / 'motorway_lit_ways.json'
    lit_path.write_text(json.dumps(h.lit_ways), encoding='utf-8')
    print(f'{len(set(h.lit_ways) & {int(r["id"]) for r in motorways})} beleuchtete Autobahnabschnitte in der Karte')


if __name__ == '__main__':
    main()
