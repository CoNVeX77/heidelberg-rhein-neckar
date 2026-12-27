"""Sammelt in OSM kartierte Leitplanken in der Nähe von Autobahnen."""
import json

import osmium
import shapely
from pyproj import Transformer

from config import BUILD, OSM_DIR
from roads import load_roads

tr = Transformer.from_crs(4326, 25832, always_xy=True)
roads = [r for r in load_roads() if r['hw'] in ('motorway', 'motorway_link')]
tree = shapely.STRtree([r['line'] for r in roads])


class Rails(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.result = []
        self.layers = {}

    def way(self, w):
        if w.tags.get('barrier') not in ('guard_rail', 'guardrail'):
            return
        xy = [tr.transform(n.lon, n.lat) for n in w.nodes if n.location.valid()]
        if len(xy) < 2:
            return
        line = shapely.LineString(xy)
        c = line.interpolate(.5, normalized=True)
        cand = tree.query(c, predicate='dwithin', distance=30)
        if not len(cand):
            return
        best = min(cand, key=lambda i: roads[i]['line'].distance(c))
        road = roads[best]
        # Mittelpunkte dürfen nicht auf der Fahrbahn liegen; Brücken separat behandeln.
        dist = road['line'].distance(c)
        if road['bridge'] or road['tunnel'] or dist < road['w'] / 2 - 1:
            return
        self.result.append({'id': int(w.id), 'road_id': int(road['id']), 'xy': xy})
        try:                                                 # Ebene für build_motorway_details.level_filter
            layer = int(w.tags.get('layer', '0'))
        except ValueError:
            layer = 0
        if layer:
            self.layers[str(int(w.id))] = layer


def main():
    h = Rails()
    # zweiter Extrakt für Bonfeld/A-6-Korridor; Gebiet ergibt sich aus der Nähe zu unseren Autobahnen
    for pbf in (OSM_DIR / 'karlsruhe-regbez.osm.pbf', BUILD / 'bonfeld' / 'stuttgart-regbez.osm.pbf'):
        if not pbf.exists():      # ohne den zweiten Extrakt gingen 54 der 685 Planken still verloren
            raise SystemExit(f'{pbf} fehlt, motorway_guardrails.json bliebe unvollständig')
        h.apply_file(str(pbf), locations=True)
    seen = set()
    h.result = [v for v in h.result if not (v['id'] in seen or seen.add(v['id']))]
    p = OSM_DIR / 'motorway_guardrails.json'
    p.write_text(json.dumps(h.result, ensure_ascii=False), encoding='utf-8')
    (OSM_DIR / 'motorway_guardrail_layers.json').write_text(json.dumps(h.layers, sort_keys=True), encoding='utf-8')
    print(f'{len(h.result)} kartierte Leitplanken-Abschnitte -> {p}')


if __name__ == '__main__':
    main()
