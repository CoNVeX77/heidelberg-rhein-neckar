"""Lokale OSM-Referenz für den Hockenheimring (© OpenStreetMap-Mitwirkende, ODbL)."""
import json
import osmium
from pyproj import Transformer
from config import BUILD, OSM_DIR

def main():
    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    ways = {}
    fp = osmium.FileProcessor(str(OSM_DIR/'karlsruhe-regbez.osm.pbf')).with_locations()
    for w in fp.with_filter(osmium.filter.EntityFilter(osmium.osm.WAY)).with_filter(osmium.filter.KeyFilter('highway','barrier','raceway','leisure','sport')):
        if not w.nodes or not w.nodes[0].location.valid():
            continue
        p = w.nodes[0]
        if not (8.54 < p.lon < 8.593 and 49.32 < p.lat < 49.343):
            continue
        tags = dict(w.tags)
        xy = [list(tr.transform(n.lon,n.lat)) for n in w.nodes]
        ways[w.id] = dict(tags=tags, xy=xy, nodes=[n.ref for n in w.nodes])
    out = BUILD/'hockenheim'
    out.mkdir(exist_ok=True)
    (out/'ways.json').write_text(json.dumps(ways), encoding='utf-8')

if __name__ == '__main__':
    main()
