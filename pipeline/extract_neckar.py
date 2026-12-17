"""Neckar-Achsen und OSM-Flussflächen aus lokalem Extrakt für Lückenanalyse."""
import json

import osmium
import shapely
from shapely.geometry import LineString, Polygon
from pyproj import Transformer

from config import DATA, OSM_DIR
from audit_neckar import Neckar


class WaterAreas(osmium.SimpleHandler):
    def __init__(self, corridor):
        super().__init__()
        self.corridor = corridor
        self.tr = Transformer.from_crs(4326, 25832, always_xy=True)
        self.polys = []

    def area(self, a):
        if a.tags.get('natural') != 'water' or a.tags.get('water') not in ('river', 'canal'):
            return
        try:
            for ring in a.outer_rings():
                xy = [self.tr.transform(p.lon, p.lat) for p in ring]
                if len(xy) < 4:
                    continue
                outside = Polygon(xy)
                if not outside.intersects(self.corridor):
                    continue
                holes = [[self.tr.transform(p.lon, p.lat) for p in inner] for inner in a.inner_rings(ring)]
                poly = shapely.make_valid(Polygon(xy, holes))
                if not poly.is_empty:
                    self.polys.append(poly)
        except (osmium.InvalidLocationError, ValueError):
            return


def main():
    axis = Neckar()
    src = str(OSM_DIR / 'karlsruhe-regbez.osm.pbf')
    axis.apply_file(src, locations=True)
    lines = shapely.union_all(axis.lines)
    corridor = lines.buffer(80)
    handler = WaterAreas(corridor)
    handler.apply_file(src, locations=True)
    out = DATA / 'water'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'neckar_axis.wkb').write_bytes(shapely.to_wkb(lines))
    areas = shapely.union_all(handler.polys)
    (out / 'neckar_osm.wkb').write_bytes(shapely.to_wkb(areas))
    print(f'Neckarachse: {lines.length/1000:.1f} km; OSM-Flussflächen: {len(handler.polys)}, {areas.area/1e6:.2f} km²')


if __name__ == '__main__':
    main()
