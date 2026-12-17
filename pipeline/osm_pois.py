"""OSM: Läden/Lokale (für Schaufenster-Erdgeschosse) und building:colour -> data/osm/pois.pkl

Daten: (c) OpenStreetMap-Mitwirkende, ODbL
"""
import pickle

import numpy as np
import osmium
import shapely
from pyproj import Transformer

from config import E_MAX, E_MIN, N_MAX, N_MIN, OSM_DIR

TR = Transformer.from_crs(4326, 25832, always_xy=True)
SHOPPY_AMENITY = {"restaurant", "cafe", "fast_food", "bar", "pub", "bank", "pharmacy", "ice_cream",
                  "bakery", "post_office", "biergarten", "clinic", "doctors", "dentist"}


def inside(x, y):
    return E_MIN * 1000 <= x <= E_MAX * 1000 and N_MIN * 1000 <= y <= N_MAX * 1000


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.pois = []
        self.colours = []

    def _poi(self, tags):
        return ("shop" in tags or tags.get("amenity") in SHOPPY_AMENITY
                or "craft" in tags or "office" in tags)

    def node(self, n):
        if not self._poi(n.tags):
            return
        x, y = TR.transform(n.location.lon, n.location.lat)
        if inside(x, y):
            self.pois.append((x, y))

    def area(self, a):
        t = a.tags
        col = t.get("building:colour")
        shop = "building" in t and self._poi(t)
        if not col and not shop:
            return
        try:
            for outer in a.outer_rings():
                ll = np.array([(p.lon, p.lat) for p in outer])
                x, y = TR.transform(ll[:, 0], ll[:, 1])
                if not inside(x.mean(), y.mean()):
                    continue
                poly = shapely.Polygon(np.stack([x, y], 1))
                if col:
                    self.colours.append((shapely.to_wkb(poly), col))
                if shop:
                    c = poly.representative_point()
                    self.pois.append((c.x, c.y))
        except osmium.InvalidLocationError:
            pass


def main():
    h = H()
    h.apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True)
    with open(OSM_DIR / "pois.pkl", "wb") as f:
        pickle.dump(dict(pois=np.array(h.pois), colours=h.colours), f)
    print(f"{len(h.pois)} Läden/Lokale, {len(h.colours)} Gebäude mit building:colour")


if __name__ == "__main__":
    main()
