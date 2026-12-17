"""Ortsnamen (place=city/town/village/suburb/hamlet) aus dem OSM-Extrakt -> data/osm/places.pkl

Für die Benennung der Raster-Teleports. Daten: (c) OpenStreetMap-Mitwirkende, ODbL
"""
import pickle

import osmium
from pyproj import Transformer

from config import E_MIN, E_MAX, N_MIN, N_MAX, OSM_DIR

TR = Transformer.from_crs(4326, 25832, always_xy=True)
KINDS = {"city": 0, "town": 1, "village": 2, "suburb": 3, "hamlet": 4, "quarter": 3, "neighbourhood": 4}


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.out = []

    def node(self, n):
        k = n.tags.get("place")
        name = n.tags.get("name")
        if k not in KINDS or not name or not n.location.valid():
            return
        x, y = TR.transform(n.location.lon, n.location.lat)
        if (E_MIN - 3) * 1000 <= x <= (E_MAX + 3) * 1000 and (N_MIN - 3) * 1000 <= y <= (N_MAX + 3) * 1000:
            self.out.append((name, k, float(x), float(y)))


if __name__ == "__main__":
    h = H()
    h.apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"))
    pickle.dump(h.out, open(OSM_DIR / "places.pkl", "wb"))
    from collections import Counter
    print(len(h.out), "Orte", dict(Counter(k for _, k, _, _ in h.out)))
