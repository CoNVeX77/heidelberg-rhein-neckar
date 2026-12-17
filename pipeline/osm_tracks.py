"""Feld- und Waldwege (highway=track) aus dem OSM-Extrakt -> data/osm/tracks.pkl

Nur befestigte/befahrbare Wege: tracktype grade1–grade3 oder ohne Angabe, nicht access=no/private.
Daten: (c) OpenStreetMap-Mitwirkende, ODbL
"""
import pickle

import numpy as np
import osmium
from pyproj import Transformer

from config import E_MIN, E_MAX, N_MIN, N_MAX, OSM_DIR

TR = Transformer.from_crs(4326, 25832, always_xy=True)
GRADES = {"grade1", "grade2", "grade3", ""}


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.ways = []

    def way(self, w):
        t = w.tags
        if t.get("highway") != "track" or t.get("tracktype", "") not in GRADES:
            return
        if t.get("area") == "yes" or t.get("tunnel", "no") != "no":
            return
        try:
            lonlat = np.array([(n.lon, n.lat) for n in w.nodes], np.float64)
            ids = [n.ref for n in w.nodes]
        except osmium.InvalidLocationError:
            return
        x, y = TR.transform(lonlat[:, 0], lonlat[:, 1])
        if x.max() < E_MIN * 1000 or x.min() > E_MAX * 1000 or y.max() < N_MIN * 1000 or y.min() > N_MAX * 1000:
            return
        self.ways.append(dict(id=w.id, hw="track", xy=np.stack([x, y], 1), nodes=ids, name=t.get("name", ""),
                              tracktype=t.get("tracktype", ""), surface=t.get("surface", ""),
                              bridge=t.get("bridge", "no") != "no", tunnel=False))


def main():
    h = H()
    h.apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True)
    with open(OSM_DIR / "tracks.pkl", "wb") as f:
        pickle.dump(h.ways, f)
    from collections import Counter
    km = Counter()
    for w in h.ways:
        km[w["tracktype"] or "?"] += np.linalg.norm(np.diff(w["xy"], axis=0), axis=1).sum() / 1000
    print(f"{len(h.ways)} Wege, " + ", ".join(f"{k}: {v:.0f} km" for k, v in sorted(km.items())))


if __name__ == "__main__":
    main()
