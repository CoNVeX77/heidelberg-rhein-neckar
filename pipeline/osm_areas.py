"""Befestigte Flächen und Tankstellen aus dem OSM-Extrakt -> data/osm/areas.pkl

Inhalt: parking (Flächen), pedestrian (Plätze/Fußgängerzonen als Fläche), service (Linien inkl. Parkgassen,
Zufahrten), fuel (Tankstellen als Fläche oder Punkt, mit Marke), roofs (building=roof-Flächen).
Daten: (c) OpenStreetMap-Mitwirkende, ODbL
"""
import pickle

import numpy as np
import osmium
import shapely
from pyproj import Transformer

from config import E_MIN, E_MAX, N_MIN, N_MAX, OSM_DIR

TR = Transformer.from_crs(4326, 25832, always_xy=True)
FAB = osmium.geom.WKBFactory()
X0, X1, Y0, Y1 = E_MIN * 1000, E_MAX * 1000, N_MIN * 1000, N_MAX * 1000


def _inside(x, y):
    return X0 <= x <= X1 and Y0 <= y <= Y1


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.out = dict(parking=[], pedestrian=[], service=[], fuel=[], roofs=[], platform=[])

    def node(self, n):
        if n.tags.get("amenity") == "fuel" and n.location.valid():
            x, y = TR.transform(n.location.lon, n.location.lat)
            if _inside(x, y):
                self.out["fuel"].append(dict(id=n.id, kind="node", xy=(x, y), brand=n.tags.get("brand", ""),
                                             name=n.tags.get("name", "")))

    def way(self, w):
        t = w.tags
        if t.get("highway") != "service" or t.get("area") == "yes" or t.get("tunnel", "no") != "no":
            return
        if t.get("covered") == "yes" and t.get("service") == "parking_aisle":
            return                                         # Parkhaus-/Tiefgaragengassen
        try:
            ll = np.array([(n.lon, n.lat) for n in w.nodes], np.float64)
        except osmium.InvalidLocationError:
            return
        if len(ll) < 2:
            return
        x, y = TR.transform(ll[:, 0], ll[:, 1])
        if x.max() < X0 or x.min() > X1 or y.max() < Y0 or y.min() > Y1:
            return
        self.out["service"].append(dict(id=w.id, xy=np.column_stack([x, y]), service=t.get("service", ""),
                                        access=t.get("access", ""), bridge=t.get("bridge", "no") != "no"))

    def area(self, a):
        t = a.tags
        kind = None
        if t.get("amenity") == "parking" and t.get("parking", "surface") in ("surface", "street_side", "lane", ""):
            kind = "parking"
        elif t.get("highway") == "pedestrian" or t.get("place") == "square":
            kind = "pedestrian"
        elif t.get("amenity") == "fuel":
            kind = "fuel"
        elif t.get("building") == "roof" or t.get("man_made") == "canopy":
            kind = "roofs"
        elif t.get("railway") == "platform" or t.get("public_transport") == "platform":
            kind = "platform"
        if kind is None:
            return
        try:
            g = shapely.from_wkb(FAB.create_multipolygon(a), )
        except Exception:
            return
        g = shapely.transform(g, lambda c: np.column_stack(TR.transform(c[:, 0], c[:, 1])))
        if g.is_empty:
            return
        c = g.centroid
        if not _inside(c.x, c.y):
            return
        g = shapely.make_valid(g)
        rec = dict(id=a.orig_id(), wkb=shapely.to_wkb(g), access=t.get("access", ""), layer=t.get("layer", ""),
                   covered=t.get("covered", ""))
        if kind == "fuel":
            rec.update(kind="area", xy=(c.x, c.y), brand=t.get("brand", ""), name=t.get("name", ""))
        self.out[kind].append(rec)


if __name__ == "__main__":
    h = H()
    h.apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True)
    pickle.dump(h.out, open(OSM_DIR / "areas.pkl", "wb"))
    print({k: len(v) for k, v in h.out.items()})
    from collections import Counter
    print("Tankstellen:", Counter(f["kind"] for f in h.out["fuel"]), Counter(f["brand"] for f in h.out["fuel"]).most_common(12))
