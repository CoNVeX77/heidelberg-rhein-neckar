"""OSM: Gleise, Bahnübergänge, Fußgängerüberwege, Ampeln -> data/osm/rail.pkl

Daten: (c) OpenStreetMap-Mitwirkende, ODbL
"""
import pickle

import numpy as np
import osmium
from pyproj import Transformer

from config import E_MAX, E_MIN, N_MAX, N_MIN, OSM_DIR

TR = Transformer.from_crs(4326, 25832, always_xy=True)
RAIL = {"rail", "light_rail", "tram", "narrow_gauge", "subway"}


def inside(x, y):
    return E_MIN * 1000 - 200 <= x <= E_MAX * 1000 + 200 and N_MIN * 1000 - 200 <= y <= N_MAX * 1000 + 200


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rails, self.nodes = [], []

    def node(self, n):
        t = n.tags
        kind = None
        if t.get("railway") in ("level_crossing", "crossing"):
            kind = "level_crossing" if t.get("railway") == "level_crossing" else "rail_ped"
        elif t.get("highway") == "crossing" or t.get("footway") == "crossing":
            c = t.get("crossing", "")
            kind = "zebra" if (c in ("zebra", "marked", "uncontrolled") or t.get("crossing_ref") == "zebra") \
                else "signals_crossing" if c == "traffic_signals" else None
        elif t.get("highway") == "traffic_signals":
            kind = "signals"
        elif t.get("highway") in ("stop", "give_way"):
            kind = t.get("highway")
        if kind is None:
            return
        x, y = TR.transform(n.location.lon, n.location.lat)
        if inside(x, y):
            self.nodes.append(dict(id=n.id, kind=kind, x=x, y=y,
                                   barrier=t.get("crossing:barrier", t.get("crossing", ""))))

    def way(self, w):
        t = w.tags
        if t.get("railway") not in RAIL:
            return
        if t.get("service") in ("yard", "siding", "spur") and t.get("railway") == "rail":
            pass
        try:
            ll = np.array([(n.lon, n.lat) for n in w.nodes])
        except osmium.InvalidLocationError:
            return
        x, y = TR.transform(ll[:, 0], ll[:, 1])
        if not any(inside(a, b) for a, b in zip(x, y)):
            return
        self.rails.append(dict(
            id=w.id, kind=t.get("railway"), xy=np.stack([x, y], 1), nodes=[n.ref for n in w.nodes],
            bridge=t.get("bridge", "no") != "no", tunnel=t.get("tunnel", "no") != "no",
            layer=int(t.get("layer", "0")) if t.get("layer", "0").lstrip("-").isdigit() else 0,
            embedded=t.get("embedded") in ("yes", "both") or t.get("railway") == "tram",
            gauge=t.get("gauge", "1435"), service=t.get("service", ""),
        ))


def main():
    h = H()
    h.apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True)
    with open(OSM_DIR / "rail.pkl", "wb") as f:
        pickle.dump(dict(rails=h.rails, nodes=h.nodes), f)
    km = {}
    for r in h.rails:
        km[r["kind"]] = km.get(r["kind"], 0) + np.linalg.norm(np.diff(r["xy"], axis=0), axis=1).sum() / 1000
    print({k: round(v) for k, v in km.items()}, "km Gleis")
    kinds = {}
    for n in h.nodes:
        kinds[n["kind"]] = kinds.get(n["kind"], 0) + 1
    print(kinds)


if __name__ == "__main__":
    main()
