"""Tempolimits der Straßen aus dem OSM-Extrakt -> data/osm/maxspeed.pkl

{way_id: (vorwärts, rückwärts)} mit Werten int km/h, "none" (unbegrenzt) oder None (nicht erfasst).
Nur Wege, die in roads.pkl/roads_dlm.pkl vorkommen. Daten: (c) OpenStreetMap-Mitwirkende, ODbL

python osm_maxspeed.py   (leichter Durchlauf, ca. 30 s, ein Kern)
"""
import pickle
from collections import Counter

import osmium

from config import OSM_DIR
from roads import load_roads

IMPLICIT = {"DE:urban": 50, "DE:rural": 100, "DE:motorway": "none", "DE:living_street": 10,
            "DE:zone30": 30, "DE:zone:30": 30, "DE:zone20": 20, "DE:zone:20": 20, "DE:bicycle_road": 30,
            "walk": 10, "none": "none"}


def parse(v):
    if not v:
        return None
    v = v.split(";")[0].strip()
    if v in IMPLICIT:
        return IMPLICIT[v]
    if v.isdigit():
        k = int(v)
        return k if 5 <= k <= 130 else None
    return None                                   # "signals", "variable", mph usw.


class H(osmium.SimpleHandler):
    def __init__(self, ids):
        super().__init__()
        self.ids = ids
        self.out = {}

    def way(self, w):
        if w.id not in self.ids:
            return
        t = w.tags
        base = parse(t.get("maxspeed")) or parse(t.get("zone:maxspeed")) or parse(t.get("source:maxspeed"))
        if base is None and t.get("maxspeed") in ("signals", "variable"):
            base = "none" if t.get("highway") == "motorway" else None
        f = parse(t.get("maxspeed:forward")) or base
        b = parse(t.get("maxspeed:backward")) or base
        if f is not None or b is not None:
            self.out[w.id] = (f, b)


def main():
    ids = {r["id"] for r in load_roads()}
    h = H(ids)
    h.apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"))
    pickle.dump(h.out, open(OSM_DIR / "maxspeed.pkl", "wb"))
    c = Counter(v[0] for v in h.out.values())
    print(f"{len(h.out)} von {len(ids)} Wegen mit Tempolimit:", sorted(c.items(), key=lambda kv: -kv[1])[:16])


if __name__ == "__main__":
    main()
