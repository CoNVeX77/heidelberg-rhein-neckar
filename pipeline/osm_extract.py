"""Extrahiert das Straßennetz aus dem OSM-Extrakt -> data/osm/roads.pkl

Hauptnetz im ganzen Gebiet, alle Straßen im Kern Handschuhsheim/Neuenheim.
Daten: (c) OpenStreetMap-Mitwirkende, ODbL
"""
import pickle

import numpy as np
import osmium
from pyproj import Transformer

from config import E_MIN, E_MAX, N_MIN, N_MAX, OSM_DIR

MAIN = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
        "secondary", "secondary_link", "tertiary", "tertiary_link"}
MINOR = {"unclassified", "residential", "living_street", "service", "road"}
# Kern Heidelberg (Handschuhsheim, Neuenheim, Neuenheimer Feld, Altstadtufer), km UTM32
CORE = (475.0, 480.0, 5472.0, 5477.5)
B3_CORRIDOR = 350.0      # m beiderseits der B 3

TR = Transformer.from_crs(4326, 25832, always_xy=True)


def in_core(x, y):
    return (CORE[0] * 1000 <= x <= CORE[1] * 1000) and (CORE[2] * 1000 <= y <= CORE[3] * 1000)


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.roads = []
        self.minor_out = []      # Nebenstraßen außerhalb des Kerns (nur im B3-Korridor übernommen)

    def way(self, w):
        hw = w.tags.get("highway")
        if hw not in MAIN and hw not in MINOR:
            return
        if hw == "service" and w.tags.get("service") in ("parking_aisle", "driveway", "drive-through", "emergency_access"):
            return
        if w.tags.get("area") == "yes" or w.tags.get("access") in ("private", "no"):
            if hw not in MAIN:
                return
        try:
            lonlat = np.array([(n.lon, n.lat) for n in w.nodes], np.float64)
            ids = [n.ref for n in w.nodes]
        except osmium.InvalidLocationError:
            return
        x, y = TR.transform(lonlat[:, 0], lonlat[:, 1])
        if x.max() < E_MIN * 1000 or x.min() > E_MAX * 1000 or y.max() < N_MIN * 1000 or y.min() > N_MAX * 1000:
            return
        outside = hw in MINOR and not any(in_core(a, b) for a, b in zip(x, y))
        t = w.tags
        (self.minor_out if outside else self.roads).append(dict(
            id=w.id, hw=hw, xy=np.stack([x, y], 1), nodes=ids,
            name=t.get("name", ""), ref=t.get("ref", ""),
            lanes=t.get("lanes"), width=t.get("width"), oneway=t.get("oneway", "no"),
            bridge=t.get("bridge", "no") not in ("no",), tunnel=t.get("tunnel", "no") not in ("no",),
            layer=int(t.get("layer", "0")) if t.get("layer", "0").lstrip("-").isdigit() else 0,
            surface=t.get("surface", ""), junction=t.get("junction", ""),
        ))


def main():
    h = H()
    h.apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True)
    roads = h.roads
    # B3-Korridor: entlang der B 3 alle Nebenstraßen wie im Kern
    import shapely
    b3 = [shapely.LineString(r["xy"]) for r in roads if "B 3" in [q.strip() for q in r["ref"].split(";")]]
    if b3:
        cor = shapely.union_all(b3).buffer(B3_CORRIDOR)
        shapely.prepare(cor)
        add = [r for r in h.minor_out if len(r["xy"]) >= 2 and shapely.LineString(r["xy"]).intersects(cor)]
        print(f"B3-Korridor: {sum(g.length for g in b3) / 1000:.0f} km B 3, +{len(add)} Nebenstraßen")
        roads = roads + add
    km = {}
    for r in roads:
        d = np.linalg.norm(np.diff(r["xy"], axis=0), axis=1).sum() / 1000
        km[r["hw"]] = km.get(r["hw"], 0) + d
    with open(OSM_DIR / "roads.pkl", "wb") as f:
        pickle.dump(roads, f)
    print(f"{len(roads)} Wege")
    for k, v in sorted(km.items(), key=lambda kv: -kv[1]):
        print(f"  {k:16s} {v:7.1f} km")
    print(f"  gesamt           {sum(km.values()):7.1f} km")


if __name__ == "__main__":
    main()
