"""Befestigte Zusatzflächen (Asphalt, Fahrbahnphysik) -> data/osm/paved_extra.wkb + data/osm/detail_tiles.json

Aus data/osm/areas.pkl (osm_areas.py):
  - Detailzonen (Heidelberger Kern inkl. Neuenheimer Feld/Hauptbahnhof + 350 m beiderseits der B 3):
    Parkflächen, Plätze/Fußgängerflächen, alle Zufahrtswege (highway=service inkl. Parkgassen, 4,4 m breit)
  - kartenweit: Tankstellen (Fläche bzw. 14-m-Kreis um den Punkt) mit Anschluss an die nächste Straße
  - Spawn-Parkplatz (paved_spawn.wkb)
Tankstellen-Infos für sites.py -> data/osm/fuel_sites.pkl

python paved.py   (nach osm_extract.py/dlm.py, vor dem Blockbau)
"""
import json
import pickle

import numpy as np
import shapely
from shapely.ops import nearest_points

from config import OSM_DIR
from roads import load_roads

CORE = shapely.box(475000, 5472000, 480000, 5477500)
B3_CORRIDOR = 350.0
SERVICE_W = 4.4
FUEL_R = 14.0


def main():
    A = pickle.load(open(OSM_DIR / "areas.pkl", "rb"))
    roads = load_roads()
    b3 = [r["line"] for r in roads if "B 3" in [q.strip() for q in r.get("ref", "").split(";")]]
    zone = shapely.union_all([CORE] + ([shapely.union_all(b3).buffer(B3_CORRIDOR)] if b3 else []))
    shapely.prepare(zone)
    rtree = shapely.STRtree([r["line"] for r in roads])
    parts, stat = [], {}

    def polys_of(recs, key):
        n = 0
        for rec in recs:
            if rec.get("access") == "no" or rec.get("layer", "").startswith("-") or rec.get("covered") == "yes":
                continue
            g = shapely.from_wkb(rec["wkb"])
            if g.is_empty or not zone.intersects(g):
                continue
            parts.append(g.buffer(0.2))
            n += 1
        stat[key] = n
    polys_of(A["parking"], "Parkflächen")
    polys_of(A["pedestrian"], "Plätze")
    n = 0
    for w in A["service"]:
        if w["bridge"] or len(w["xy"]) < 2:
            continue
        line = shapely.LineString(w["xy"])
        if line.length < 3 or not zone.intersects(line):
            continue
        parts.append(line.buffer(SERVICE_W / 2, quad_segs=2))
        n += 1
    stat["Zufahrten"] = n

    # Tankstellen (kartenweit) + Anschluss an die nächste Straße
    sites = []
    for f in A["fuel"]:
        g = shapely.from_wkb(f["wkb"]).buffer(1.5) if f["kind"] == "area" else shapely.Point(*f["xy"]).buffer(FUEL_R)
        near = [roads[i] for i in rtree.query(g, predicate="dwithin", distance=40.0)
                if not roads[i]["bridge"] and not roads[i]["tunnel"] and not roads[i]["hw"].startswith("motorway")]
        if not near:
            continue
        parts.append(g)
        near.sort(key=lambda r: r["line"].distance(g))
        for r in near[:2]:                                   # bis zu zwei Anschlüsse
            d = r["line"].distance(g)
            if d < 30:
                p, q = nearest_points(r["line"], g)
                if p.distance(q) > 0.2:
                    parts.append(shapely.LineString([p, q]).buffer(3.5, cap_style="flat").buffer(0.5))
        sites.append(dict(id=f["id"], xy=f["xy"], brand=f["brand"], name=f["name"], wkb=shapely.to_wkb(g),
                          road=int(near[0]["id"])))
    stat["Tankstellen"] = len(sites)
    pickle.dump(sites, open(OSM_DIR / "fuel_sites.pkl", "wb"))

    sp = OSM_DIR / "paved_spawn.wkb"
    if sp.exists():
        parts.append(shapely.from_wkb(sp.read_bytes()))
    g = shapely.make_valid(shapely.union_all(parts))
    g = shapely.make_valid(shapely.set_precision(g.simplify(0.05), 0.01))
    (OSM_DIR / "paved_extra.wkb").write_bytes(shapely.to_wkb(g))

    # Detailkacheln (2048-px-Luftbild): alles im B3-Korridor
    tiles = set()
    if b3:
        cor = shapely.union_all(b3).buffer(B3_CORRIDOR)
        x0, y0, x1, y1 = cor.bounds
        for ke in range(int(x0 // 1000), int(x1 // 1000) + 1):
            for kn in range(int(y0 // 1000), int(y1 // 1000) + 1):
                if cor.intersects(shapely.box(ke * 1000, kn * 1000, ke * 1000 + 1000, kn * 1000 + 1000)):
                    tiles.add((ke, kn))
    (OSM_DIR / "detail_tiles.json").write_text(json.dumps(sorted(tiles)))
    print(stat, f"-> {g.area / 1e6:.2f} km² befestigt, {len(tiles)} Detailkacheln an der B 3")


if __name__ == "__main__":
    main()
