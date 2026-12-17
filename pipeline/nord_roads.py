"""Straßen der Nord-Erweiterung (config.NORD_BLOCKS: B 3 / A 5 Weinheim–Laudenbach) ins Netz übernehmen
.

Wie bonfeld_roads.py, aber mit der Regel des Kartenrests statt „alle Straßen“:
- Hauptnetz (Autobahn bis Kreisstraße) in allen Nord-Blöcken
- Nebenstraßen nur im Korridor 350 m beiderseits der B 3 (alte Bergstraße durch Weinheim, Sulzbach, Hemsbach,
  Laudenbach; in OSM teils primary, teils secondary mit ref „B 3“) – wie osm_extract.B3_CORRIDOR
- Fahrbahnbreite/Spurzahl aus dem Basis-DLM (bonfeld_roads.attach_dlm)
- angehängt an data/osm/roads_dlm.pkl (Sicherung roads_dlm_vor_nord.pkl; erneuter Lauf ersetzt nur die eigenen Wege,
  IDs in data/osm/nord_road_ids.json), geschrieben über Zwischendatei + Umbenennen
- Ortslage -> data/bdlm/ortslage.wkb (Sicherung ortslage_vor_nord.wkb), Tempolimits -> data/osm/maxspeed.pkl
ACHTUNG: osm_extract.py + dlm.py erzeugen roads_dlm.pkl neu und kennen die Erweiterungen nicht – danach
bonfeld_roads.py UND dieses Skript erneut laufen lassen (bonfeld_roads.py setzt auch die Ortslage zurück).
Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LGL, www.lgl-bw.de, dl-de/by-2-0

python nord_roads.py            # übernehmen
python nord_roads.py zeigen     # nur zählen, nichts schreiben
"""
import json
import os
import pickle
import shutil
import sys

import pyogrio
import shapely

import dlm
import osm_maxspeed
from bonfeld_roads import H, attach_dlm
from config import DATA, NORD_BLOCKS, OSM_DIR
from osm_extract import B3_CORRIDOR, MAIN

PBF = OSM_DIR / "karlsruhe-regbez.osm.pbf"


def _is_b3(ref):
    return "B 3" in [q.strip() for q in (ref or "").split(";")]


def _dump(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def main(write=True):
    area = shapely.union_all([shapely.box(e * 1000, n * 1000, e * 1000 + 2000, n * 1000 + 2000) for e, n in NORD_BLOCKS])
    h = H(area)
    h.apply_file(str(PBF), locations=True)
    found = list({r["id"]: r for r in h.roads}.values())
    p = OSM_DIR / "roads_dlm.pkl"
    roads = pickle.load(open(p, "rb"))
    idf = OSM_DIR / "nord_road_ids.json"
    old = set(json.loads(idf.read_text())) if idf.exists() else set()
    roads = [r for r in roads if r["id"] not in old]
    have = {r["id"] for r in roads}
    # Korridor: B 3 im neuen Gebiet (neue Wege + die schon vorhandenen, die über den alten Rand ragen)
    b3 = [shapely.LineString(r["xy"]) for r in found if _is_b3(r["ref"])]
    b3 += [shapely.LineString(r["xy"]) for r in roads if _is_b3(r["ref"]) and r["xy"][:, 1].max() > 5485500]
    cor = shapely.union_all(b3).buffer(B3_CORRIDOR)
    shapely.prepare(cor)
    new = [r for r in found if r["hw"] in MAIN or shapely.LineString(r["xy"]).intersects(cor)]
    add = [r for r in new if r["id"] not in have]
    km = {}
    for r in add:
        km[r["hw"]] = km.get(r["hw"], 0) + shapely.LineString(r["xy"]).length / 1000
    b3km = sum(g.length for g in b3) / 1000
    print(f"{len(found)} Wege im Gebiet, {len(new)} nach Korridorregel ({b3km:.1f} km B 3), {len(add)} neu, "
          f"{len(new) - len(add)} schon vorhanden")
    print("  km je Klasse:", {k: round(v, 1) for k, v in sorted(km.items(), key=lambda kv: -kv[1])})
    if not write:
        return
    bb = shapely.union_all([shapely.LineString(r["xy"]) for r in add]).buffer(50).bounds
    hit = attach_dlm(add, bb)
    bak = OSM_DIR / "roads_dlm_vor_nord.pkl"
    if not bak.exists():
        shutil.copy2(p, bak)
    _dump(roads + add, p)
    idf.write_text(json.dumps(sorted(r["id"] for r in add)))
    print(f"  {hit} mit DLM-Breite, Netz jetzt {len(roads) + len(add)} Wege")
    # Ortslage (Vereinigung ist wiederholbar)
    op = DATA / "bdlm" / "ortslage.wkb"
    ob = DATA / "bdlm" / "ortslage_vor_nord.wkb"
    if not ob.exists():
        shutil.copy2(op, ob)
    ort = shapely.from_wkb(op.read_bytes())
    x0, y0, x1, y1 = area.bounds
    s = pyogrio.read_dataframe(dlm._shp("sie01_f"), bbox=(x0 - 200, y0 - 200, x1 + 200, y1 + 200))
    ort2 = shapely.union_all([ort] + list(s.geometry.values))
    tmp = op.with_name(op.name + ".tmp")
    tmp.write_bytes(shapely.to_wkb(ort2))
    os.replace(tmp, op)
    print(f"  Ortslage: {len(s)} Flächen im Rahmen, {(ort2.area - ort.area) / 1e6:.2f} km² dazu")
    # Tempolimits
    m = osm_maxspeed.H({r["id"] for r in add})
    m.apply_file(str(PBF))
    mp = OSM_DIR / "maxspeed.pkl"
    mb = OSM_DIR / "maxspeed_vor_nord.pkl"
    if not mb.exists():
        shutil.copy2(mp, mb)
    ms = pickle.load(open(mp, "rb"))
    ms.update(m.out)
    _dump(ms, mp)
    print(f"  Tempolimits: {len(m.out)} der neuen Wege")


if __name__ == "__main__":
    main(write=sys.argv[1:] != ["zeigen"])
