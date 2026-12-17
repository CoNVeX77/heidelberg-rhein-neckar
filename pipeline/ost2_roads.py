"""Straßen der Ost-Stufe 2 (config.OST_STUFE2, 81 Blöcke E 495–509 / N 5452–5486 ohne Stufe 1) ins Netz übernehmen
. Muster ost_roads.py (Stufe 1):
- Hauptnetz (Autobahn bis Kreisstraße) in allen Stufe-2-Blöcken
- Ortsdurchfahrten: Nebenstraßen in der Ortslage (Basis-DLM), die höchstens DURCH_M m von einer Bundesstraße
  (B 27, B 37, B 292, B 39) liegen. KEIN volles Ortsnetz.
- Inselstücke: Nebenstraßen ohne Anschluss werden über OSM-Verbindungswege angeschlossen oder weggelassen
  (ost_roads.anschluss); DROP = Brücken-Sackgassen u. ä. aus der Netzprüfung (build/ost2/netz_check.py).
- Wege ganz östlich der Genauigkeitsgrenze (ost2_grenze.SCHNITT_E) werden nicht übernommen; kreuzende Wege kappt
  roads.load_roads mit AC_OST2=1 an der Grenze.
- Quellen: Karlsruhe- und Stuttgart-Extrakt, für die hessischen Randblöcke zusätzlich build/ost2/hessen.osm.pbf
  (Geofabrik, Stand 14.12.2026). Breite/Spuren aus dem Basis-DLM BW (Hessen: OSM-Angaben/Standard).
- angehängt an data/osm/roads_dlm.pkl (Sicherung roads_dlm_vor_ost2.pkl), IDs in data/osm/ost2_road_ids.json
  -> roads.load_roads lässt sie OHNE AC_OST2=1 weg. Ortslage: nur der Teil innerhalb der Stufe-2-Blöcke wird an
  data/bdlm/ortslage.wkb angefügt (Sicherung ortslage_vor_ost2.wkb). Tempolimits -> maxspeed.pkl (Sicherung
  maxspeed_vor_ost2.pkl). Erneuter Lauf ersetzt nur die eigenen Wege.
ACHTUNG: nach osm_extract.py + dlm.py: bonfeld_roads, nord_roads, ost_roads UND dieses Skript wiederholen.
Mit AC_OST2=1 NICHT bonfeld_roads.py/bonfeld_layers.py laufen lassen.
Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LGL, www.lgl-bw.de, dl-de/by-2-0

python ost2_roads.py            # übernehmen
python ost2_roads.py zeigen     # nur zählen, nichts schreiben
"""
import json
import pickle
import shutil
import sys

import pyogrio
import shapely

import dlm
import osm_maxspeed
import ost2_grenze
from bonfeld_roads import H, attach_dlm
from config import BUILD, DATA, OSM_DIR, OST_STUFE2
from osm_extract import MAIN
from ost_roads import _dump, _refs, anschluss

PBFS = [OSM_DIR / "karlsruhe-regbez.osm.pbf", BUILD / "bonfeld" / "stuttgart-regbez.osm.pbf",
        BUILD / "ost2" / "hessen.osm.pbf"]
DURCH_M = 150.0
DURCH_REFS = {"B 27", "B 37", "B 292", "B 39"}
# Netzprüfung build/ost2/netz_check.py: Inseln und Brücken-Sackgassen weglassen
DROP = {191534006, 590054298, 590054297,    # L 3410 (Hessen, nur aus dem Hessen-Extrakt, ohne Anschluss; läuft durch 493_5484)
        50892399, 853224338, 84305173,      # K 3921 bei E 508,7: Reststücke westlich der Genauigkeitsgrenze ohne Anschluss
        546284359,                          # 6-m-Zufahrt an der Genauigkeitsgrenze
        22821490}                           # Waldhauerweg-Brücke (Obrigheim), freies Ende E507995 N5464664


def area():
    return shapely.union_all([shapely.box(e * 1000, n * 1000, e * 1000 + 2000, n * 1000 + 2000) for e, n in OST_STUFE2])


def zonen(found):
    a = area()
    x0, y0, x1, y1 = a.bounds
    s = pyogrio.read_dataframe(dlm._shp("sie01_f"), bbox=(x0 - 200, y0 - 200, x1 + 200, y1 + 200))
    ort = shapely.union_all(s.geometry.values)
    haupt = [shapely.LineString(r["xy"]) for r in found if DURCH_REFS & set(_refs(r))]
    durch = shapely.union_all(haupt).buffer(DURCH_M).intersection(ort.buffer(20)) if haupt else shapely.Polygon()
    return durch, s


def main(write=True):
    a = area()
    h = H(a)
    for f in PBFS:
        if f.exists():
            h.apply_file(str(f), locations=True)
        else:
            print("FEHLT:", f)
    found = list({r["id"]: r for r in h.roads}.values())
    found = [r for r in found if r["id"] not in DROP]
    ostgrenze = [r for r in found if r["xy"][:, 0].min() > ost2_grenze.SCHNITT_E]
    found = [r for r in found if r["xy"][:, 0].min() <= ost2_grenze.SCHNITT_E]
    p = OSM_DIR / "roads_dlm.pkl"
    stamp = (p.stat().st_mtime_ns, p.stat().st_size)
    roads = pickle.load(open(p, "rb"))
    idf = OSM_DIR / "ost2_road_ids.json"
    old = set(json.loads(idf.read_text())) if idf.exists() else set()
    roads = [r for r in roads if r["id"] not in old]
    have = {r["id"] for r in roads}
    durch, s = zonen(found)
    shapely.prepare(durch)
    new, why = [], {"haupt": 0, "durchfahrt": 0}
    for r in found:
        line = shapely.LineString(r["xy"])
        if r["hw"] in MAIN:
            why["haupt"] += 1
        elif not durch.is_empty and line.intersects(durch):
            why["durchfahrt"] += 1
        else:
            continue
        new.append(r)
    new, why["anschluss"], why["ohne_anschluss_weg"] = anschluss(new, found, roads)
    add = [r for r in new if r["id"] not in have]
    km = {}
    for r in add:
        km[r["hw"]] = km.get(r["hw"], 0) + shapely.LineString(r["xy"]).length / 1000
    print(f"{len(found)} Wege im Gebiet (westlich der Grenze), {len(new)} nach Regel {why}, {len(add)} neu, "
          f"{len(new) - len(add)} schon vorhanden")
    print("  km je Klasse:", {k: round(v, 1) for k, v in sorted(km.items(), key=lambda kv: -kv[1])},
          f"gesamt {sum(km.values()):.1f} km")
    print(f"  Ortsdurchfahrten {durch.area / 1e4:.0f} ha; ganz östlich E {ost2_grenze.SCHNITT_E:.0f} nicht übernommen: "
          f"{len([r for r in ostgrenze if r['hw'] in MAIN])} Hauptstraßen-Wege "
          f"{sum(shapely.LineString(r['xy']).length for r in ostgrenze if r['hw'] in MAIN) / 1000:.2f} km")
    if not write:
        return add
    bb = shapely.union_all([shapely.LineString(r["xy"]) for r in add]).buffer(50).bounds
    hit = attach_dlm(add, bb)
    if (p.stat().st_mtime_ns, p.stat().st_size) != stamp:
        raise SystemExit("ABBRUCH: roads_dlm.pkl wurde inzwischen von jemand anderem geändert – nichts übernommen")
    bak = OSM_DIR / "roads_dlm_vor_ost2.pkl"
    if not bak.exists():
        shutil.copy2(p, bak)
    _dump(roads + add, p)
    tmp = idf.with_name(idf.name + ".tmp")
    tmp.write_text(json.dumps(sorted(r["id"] for r in add)))
    tmp.replace(idf)
    print(f"  {hit} mit DLM-Breite, Netz (roads_dlm.pkl) jetzt {len(roads) + len(add)} Wege")
    op = DATA / "bdlm" / "ortslage.wkb"
    ob = DATA / "bdlm" / "ortslage_vor_ost2.wkb"
    if not ob.exists():
        shutil.copy2(op, ob)
    ort = shapely.from_wkb(op.read_bytes())
    neu = shapely.union_all(s.geometry.values).intersection(a)
    ort2 = shapely.union_all([ort, neu])
    tmp = op.with_name(op.name + ".tmp")
    tmp.write_bytes(shapely.to_wkb(ort2))
    tmp.replace(op)
    print(f"  Ortslage: {len(s)} Flächen im Rahmen, {(ort2.area - ort.area) / 1e6:.2f} km² dazu (nur in Stufe-2-Blöcken)")
    m = osm_maxspeed.H({r["id"] for r in add})
    for f in PBFS:
        if f.exists():
            m.apply_file(str(f))
    mp = OSM_DIR / "maxspeed.pkl"
    mb = OSM_DIR / "maxspeed_vor_ost2.pkl"
    if not mb.exists():
        shutil.copy2(mp, mb)
    ms = pickle.load(open(mp, "rb"))
    ms.update(m.out)
    _dump(ms, mp)
    print(f"  Tempolimits: {len(m.out)} der neuen Wege")
    return add


if __name__ == "__main__":
    main(write=sys.argv[1:] != ["zeigen"])
