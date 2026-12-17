"""Straßen der Ost-Erweiterung Neckartal / Eberbach / badischer Odenwald (config.OST_BLOCKS) ins Netz übernehmen
.

Wie nord_roads.py:
- Hauptnetz (Autobahn bis Kreisstraße) in allen Ost-Blöcken
- Ortsnetz Eberbach (Stadt): ALLE Fahrstraßen in der Ortslage „Eberbach“ des Basis-DLM (+30 m) wie bei Bonfeld
- Ortsdurchfahrten im Neckartal: Nebenstraßen in der Ortslage, die höchstens DURCH_M m von der B 37 / B 45 liegen
  (Pleutersbach, Rockenau, Lindach, Zwingenberg, Neckargerach …)
- Fahrbahnbreite/Spurzahl aus dem Basis-DLM (bonfeld_roads.attach_dlm)
- angehängt an data/osm/roads_dlm.pkl (Sicherung roads_dlm_vor_ost.pkl; erneuter Lauf ersetzt nur die eigenen Wege,
  IDs in data/osm/ost_road_ids.json), geschrieben über Zwischendatei + Umbenennen.
  roads.load_roads lässt diese Wege OHNE AC_OST=1 weg.
- Ortslage -> data/bdlm/ortslage.wkb (Sicherung ortslage_vor_ost.wkb): NUR der Teil innerhalb der Ost-Blöcke wird
  angefügt -> im bisherigen Kartengebiet ändert sich nichts. Tempolimits der neuen Wege -> data/osm/maxspeed.pkl
ACHTUNG: osm_extract.py + dlm.py erzeugen roads_dlm.pkl neu – danach bonfeld_roads.py, nord_roads.py UND dieses
Skript wiederholen. Mit AC_OST=1 NICHT bonfeld_roads.py/bonfeld_layers.py laufen lassen (die würden die Ost-Blöcke
als Bonfeld-Blöcke mit allen Straßen behandeln).
Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LGL, www.lgl-bw.de, dl-de/by-2-0

python ost_roads.py            # übernehmen
python ost_roads.py zeigen     # nur zählen, nichts schreiben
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
from config import BUILD, DATA, OST_BLOCKS, OSM_DIR
from osm_extract import MAIN

PBFS = [OSM_DIR / "karlsruhe-regbez.osm.pbf", BUILD / "bonfeld" / "stuttgart-regbez.osm.pbf"]
DURCH_M = 150.0                  # m: Nebenstraßen in Ortslage so nah an B 37 / B 45 = Ortsdurchfahrt
STADT = "Eberbach"               # Ortslage (Basis-DLM, NAM) mit vollem Ortsnetz
STADT_PUNKT = (498900, 5479000)  # Mitte Eberbach (OSM place)
# Brücken-Sackgassen weglassen – Im Hoffeld 312835540 (Neckargerach, Westende
# 18 m über Gelände; die OSM-Brücke 312835539/541 schließt nicht ans Netz an) und Dienstweg-Brücke 518760286 (Eberbach,
# Ende 2 m über Gelände).
DROP = {312835540, 518760286}


def _refs(r):
    return [q.strip() for q in (r.get("ref") or "").split(";")]


def _dump(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def area():
    return shapely.union_all([shapely.box(e * 1000, n * 1000, e * 1000 + 2000, n * 1000 + 2000) for e, n in OST_BLOCKS])


def zonen(found):
    """(Eberbach-Ortsnetz, Ortsdurchfahrten) als Flächen."""
    a = area()
    x0, y0, x1, y1 = a.bounds
    s = pyogrio.read_dataframe(dlm._shp("sie01_f"), bbox=(x0 - 200, y0 - 200, x1 + 200, y1 + 200))
    ort = shapely.union_all(s.geometry.values)
    p = shapely.Point(*STADT_PUNKT)
    stadt = shapely.union_all([g for g, nm in zip(s.geometry.values, s["NAM"].astype(str))
                               if nm == STADT and g.distance(p) < 3000]).buffer(30)
    haupt = [shapely.LineString(r["xy"]) for r in found if {"B 37", "B 45"} & set(_refs(r))]
    durch = shapely.union_all(haupt).buffer(DURCH_M).intersection(ort.buffer(20)) if haupt else shapely.Polygon()
    return stadt, durch, s


def anschluss(new, found, roads, runden=3):
    """Nebenstraßen-Inseln ohne Verbindung zum Netz (z. B. Wingert/Heidung in Neckargerach)
    über die kürzesten OSM-Verbindungswege aus `found` anschließen (bis `runden` Wege tief); was danach noch eine
    Insel ist, wird weggelassen. -> (Liste, Zahl ergänzt, Zahl weggelassen)"""
    def comp(ways):
        par = {}

        def f(a):
            while par.setdefault(a, a) != a:
                par[a] = par[par[a]]
                a = par[a]
            return a
        for r in ways:
            for nd in r["nodes"][1:]:
                a, b = f(r["nodes"][0]), f(nd)
                if a != b:
                    par[a] = b
        return f
    box = area().buffer(3000)
    base = [r for r in roads if box.intersects(shapely.LineString(r["xy"]))]
    sel = {r["id"]: r for r in new}
    pool = {r["id"]: r for r in found if r["id"] not in sel}
    added = 0
    for _ in range(runden + 1):
        ways = base + list(sel.values())
        f = comp(ways)
        size = {}
        for r in ways:
            size[f(r["nodes"][0])] = size.get(f(r["nodes"][0]), 0) + shapely.LineString(r["xy"]).length
        main = max(size, key=size.get)
        iso = [r for r in sel.values() if f(r["nodes"][0]) != main]
        if not iso or _ == runden:
            break
        isonodes = {nd for r in iso for nd in r["nodes"]}
        nodes_all = {nd for r in ways for nd in r["nodes"]}
        # 1) Wege, die eine Insel direkt mit dem Hauptnetz verbinden; 2) sonst Wege, die an eine Insel stoßen
        direct = [r for r in pool.values() if isonodes & set(r["nodes"]) and
                  any(f(nd) == main for nd in r["nodes"] if nd in nodes_all)]
        cand = direct or [r for r in pool.values() if isonodes & set(r["nodes"])]
        if not cand:
            break
        for r in cand:
            sel[r["id"]] = pool.pop(r["id"])
            added += 1
    ways = base + list(sel.values())
    f = comp(ways)
    size = {}
    for r in ways:
        size[f(r["nodes"][0])] = size.get(f(r["nodes"][0]), 0) + shapely.LineString(r["xy"]).length
    main = max(size, key=size.get)
    drop = {i for i, r in sel.items() if f(r["nodes"][0]) != main and r["hw"] not in MAIN}
    return [r for i, r in sel.items() if i not in drop], added, len(drop)


def main(write=True):
    a = area()
    h = H(a)
    for f in PBFS:
        h.apply_file(str(f), locations=True)
    found = list({r["id"]: r for r in h.roads}.values())
    found = [r for r in found if r["id"] not in DROP]
    p = OSM_DIR / "roads_dlm.pkl"
    stamp = (p.stat().st_mtime_ns, p.stat().st_size)
    roads = pickle.load(open(p, "rb"))
    idf = OSM_DIR / "ost_road_ids.json"
    old = set(json.loads(idf.read_text())) if idf.exists() else set()
    roads = [r for r in roads if r["id"] not in old]
    have = {r["id"] for r in roads}
    stadt, durch, s = zonen(found)
    shapely.prepare(stadt)
    shapely.prepare(durch)
    new, why = [], {"haupt": 0, "stadt": 0, "durchfahrt": 0}
    for r in found:
        line = shapely.LineString(r["xy"])
        if r["hw"] in MAIN:
            why["haupt"] += 1
        elif line.intersects(stadt):
            why["stadt"] += 1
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
    print(f"{len(found)} Wege im Gebiet, {len(new)} nach Regel {why}, {len(add)} neu, {len(new) - len(add)} schon vorhanden")
    print("  km je Klasse:", {k: round(v, 1) for k, v in sorted(km.items(), key=lambda kv: -kv[1])},
          f"gesamt {sum(km.values()):.1f} km")
    print(f"  Zone Eberbach {stadt.area / 1e4:.0f} ha, Ortsdurchfahrten {durch.area / 1e4:.0f} ha")
    if not write:
        return
    bb = shapely.union_all([shapely.LineString(r["xy"]) for r in add]).buffer(50).bounds
    hit = attach_dlm(add, bb)
    if (p.stat().st_mtime_ns, p.stat().st_size) != stamp:
        raise SystemExit("ABBRUCH: roads_dlm.pkl wurde inzwischen von jemand anderem geändert – nichts übernommen")
    bak = OSM_DIR / "roads_dlm_vor_ost.pkl"
    if not bak.exists():
        shutil.copy2(p, bak)
    _dump(roads + add, p)
    tmp = idf.with_name(idf.name + ".tmp")
    tmp.write_text(json.dumps(sorted(r["id"] for r in add)))
    os.replace(tmp, idf)
    print(f"  {hit} mit DLM-Breite, Netz (roads_dlm.pkl) jetzt {len(roads) + len(add)} Wege")
    # Ortslage: nur innerhalb der Ost-Blöcke anfügen (wiederholbar: Vereinigung)
    op = DATA / "bdlm" / "ortslage.wkb"
    ob = DATA / "bdlm" / "ortslage_vor_ost.wkb"
    if not ob.exists():
        shutil.copy2(op, ob)
    ort = shapely.from_wkb(op.read_bytes())
    neu = shapely.union_all(s.geometry.values).intersection(a)
    ort2 = shapely.union_all([ort, neu])
    tmp = op.with_name(op.name + ".tmp")
    tmp.write_bytes(shapely.to_wkb(ort2))
    os.replace(tmp, op)
    print(f"  Ortslage: {len(s)} Flächen im Rahmen, {(ort2.area - ort.area) / 1e6:.2f} km² dazu (nur in Ost-Blöcken)")
    # Tempolimits
    m = osm_maxspeed.H({r["id"] for r in add})
    for f in PBFS:
        m.apply_file(str(f))
    mp = OSM_DIR / "maxspeed.pkl"
    mb = OSM_DIR / "maxspeed_vor_ost.pkl"
    if not mb.exists():
        shutil.copy2(mp, mb)
    ms = pickle.load(open(mp, "rb"))
    ms.update(m.out)
    _dump(ms, mp)
    print(f"  Tempolimits: {len(m.out)} der neuen Wege")


if __name__ == "__main__":
    main(write=sys.argv[1:] != ["zeigen"])
