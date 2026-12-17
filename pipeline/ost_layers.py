"""Zusatzdaten der Ost-Erweiterung Neckartal / Eberbach (config.OST_BLOCKS) übernehmen.

Wie nord_layers.py: bonfeld_layers-Funktionen mit dem Rahmen der Ost-Blöcke über Karlsruhe- und Stuttgart-Extrakt.
Gerechnet wird auf KOPIEN in build/ost/stage; erst am Ende werden die Dateien per Umbenennen ersetzt (Sicherung
*_vor_ost). Hat sich eine Zieldatei inzwischen geändert, bricht das Skript ab, statt fremde Änderungen zu überschreiben.
  areas.pkl  tracks.pkl  pois.pkl  places.pkl  rail.pkl  fuel_sites.pkl  bdlm/vegwater.pkl
  befestigte Flächen (Parkplätze, Plätze, Zufahrten im Ortsnetz Eberbach und an den Ortsdurchfahrten; Tankstellen
  in allen Ost-Blöcken) -> data/osm/ost_paved.wkb (build._paved_extra_for lädt sie nur mit AC_OST=1)
Erneuter Lauf ist gefahrlos (doppelte IDs/Geometrien werden übersprungen).
MUSS mit AC_OST=1 laufen (paved braucht die Ost-Wege aus load_roads).
Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LGL, www.lgl-bw.de, dl-de/by-2-0

AC_OST=1 python ost_layers.py
"""
import os
import pickle
import shutil

import shapely
from shapely.ops import nearest_points

import bonfeld_layers as BL
import ost_roads
from config import BUILD, DATA, OST_ACTIVE, OST_BLOCKS, OSM_DIR

STAGE = BUILD / "ost" / "stage"
FILES = [(OSM_DIR / n, STAGE / n) for n in ("areas.pkl", "tracks.pkl", "pois.pkl", "places.pkl", "rail.pkl", "fuel_sites.pkl")]
FILES.append((DATA / "bdlm" / "vegwater.pkl", STAGE / "bdlm" / "vegwater.pkl"))


def paved(A):
    """Wie nord_layers.paved, Detailzone = Ortsnetz Eberbach + Ortsdurchfahrten (ost_roads.zonen)."""
    import paved as PV
    from roads import load_roads
    allx = ost_roads.area()
    roads = load_roads()
    mine = [r for r in roads if r["line"].intersects(allx)]
    stadt, durch, _ = ost_roads.zonen(mine)
    zone = shapely.union_all([stadt, durch]).intersection(allx)
    shapely.prepare(zone)
    rtree = shapely.STRtree([r["line"] for r in roads])
    parts, stat = [], {}
    for key, name in (("parking", "Parkflächen"), ("pedestrian", "Plätze")):
        n = 0
        for rec in A[key]:
            if rec.get("access") == "no" or rec.get("layer", "").startswith("-") or rec.get("covered") == "yes":
                continue
            g = shapely.from_wkb(rec["wkb"])
            if g.is_empty or not zone.intersects(g):
                continue
            parts.append(g.buffer(0.2))
            n += 1
        stat[name] = n
    n = 0
    for w in A["service"]:
        if w["bridge"] or len(w["xy"]) < 2:
            continue
        line = shapely.LineString(w["xy"])
        if line.length < 3 or not zone.intersects(line):
            continue
        parts.append(line.buffer(PV.SERVICE_W / 2, quad_segs=2))
        n += 1
    stat["Zufahrten"] = n
    sites = []
    for f in A["fuel"]:
        g = shapely.from_wkb(f["wkb"]).buffer(1.5) if f["kind"] == "area" else shapely.Point(*f["xy"]).buffer(PV.FUEL_R)
        if not allx.intersects(g):
            continue
        near = [roads[i] for i in rtree.query(g, predicate="dwithin", distance=40.0)
                if not roads[i]["bridge"] and not roads[i]["tunnel"] and not roads[i]["hw"].startswith("motorway")]
        if not near:
            continue
        parts.append(g)
        near.sort(key=lambda r: r["line"].distance(g))
        for r in near[:2]:
            if r["line"].distance(g) < 30:
                a, b = nearest_points(r["line"], g)
                if a.distance(b) > 0.2:
                    parts.append(shapely.LineString([a, b]).buffer(3.5, cap_style="flat").buffer(0.5))
        sites.append(dict(id=f["id"], xy=f["xy"], brand=f["brand"], name=f["name"], wkb=shapely.to_wkb(g), road=int(near[0]["id"])))
    stat["Tankstellen"] = len(sites)
    fp = STAGE / "fuel_sites.pkl"
    F = pickle.load(open(fp, "rb")) if fp.exists() else []
    have = {s["id"] for s in F}
    with open(fp, "wb") as fh:
        pickle.dump(F + [s for s in sites if s["id"] not in have], fh)
    g = shapely.make_valid(shapely.union_all(parts)) if parts else shapely.Polygon()
    g = shapely.make_valid(shapely.set_precision(g.simplify(0.05), 0.01))
    (STAGE / "ost_paved.wkb").write_bytes(shapely.to_wkb(g))
    print("paved:", stat, f"-> {g.area / 1e4:.2f} ha befestigt (ost_paved.wkb)")


def main():
    if not OST_ACTIVE:
        raise SystemExit("Bitte mit AC_OST=1 starten (paved braucht die Ost-Wege aus load_roads).")
    (STAGE / "bdlm").mkdir(parents=True, exist_ok=True)
    stamp = {}
    for src, dst in FILES:
        shutil.copy2(src, dst)
        stamp[src] = (src.stat().st_mtime_ns, src.stat().st_size)
    BL.OSM_DIR, BL.DATA = STAGE, STAGE
    BL.PBFS = ost_roads.PBFS
    BL.E0, BL.E1 = min(e for e, _ in OST_BLOCKS), max(e for e, _ in OST_BLOCKS) + 2
    BL.N0, BL.N1 = min(n for _, n in OST_BLOCKS), max(n for _, n in OST_BLOCKS) + 2
    BL._backup = lambda p: None
    A = BL.areas()
    BL.tracks()
    BL.pois()
    BL.places()
    BL.rail()
    BL.vegwater()
    paved(A)
    for src, dst in FILES:
        if (src.stat().st_mtime_ns, src.stat().st_size) != stamp[src]:
            raise SystemExit(f"ABBRUCH: {src} wurde inzwischen von jemand anderem geändert – nichts übernommen, neu starten")
    for src, dst in FILES:
        bak = src.with_name(src.stem + "_vor_ost" + src.suffix)
        if not bak.exists():
            shutil.copy2(src, bak)
        os.replace(dst, src)
    os.replace(STAGE / "ost_paved.wkb", OSM_DIR / "ost_paved.wkb")
    print("übernommen:", ", ".join(s.name for s, _ in FILES), "+ ost_paved.wkb")


if __name__ == "__main__":
    main()
