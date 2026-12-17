"""Straßen der Erweiterungsblöcke (config.EXTRA_BLOCKS, zuerst Bonfeld) ins Netz übernehmen.

- OSM-Wege (alle Fahrstraßen wie im Kern Handschuhsheim) aus build/bonfeld/stuttgart-regbez.osm.pbf, die einen
  Erweiterungsblock schneiden; gleiche Filter und Felder wie osm_extract.py
- Fahrbahnbreite/Spurzahl aus dem Basis-DLM wie dlm.py
- angehängt an data/osm/roads_dlm.pkl (Sicherung roads_dlm_vor_bonfeld.pkl; erneuter Lauf ersetzt die eigenen Wege,
  Liste der IDs in data/osm/extra_road_ids.json)
- Ortslage der Erweiterung -> data/bdlm/ortslage.wkb (Sicherung ortslage_vor_bonfeld.wkb)
- Tempolimits der neuen Wege -> data/osm/maxspeed.pkl
ACHTUNG: osm_extract.py + dlm.py erzeugen roads_dlm.pkl aus dem Karlsruhe-Extrakt neu und kennen die Erweiterung
nicht – danach dieses Skript erneut laufen lassen.
Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LGL, www.lgl-bw.de, dl-de/by-2-0

python bonfeld_roads.py
"""
import json
import pickle
import shutil

import numpy as np
import osmium
import pyogrio
import shapely

import dlm
import osm_maxspeed
from config import BUILD, DATA, OSM_DIR, extra_boxes
from osm_extract import MAIN, MINOR, TR

# Korridor liegt teils im Regierungsbezirk Karlsruhe (Sinsheim), teils Stuttgart (Bad Rappenau) -> beide Extrakte
PBFS = [OSM_DIR / "karlsruhe-regbez.osm.pbf", BUILD / "bonfeld" / "stuttgart-regbez.osm.pbf"]


class H(osmium.SimpleHandler):
    def __init__(self, area):
        super().__init__()
        self.zone, self.roads = area, []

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
        if len(ids) < 2:
            return
        x, y = TR.transform(lonlat[:, 0], lonlat[:, 1])
        x0, y0, x1, y1 = self.zone.bounds
        if x.max() < x0 or x.min() > x1 or y.max() < y0 or y.min() > y1:
            return
        if not shapely.LineString(np.stack([x, y], 1)).intersects(self.zone):
            return
        t = w.tags
        self.roads.append(dict(
            id=w.id, hw=hw, xy=np.stack([x, y], 1), nodes=ids,
            name=t.get("name", ""), ref=t.get("ref", ""),
            lanes=t.get("lanes"), width=t.get("width"), oneway=t.get("oneway", "no"),
            bridge=t.get("bridge", "no") not in ("no",), tunnel=t.get("tunnel", "no") not in ("no",),
            layer=int(t.get("layer", "0")) if t.get("layer", "0").lstrip("-").isdigit() else 0,
            surface=t.get("surface", ""), junction=t.get("junction", ""),
        ))


def attach_dlm(roads, bb):
    df = pyogrio.read_dataframe(dlm._shp("ver01_l"), bbox=bb)
    df = df[~((df["OBJART_TXT"] == "AX_Strassenachse") & (df["FTR"].astype(str) == "2000"))]
    lines = list(df.geometry.values)
    brf, fsz = df["BRF"].astype(float).values, df["FSZ"].astype(float).values
    tree = shapely.STRtree(lines)
    hit = 0
    for r in roads:
        line = shapely.LineString(r["xy"])
        r["brf"] = r["fsz"] = None
        if line.length < 1:
            continue
        ss = np.arange(0, line.length, 10.0) + min(5.0, line.length / 2)
        ss = ss[ss < line.length]
        pts = shapely.points([line.interpolate(s).coords[0] for s in ss])
        idx, dist = tree.query_nearest(pts, max_distance=dlm.MAX_D, return_distance=True, all_matches=False)
        b_vals, f_vals = [], []
        for pi, li in zip(*idx):
            dw = dlm._dir(line, ss[pi])
            dl = dlm._dir(lines[li], lines[li].project(pts[pi]))
            if abs(float(dw @ dl)) < np.cos(np.radians(dlm.MAX_ANG)):
                continue
            if not np.isnan(brf[li]):
                b_vals.append(brf[li])
            if not np.isnan(fsz[li]) and fsz[li] > 0:
                f_vals.append(fsz[li])
        r["brf"] = float(np.median(b_vals)) if len(b_vals) >= max(1, len(ss) // 3) else None
        r["fsz"] = int(round(np.median(f_vals))) if f_vals else None
        hit += r["brf"] is not None
    return hit


def main():
    area = shapely.union_all([shapely.box(*b) for b in extra_boxes()])
    h = H(area)
    for f in PBFS:
        h.apply_file(str(f), locations=True)
    new = list({r["id"]: r for r in h.roads}.values())
    bb = shapely.union_all([shapely.LineString(r["xy"]) for r in new]).buffer(50).bounds
    hit = attach_dlm(new, bb)
    # an das Netz anhängen
    p = OSM_DIR / "roads_dlm.pkl"
    bak = OSM_DIR / "roads_dlm_vor_bonfeld.pkl"
    if not bak.exists():
        shutil.copy2(p, bak)
    roads = pickle.load(open(p, "rb"))
    idf = OSM_DIR / "extra_road_ids.json"
    old = set(json.loads(idf.read_text())) if idf.exists() else set()
    roads = [r for r in roads if r["id"] not in old]
    have = {r["id"] for r in roads}
    add = [r for r in new if r["id"] not in have]
    pickle.dump(roads + add, open(p, "wb"))
    idf.write_text(json.dumps(sorted(r["id"] for r in add)))
    km = {}
    for r in add:
        km[r["hw"]] = km.get(r["hw"], 0) + shapely.LineString(r["xy"]).length / 1000
    print(f"{len(add)} neue Wege ({len(new) - len(add)} schon vorhanden), {hit} mit DLM-Breite, Netz jetzt {len(roads) + len(add)} Wege")
    print("  km je Klasse:", {k: round(v, 1) for k, v in sorted(km.items(), key=lambda kv: -kv[1])})
    # Ortslage
    op = DATA / "bdlm" / "ortslage.wkb"
    ob = DATA / "bdlm" / "ortslage_vor_bonfeld.wkb"
    if not ob.exists():
        shutil.copy2(op, ob)
    ort = shapely.from_wkb(ob.read_bytes())
    x0, y0, x1, y1 = area.bounds
    s = pyogrio.read_dataframe(dlm._shp("sie01_f"), bbox=(x0 - 200, y0 - 200, x1 + 200, y1 + 200))
    ort2 = shapely.union_all([ort] + list(s.geometry.values))
    op.write_bytes(shapely.to_wkb(ort2))
    print(f"  Ortslage: +{len(s)} Flächen, {(ort2.area - ort.area) / 1e6:.2f} km² dazu")
    # Tempolimits
    m = osm_maxspeed.H({r["id"] for r in add})
    for f in PBFS:
        m.apply_file(str(f))
    mp = OSM_DIR / "maxspeed.pkl"
    ms = pickle.load(open(mp, "rb"))
    ms.update(m.out)
    pickle.dump(ms, open(mp, "wb"))
    print(f"  Tempolimits: {len(m.out)} der neuen Wege")


if __name__ == "__main__":
    main()
