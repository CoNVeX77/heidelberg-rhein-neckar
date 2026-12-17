"""Grünflächen aus reinen Platz-Umrissen aussparen.

Ursache: osm_areas.py nimmt neben highway=pedestrian auch place=square als „Platz“; paved.py asphaltiert beides.
place=square ist aber oft nur der UMRISS eines benannten Platzes (Bismarckplatz Heidelberg, Weg 565322208,
13.681 m², schließt den Bismarckgarten mit ein).

Dieses Skript korrigiert NUR data/osm/paved_extra.wkb und nur innerhalb solcher Umrisse:
    neu = alt − (Platz-Umriss ∩ Grünfläche), wieder hinzu kommt alles, was paved.py dort ausdrücklich befestigt
    (Parkflächen, highway=pedestrian-Flächen, Zufahrtswege).
paved.py selbst wird NICHT neu ausgeführt (es würde fuel_sites.pkl ohne die Bonfeld-Tankstellen neu schreiben).

    python paved_plaetze.py scan     # OSM-Extrakt lesen -> data/osm/plaetze_gruen.pkl (einige Minuten)
    python paved_plaetze.py pruefen  # nur auflisten, was sich ändern würde
    python paved_plaetze.py anwenden # paved_extra.wkb schreiben (Sicherung paved_extra_vor_plaetze.wkb)
Daten: (c) OpenStreetMap-Mitwirkende, ODbL
"""
import pickle
import sys

import numpy as np
import shapely

from config import E_MIN, E_MAX, N_MIN, N_MAX, OSM_DIR

FILE = OSM_DIR / "plaetze_gruen.pkl"
PAVED = OSM_DIR / "paved_extra.wkb"
BACKUP = OSM_DIR / "paved_extra_vor_plaetze.wkb"
GREEN_LEISURE = ("park", "garden", "playground")
GREEN_LANDUSE = ("grass", "village_green", "flowerbed", "meadow", "forest", "cemetery", "recreation_ground")
GREEN_NATURAL = ("wood", "scrub", "grassland", "shrubbery")
MIN_CUT = 20.0          # m²: kleinere Überschneidungen bleiben, wie sie sind


def scan():
    import osmium
    from pyproj import Transformer

    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    fab = osmium.geom.WKBFactory()
    x0, x1, y0, y1 = E_MIN * 1000, E_MAX * 1000, N_MIN * 1000, N_MAX * 1000

    class H(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.squares, self.green = [], []

        def area(self, a):
            t = a.tags
            sq = t.get("place") == "square" and t.get("highway") != "pedestrian"
            gr = (t.get("leisure") in GREEN_LEISURE or t.get("landuse") in GREEN_LANDUSE
                  or t.get("natural") in GREEN_NATURAL)
            if not (sq or gr):
                return
            try:
                g = shapely.from_wkb(fab.create_multipolygon(a))
            except Exception:  # noqa: BLE001
                return
            g = shapely.make_valid(shapely.transform(g, lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1]))))
            if g.is_empty:
                return
            c = g.centroid
            if not (x0 <= c.x <= x1 and y0 <= c.y <= y1):
                return
            rec = dict(id=a.orig_id(), wkb=shapely.to_wkb(g), name=t.get("name", ""))
            if sq:
                rec["tags"] = dict(t)
                self.squares.append(rec)
            else:
                rec["what"] = t.get("leisure") or t.get("landuse") or t.get("natural")
                self.green.append(rec)

    h = H()
    h.apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True)
    pickle.dump(dict(squares=h.squares, green=h.green), open(FILE, "wb"))
    print(len(h.squares), "Platz-Umrisse ohne highway=pedestrian,", len(h.green), "Grünflächen ->", FILE)


def plan():
    """-> (zu entfernende Fläche, Liste je Platz)"""
    D = pickle.load(open(FILE, "rb"))
    A = pickle.load(open(OSM_DIR / "areas.pkl", "rb"))
    import paved as PV
    old = shapely.from_wkb(PAVED.read_bytes())
    shapely.prepare(old)
    greens = [shapely.from_wkb(r["wkb"]) for r in D["green"]]
    what = [r["what"] for r in D["green"]]
    # Plätze, die selbst als Park erfasst sind (Werderplatz: place=square UND leisure=park am selben Weg)
    for r in D["squares"]:
        tg = r.get("tags", {})
        if tg.get("leisure") in GREEN_LEISURE or tg.get("landuse") in GREEN_LANDUSE:
            greens.append(shapely.from_wkb(r["wkb"]))
            what.append(tg.get("leisure") or tg.get("landuse"))
    gtree = shapely.STRtree(greens)
    sq_ids = {r["id"] for r in D["squares"]}
    # was paved.py ausdrücklich befestigt (gleiche Filter wie dort)
    keep = []
    for key in ("parking", "pedestrian"):
        for rec in A[key]:
            if key == "pedestrian" and rec["id"] in sq_ids:
                continue
            if rec.get("access") == "no" or rec.get("layer", "").startswith("-") or rec.get("covered") == "yes":
                continue
            keep.append(shapely.from_wkb(rec["wkb"]).buffer(0.2))
    for w in A["service"]:
        if w["bridge"] or len(w["xy"]) < 2:
            continue
        keep.append(shapely.LineString(w["xy"]).buffer(PV.SERVICE_W / 2, quad_segs=2))
    ktree = shapely.STRtree(keep)
    cuts, rows = [], []
    for r in D["squares"]:
        s = shapely.from_wkb(r["wkb"])
        if not old.intersects(s):
            continue
        gi = gtree.query(s, predicate="intersects")
        if not len(gi):
            continue
        cut = shapely.intersection(s.buffer(0.3), shapely.union_all([greens[i] for i in gi]))
        ki = ktree.query(cut, predicate="intersects")
        if len(ki):
            cut = shapely.difference(cut, shapely.union_all([keep[i] for i in ki]))
        cut = shapely.intersection(cut, old)
        if cut.area < MIN_CUT:
            continue
        cuts.append(cut)
        c = s.centroid
        rows.append((cut.area, r["id"], r["name"], s.area, c.x, c.y,
                     sorted({what[i] for i in gi})))
    return old, (shapely.union_all(cuts) if cuts else shapely.Polygon()), rows


def main(apply):
    old, cut, rows = plan()
    for a, i, name, sa, x, y, what in sorted(rows, reverse=True):
        print(f"  {a:7.0f} m² Grün aus Platz {i} '{name}' ({sa:.0f} m², E{x:.0f} N{y:.0f}) {what}")
    blocks = set()
    for p in getattr(cut, "geoms", [cut]):
        if p.is_empty:
            continue
        b = p.bounds
        for ke in range(int((b[0] - 5) // 1000), int((b[2] + 5) // 1000) + 1):
            for kn in range(int((b[1] - 5) // 1000), int((b[3] + 5) // 1000) + 1):
                blocks.add((ke - (ke + 1) % 2, kn - kn % 2))
    print(f"{len(rows)} Plätze, {cut.area:.0f} m² weniger Asphalt, betroffene 2-km-Blöcke: {sorted(blocks)}")
    if not apply or cut.is_empty:
        return
    new = shapely.make_valid(shapely.set_precision(shapely.difference(old, cut), 0.01))
    if not BACKUP.exists():
        BACKUP.write_bytes(PAVED.read_bytes())
    PAVED.write_bytes(shapely.to_wkb(new))
    print(f"paved_extra.wkb: {old.area:.0f} -> {new.area:.0f} m² (Sicherung {BACKUP.name})")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "pruefen"
    if cmd == "scan":
        scan()
    else:
        main(cmd == "anwenden")
