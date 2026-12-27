"""Parkanlagen aus OpenStreetMap: Wege, Spielplätze, Brunnen, Denkmäler, Papierkörbe, Zäune/Hecken/Mauern.

Vorher: Parks waren nur Gelände mit Luftbild und Bäumen (Werderplatz sogar eine Asphaltfläche), Parkwege gab es nicht.

    python parks.py scan       # OSM-Extrakt lesen -> data/osm/parks.pkl (einige Minuten)
    python parks.py wege       # -> data/osm/park_paths.pkl (liest build._tracks(): Schotter-/Pflasterwege im Blockbau)
    python parks.py            # -> build/parks.kn5 (Ausstattung, rein sichtbar, ohne Kollision)
    python parks.py liste      # Parks mit Namen und Inhalt, betroffene 2-km-Blöcke

Parkwege werden wie Feld-/Waldwege gebaut (build._track_polys): Teil des Geländenetzes, befahrbar, Schotter = 1DIRT.
Nach `wege` müssen die betroffenen Blöcke neu gebaut werden. Daten: (c) OpenStreetMap-Mitwirkende, ODbL
"""
import pickle
import sys

import numpy as np
import shapely

from config import BUILD, E_MIN, E_MAX, N_MIN, N_MAX, ORIGIN_E, ORIGIN_N, OSM_DIR

FILE = OSM_DIR / "parks.pkl"
PATHS = OSM_DIR / "park_paths.pkl"
BASE_H = 100.0
PARK_BUF = 3.0                 # m um die Parkfläche: Wege/Objekte am Rand zählen dazu
PATH_HW = ("footway", "path", "steps", "pedestrian", "cycleway")
HARD = ("asphalt", "concrete", "paved", "paving_stones", "sett", "cobblestone", "concrete:plates", "unhewn_cobblestone",
        "bricks", "pebblestone", "metal", "wood")
SKIP_SURFACE = ("grass", "ground", "earth", "mud", "sand", "woodchips")
NODE_KEYS = ("playground", "amenity", "historic", "highway", "man_made", "natural")
NODE_AMENITY = ("fountain", "waste_basket")


def _is_park(t):
    le = t.get("leisure")
    if t.get("access") in ("private", "no"):
        return False
    if le in ("park", "playground"):
        return True
    if le == "garden":
        return bool(t.get("name")) or t.get("access") in ("yes", "public", "permissive") or t.get("garden:type") in (
            "botanical", "public", "castle", "monastery", "community")
    return t.get("landuse") == "village_green"


def scan():
    import osmium
    from pyproj import Transformer

    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    inv = Transformer.from_crs(25832, 4326, always_xy=True)
    lo = inv.transform(E_MIN * 1000 - 2000, N_MIN * 1000 - 2000)
    hi = inv.transform(E_MAX * 1000 + 2000, N_MAX * 1000 + 2000)
    fab = osmium.geom.WKBFactory()
    x0, x1, y0, y1 = E_MIN * 1000, E_MAX * 1000, N_MIN * 1000, N_MAX * 1000

    def utm(g):
        return shapely.make_valid(shapely.transform(g, lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1]))))

    class Areas(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.parks, self.polys = [], []

        def area(self, a):
            t = a.tags
            park = _is_park(t)
            obj = t.get("playground") or (t.get("amenity") == "fountain") or t.get("landuse") == "flowerbed"
            if not (park or obj):
                return
            try:
                g = utm(shapely.from_wkb(fab.create_multipolygon(a)))
            except Exception:  # noqa: BLE001
                return
            if g.is_empty:
                return
            c = g.centroid
            if not (x0 <= c.x <= x1 and y0 <= c.y <= y1):
                return
            rec = dict(id=a.orig_id(), wkb=shapely.to_wkb(g), name=t.get("name", ""), tags=dict(t))
            if park:
                rec["kind"] = t.get("leisure") or t.get("landuse")
                self.parks.append(rec)
            if obj:
                self.polys.append(rec)

    A = Areas()
    A.apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True)
    geoms = [shapely.from_wkb(r["wkb"]).buffer(PARK_BUF) for r in A.parks]
    tree = shapely.STRtree(geoms)
    print(len(A.parks), "Parks/Spielplätze/Gärten,", len(A.polys), "Flächenobjekte", flush=True)

    class Rest(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.paths, self.lines, self.nodes = [], [], []

        def node(self, n):
            t = n.tags
            if not (t.get("playground") or t.get("amenity") in NODE_AMENITY or t.get("historic") == "memorial"
                    or t.get("highway") == "street_lamp"):
                return
            loc = n.location
            if not (lo[0] <= loc.lon <= hi[0] and lo[1] <= loc.lat <= hi[1]):
                return
            x, y = tr.transform(loc.lon, loc.lat)
            i = tree.query(shapely.Point(x, y), predicate="intersects")
            if len(i):
                self.nodes.append(dict(id=n.id, xy=(x, y), tags=dict(t), park=A.parks[int(i[0])]["id"]))

        def way(self, w):
            t = w.tags
            hw = t.get("highway")
            path = hw in PATH_HW and t.get("footway") not in ("sidewalk", "crossing", "traffic_island") \
                and t.get("area") != "yes" and not t.get("bridge") and not t.get("tunnel") and t.get("indoor") != "yes" \
                and t.get("access") not in ("private", "no")
            line = t.get("barrier") in ("fence", "hedge", "wall", "retaining_wall") or t.get("natural") == "tree_row"
            if not (path or line):
                return
            try:
                ll = np.array([(nd.lon, nd.lat) for nd in w.nodes if nd.location.valid()])
            except Exception:  # noqa: BLE001
                return
            if len(ll) < 2 or not (lo[0] <= ll[0, 0] <= hi[0] and lo[1] <= ll[0, 1] <= hi[1]):
                return
            xy = np.column_stack(tr.transform(ll[:, 0], ll[:, 1]))
            ls = shapely.LineString(xy)
            idx = tree.query(ls, predicate="intersects")
            if not len(idx):
                return
            inside = shapely.union_all([geoms[int(i)] for i in idx])
            part = ls.intersection(inside)
            if part.length < 3.0:
                return
            rec = dict(id=w.id, tags=dict(t), park=A.parks[int(idx[0])]["id"], share=part.length / max(ls.length, 1e-6))
            if rec["share"] >= 0.6:
                rec["xy"] = [xy]
            else:
                rec["xy"] = [np.asarray(g.coords) for g in getattr(part, "geoms", [part])
                             if g.geom_type == "LineString" and g.length >= 3.0]
            if not rec["xy"]:
                return
            (self.paths if path else self.lines).append(rec)

    R = Rest()
    R.apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True)
    pickle.dump(dict(parks=A.parks, polys=A.polys, paths=R.paths, lines=R.lines, nodes=R.nodes), open(FILE, "wb"))
    print(len(R.paths), "Wege,", len(R.lines), "Zäune/Hecken/Mauern/Baumreihen,", len(R.nodes), "Punkte ->", FILE)


def _width(t):
    try:
        w = float(str(t.get("width", "")).replace(",", ".").replace("m", "").strip())
        return float(np.clip(w, 1.2, 5.0))
    except ValueError:
        pass
    if t.get("highway") == "pedestrian":
        return 4.0
    if t.get("surface") in ("dirt",) or t.get("highway") == "path" and not t.get("surface"):
        return 1.5
    return 2.4


def paths():
    """Parkwege im Format der Feldwege (build._tracks): Schotter (tracktype grade2) oder fest (grade1), Breite w."""
    D = pickle.load(open(FILE, "rb"))
    out, skipped = [], 0
    for p in D["paths"]:
        t = p["tags"]
        sf = t.get("surface", "")
        if sf in SKIP_SURFACE:
            skipped += 1
            continue
        hard = sf in HARD or t.get("highway") in ("steps", "cycleway") and not sf
        for k, xy in enumerate(p["xy"]):
            if len(xy) >= 2:
                out.append(dict(id=p["id"], hw="track", xy=[tuple(map(float, c)) for c in xy], nodes=[], name=t.get("name", ""),
                                tracktype="grade1" if hard else "grade2", surface=sf, bridge=False, tunnel=False,
                                w=_width(t), park=p["park"]))
    pickle.dump(out, open(PATHS, "wb"))
    L = sum(shapely.LineString(o["xy"]).length for o in out)
    hardn = sum(o["tracktype"] == "grade1" for o in out)
    print(f"{len(out)} Wegstücke, {L / 1000:.1f} km ({hardn} fest, {len(out) - hardn} Schotter), {skipped} unbefestigte ausgelassen -> {PATHS}")
    print("betroffene 2-km-Blöcke:", " ".join(f"{e}_{n}" for e, n in sorted(blocks_of(out))))


def blocks_of(recs):
    bl = set()
    for o in recs:
        xy = np.asarray(o["xy"], float)
        for x, y in xy[:: max(1, len(xy) // 20)].tolist() + [xy[-1].tolist()]:
            ke, kn = int(x // 1000), int(y // 1000)
            bl.add((ke - (ke + 1) % 2, kn - kn % 2))
    return bl


def listing():
    D = pickle.load(open(FILE, "rb"))
    from collections import Counter
    print({k: len(v) for k, v in D.items()})
    print("Parks nach Art:", Counter(p["kind"] for p in D["parks"]))
    print("Punkte:", Counter(next(f"{k}={n['tags'][k]}" for k in NODE_KEYS if k in n["tags"]) for n in D["nodes"]).most_common(40))
    print("Linien:", Counter(n["tags"].get("barrier") or "tree_row" for n in D["lines"]))
    print("Flächen:", Counter(n["tags"].get("playground") or n["tags"].get("amenity") or n["tags"].get("landuse") for n in D["polys"]).most_common(20))
    print("Wege nach Belag:", Counter(p["tags"].get("surface", "?") for p in D["paths"]).most_common(25))
    for p in D["parks"]:
        if any(x in p["name"] for x in ("Graham", "Werder")):
            g = shapely.from_wkb(p["wkb"])
            print(p["id"], p["name"], p["kind"], round(g.area), [round(v) for v in g.bounds],
                  "Wege", sum(q["park"] == p["id"] for q in D["paths"]), "Punkte", sum(q["park"] == p["id"] for q in D["nodes"]))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "scan":
        scan()
    elif cmd == "wege":
        paths()
    elif cmd == "liste":
        listing()
    else:
        import parks_build
        parks_build.build()
