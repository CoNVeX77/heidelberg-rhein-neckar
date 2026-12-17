"""Zusatzdaten der Erweiterungsblöcke (config.EXTRA_BLOCKS: A-6-Korridor + Bonfeld) übernehmen.

Lässt die vorhandenen Extraktoren mit dem Rahmen der Erweiterung über BEIDE OSM-Extrakte (Karlsruhe + Stuttgart)
laufen und hängt die Ergebnisse an die bestehenden Dateien an (Sicherung *_vor_bonfeld, erneuter Lauf ist gefahrlos:
doppelte IDs/Geometrien werden übersprungen):
  osm_areas  -> areas.pkl     osm_tracks -> tracks.pkl    osm_pois -> pois.pkl
  osm_places -> places.pkl    osm_rail   -> rail.pkl      vegwater -> bdlm/vegwater.pkl
  befestigte Flächen (Parkplätze, Plätze, Zufahrten in den Bonfeld-Blöcken; Tankstellen überall) -> bonfeld_paved.wkb
Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LGL, www.lgl-bw.de, dl-de/by-2-0

python bonfeld_layers.py
"""
import pickle
import shutil

import numpy as np
import shapely

from config import BUILD, DATA, EXTRA_BLOCKS, OSM_DIR, extra_boxes

PBFS = [OSM_DIR / "karlsruhe-regbez.osm.pbf", BUILD / "bonfeld" / "stuttgart-regbez.osm.pbf"]
E0 = min(e for e, _ in EXTRA_BLOCKS)
E1 = max(e for e, _ in EXTRA_BLOCKS) + 2
N0 = min(n for _, n in EXTRA_BLOCKS)
N1 = max(n for _, n in EXTRA_BLOCKS) + 2
DETAIL = [(505, 5450), (507, 5450)]              # Bonfeld: alle Zufahrten/Parkflächen wie im Heidelberger Kern


def _backup(p):
    b = p.with_name(p.stem + "_vor_bonfeld" + p.suffix)
    if p.exists() and not b.exists():
        shutil.copy2(p, b)


def _patch(mod):
    mod.E_MIN, mod.E_MAX, mod.N_MIN, mod.N_MAX = E0, E1, N0, N1
    if hasattr(mod, "X0"):
        mod.X0, mod.X1, mod.Y0, mod.Y1 = E0 * 1000, E1 * 1000, N0 * 1000, N1 * 1000


def _run(mod, locations=True):
    _patch(mod)
    h = mod.H()
    for p in PBFS:
        h.apply_file(str(p), locations=locations)
    return h


def areas():
    import osm_areas
    h = _run(osm_areas)
    p = OSM_DIR / "areas.pkl"
    _backup(p)
    A = pickle.load(open(p, "rb"))
    add = {}
    for k, lst in h.out.items():
        have = {(r["id"], r.get("kind")) for r in A.get(k, [])}
        new, seen = [], set()
        for r in lst:
            key = (r["id"], r.get("kind"))
            if key not in have and key not in seen:
                seen.add(key)
                new.append(r)
        A.setdefault(k, []).extend(new)
        add[k] = new
    pickle.dump(A, open(p, "wb"))
    print("areas:", {k: len(v) for k, v in add.items()})
    return h.out


def tracks():
    import osm_tracks
    h = _run(osm_tracks)
    p = OSM_DIR / "tracks.pkl"
    _backup(p)
    T = pickle.load(open(p, "rb"))
    have = {w["id"] for w in T}
    new = []
    for w in h.ways:
        if w["id"] not in have:
            have.add(w["id"])
            new.append(w)
    pickle.dump(T + new, open(p, "wb"))
    print(f"tracks: +{len(new)} Wege, {sum(np.linalg.norm(np.diff(w['xy'], axis=0), axis=1).sum() for w in new) / 1000:.0f} km")


def pois():
    import osm_pois
    h = _run(osm_pois)
    p = OSM_DIR / "pois.pkl"
    _backup(p)
    P = pickle.load(open(p, "rb"))
    have = {(round(x, 1), round(y, 1)) for x, y in P["pois"]}
    new = [q for q in {(round(x, 1), round(y, 1)): (x, y) for x, y in h.pois}.items() if q[0] not in have]
    havec = {c[0] for c in P["colours"]}
    newc = list({c[0]: c for c in h.colours if c[0] not in havec}.values())
    P["pois"] = np.vstack([P["pois"], np.array([v for _, v in new]).reshape(-1, 2)])
    P["colours"] = P["colours"] + newc
    pickle.dump(P, open(p, "wb"))
    print(f"pois: +{len(new)} Läden/Lokale, +{len(newc)} Gebäudefarben")


def places():
    import osm_places
    h = _run(osm_places, locations=False)
    p = OSM_DIR / "places.pkl"
    _backup(p)
    L = pickle.load(open(p, "rb"))
    have = {(a, round(x), round(y)) for a, _, x, y in L}
    new = list({(a, round(x), round(y)): (a, k, x, y) for a, k, x, y in h.out if (a, round(x), round(y)) not in have}.values())
    pickle.dump(L + new, open(p, "wb"))
    print(f"places: +{len(new)}", sorted(a for a, k, _, _ in new if k in ("city", "town", "village"))[:20])


def rail():
    import osm_rail
    h = _run(osm_rail)
    p = OSM_DIR / "rail.pkl"
    _backup(p)
    D = pickle.load(open(p, "rb"))
    out = {}
    for key, lst in (("rails", h.rails), ("nodes", h.nodes)):
        have = {r["id"] for r in D[key]}
        new = []
        for r in lst:
            if r["id"] not in have:
                have.add(r["id"])
                new.append(r)
        D[key] = D[key] + new
        out[key] = len(new)
    pickle.dump(D, open(p, "wb"))
    print("rail:", out)


def vegwater():
    import pyogrio
    import vegwater as V
    p = DATA / "bdlm" / "vegwater.pkl"
    _backup(p)
    D = pickle.load(open(p, "rb"))
    bb = (E0 * 1000 - 200, N0 * 1000 - 200, E1 * 1000 + 200, N1 * 1000 + 200)
    wald = pyogrio.read_dataframe(V._shp("veg02_f"), bbox=bb)
    have = {f[0] for f in D["forests"]}
    nf = [(shapely.to_wkb(g), str(v)) for g, v in zip(wald.geometry.values, wald["VEG"].astype(str))]
    nf = [f for f in nf if f[0] not in have]
    gew = pyogrio.read_dataframe(V._shp("gew01_f"), bbox=bb)
    havew = {w[0] for w in D["waters"]}
    nw = []
    for g, w, nm in zip(gew.geometry.values, gew["WSG"], gew["NAM"].astype(str)):
        try:
            hgt = float(w)
        except (TypeError, ValueError):
            hgt = np.nan
        b = shapely.to_wkb(g)
        if b not in havew:
            nw.append((b, hgt, nm))
    D["forests"] += nf
    D["waters"] += nw
    pickle.dump(D, open(p, "wb"))
    print(f"vegwater: +{len(nf)} Waldflächen, +{len(nw)} Gewässerflächen")


def paved(A):
    """Befestigte Zusatzflächen wie paved.py: Detailzone = Bonfeld-Blöcke, Tankstellen in allen Erweiterungsblöcken."""
    from shapely.ops import nearest_points

    import paved as PV
    from roads import load_roads
    zone = shapely.union_all([shapely.box(e * 1000, n * 1000, e * 1000 + 2000, n * 1000 + 2000) for e, n in DETAIL])
    allx = shapely.union_all([shapely.box(*b) for b in extra_boxes()])
    roads = load_roads()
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
    fp = OSM_DIR / "fuel_sites.pkl"
    _backup(fp)
    F = pickle.load(open(fp, "rb")) if fp.exists() else []
    have = {s["id"] for s in F}
    pickle.dump(F + [s for s in sites if s["id"] not in have], open(fp, "wb"))
    g = shapely.make_valid(shapely.union_all(parts)) if parts else shapely.Polygon()
    g = shapely.make_valid(shapely.set_precision(g.simplify(0.05), 0.01))
    (OSM_DIR / "bonfeld_paved.wkb").write_bytes(shapely.to_wkb(g))
    print("paved:", stat, f"-> {g.area / 1e4:.2f} ha befestigt (bonfeld_paved.wkb)")


if __name__ == "__main__":
    A = areas()
    tracks()
    pois()
    places()
    rail()
    vegwater()
    paved(A)
