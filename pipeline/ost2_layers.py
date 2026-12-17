"""Zusatzdaten der Ost-Stufe 2 (config.OST_STUFE2) übernehmen. Muster ost_layers.py (Stufe 1):
bonfeld_layers-Funktionen mit dem Rahmen der Stufe-2-Blöcke über Karlsruhe-, Stuttgart- und Hessen-Extrakt, gerechnet
auf KOPIEN in build/ost2/stage. Neu gegenüber Stufe 1: der Rahmen E 495–509 / N 5452–5486 umschließt Stufe 1 und die
A-6-Blöcke 495–499_5452. Deshalb werden NEUE Elemente, die das bestehende Kartengebiet (382 Blöcke) berühren,
  - Flächen (Parkplätze, Plätze, Dächer, Bahnsteige, Wald, Gewässer): auf den Stufe-2-Teil zugeschnitten
  - Linien (Zufahrten, Feldwege, Gleise) und Punkte (POIs, Orte, Tankstellen, Bahnknoten): weggelassen
so dass sich im bestehenden Kartengebiet nichts ändert (Nachweis build/ost2/ebenen_altgebiet.log).
  areas.pkl  tracks.pkl  pois.pkl  places.pkl  rail.pkl  fuel_sites.pkl  bdlm/vegwater.pkl  (Sicherung *_vor_ost2)
  befestigte Flächen (Ortsdurchfahrten, Tankstellen) -> data/osm/ost2_paved.wkb (build._paved_extra_for: nur AC_OST2=1)
Hat sich eine Zieldatei inzwischen geändert, bricht das Skript ab. MUSS mit AC_OST2=1 laufen.
Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LGL, www.lgl-bw.de, dl-de/by-2-0

AC_OST2=1 python ost2_layers.py [zeigen]
"""
import os
import pickle
import shutil
import sys

import numpy as np
import shapely
from shapely.ops import nearest_points

import bonfeld_layers as BL
import ost2_roads
from config import BUILD, DATA, OSM_DIR, OST2_ACTIVE, OST_STUFE2

STAGE = BUILD / "ost2" / "stage"
FILES = [(OSM_DIR / n, STAGE / n) for n in ("areas.pkl", "tracks.pkl", "pois.pkl", "places.pkl", "rail.pkl", "fuel_sites.pkl")]
FILES.append((DATA / "bdlm" / "vegwater.pkl", STAGE / "bdlm" / "vegwater.pkl"))


def alt_flaeche():
    """Bestehendes Kartengebiet (ohne Stufe 2) als Fläche."""
    import config
    blocks = [b for b in config.tiles_2km() if b not in set(OST_STUFE2)]
    return shapely.union_all([shapely.box(e * 1000, n * 1000, e * 1000 + 2000, n * 1000 + 2000) for e, n in blocks])


def paved(A, ALT):
    import paved as PV
    from roads import load_roads
    allx = ost2_roads.area()
    roads = load_roads()
    mine = [r for r in roads if r["line"].intersects(allx)]
    durch, _ = ost2_roads.zonen(mine)
    zone = durch.intersection(allx)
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
        if not allx.intersects(g) or ALT.intersects(g):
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
    g = shapely.make_valid(shapely.set_precision(g.simplify(0.05), 0.01)).difference(ALT)
    (STAGE / "ost2_paved.wkb").write_bytes(shapely.to_wkb(g))
    print("paved:", stat, f"-> {g.area / 1e4:.2f} ha befestigt (ost2_paved.wkb)")


def _poly_fix(g, ALT, stat, key):
    if not g.intersects(ALT):
        return g
    stat[key] = stat.get(key, 0) + 1
    d = shapely.make_valid(g.difference(ALT))
    return None if d.is_empty or d.area < 1.0 else d


def begrenzen(src_dst, ALT):
    """Neue Elemente (Stage gegen Original) aus dem bestehenden Kartengebiet heraushalten. -> Statistik"""
    shapely.prepare(ALT)
    st = {}
    load = lambda p: pickle.load(open(p, "rb"))  # noqa: E731
    for src, dst in src_dst:
        a, b = load(src), load(dst)
        name = src.name
        if name == "areas.pkl":
            for k in b:
                ha = {(r["id"], r.get("kind")) for r in a.get(k, [])}
                out = []
                for r in b[k]:
                    if (r["id"], r.get("kind")) in ha:
                        out.append(r)
                        continue
                    if "wkb" in r and k != "fuel":
                        g = _poly_fix(shapely.from_wkb(r["wkb"]), ALT, st, f"areas.{k} zugeschnitten")
                        if g is None:
                            st[f"areas.{k} weg"] = st.get(f"areas.{k} weg", 0) + 1
                            continue
                        r = dict(r, wkb=shapely.to_wkb(g))
                    else:
                        geom = shapely.LineString(r["xy"]) if np.asarray(r["xy"]).ndim == 2 and len(r["xy"]) > 1 else shapely.Point(*np.asarray(r["xy"]).ravel()[:2])
                        if geom.intersects(ALT):
                            st[f"areas.{k} weg"] = st.get(f"areas.{k} weg", 0) + 1
                            continue
                    out.append(r)
                b[k] = out
        elif name in ("tracks.pkl",):
            ha = {r["id"] for r in a}
            b = [r for r in b if r["id"] in ha or not shapely.LineString(r["xy"]).intersects(ALT) or
                 st.__setitem__("tracks weg", st.get("tracks weg", 0) + 1)]
        elif name == "rail.pkl":
            for k in b:
                ha = {r["id"] for r in a.get(k, [])}
                keep = []
                for r in b[k]:
                    if r["id"] in ha:
                        keep.append(r)
                        continue
                    geom = shapely.LineString(r["xy"]) if "xy" in r else shapely.Point(r["x"], r["y"])
                    if geom.intersects(ALT):
                        st[f"rail.{k} weg"] = st.get(f"rail.{k} weg", 0) + 1
                        continue
                    keep.append(r)
                b[k] = keep
        elif name == "pois.pkl":
            P0 = np.asarray(a["pois"])
            P1 = np.asarray(b["pois"])
            new = P1[len(P0):]
            m = shapely.intersects(ALT, shapely.points(new)) if len(new) else np.zeros(0, bool)
            st["pois weg"] = int(m.sum())
            b["pois"] = np.vstack([P1[:len(P0)], new[~m]]) if len(new) else P1
        elif name == "places.pkl":
            new = b[len(a):]
            keep = [q for q in new if not ALT.intersects(shapely.Point(q[2], q[3]))]
            st["places weg"] = len(new) - len(keep)
            b = list(b[:len(a)]) + keep
        elif name == "fuel_sites.pkl":
            ha = {s["id"] for s in a}
            b = [s for s in b if s["id"] in ha or not ALT.intersects(shapely.Point(*s["xy"]))]
        elif name == "vegwater.pkl":
            for k, n in (("forests", 2), ("waters", 3)):
                ha = {f[0] for f in a[k]}
                out = []
                for f in b[k]:
                    if f[0] in ha:
                        out.append(f)
                        continue
                    g = _poly_fix(shapely.from_wkb(f[0]), ALT, st, f"{k} zugeschnitten")
                    if g is None:
                        st[f"{k} weg"] = st.get(f"{k} weg", 0) + 1
                        continue
                    out.append((shapely.to_wkb(g),) + tuple(f[1:]))
                b[k] = out
        with open(dst, "wb") as fh:
            pickle.dump(b, fh)
    return st


def main(write=True):
    if not OST2_ACTIVE:
        raise SystemExit("Bitte mit AC_OST2=1 starten (paved braucht die Stufe-2-Wege aus load_roads).")
    (STAGE / "bdlm").mkdir(parents=True, exist_ok=True)
    stamp = {}
    for src, dst in FILES:
        shutil.copy2(src, dst)
        stamp[src] = (src.stat().st_mtime_ns, src.stat().st_size)
    BL.OSM_DIR, BL.DATA = STAGE, STAGE
    BL.PBFS = [p for p in ost2_roads.PBFS if p.exists()]
    BL.E0, BL.E1 = min(e for e, _ in OST_STUFE2), max(e for e, _ in OST_STUFE2) + 2
    BL.N0, BL.N1 = min(n for _, n in OST_STUFE2), max(n for _, n in OST_STUFE2) + 2
    BL._backup = lambda p: None
    ALT = alt_flaeche()
    A = BL.areas()
    BL.tracks()
    BL.pois()
    BL.places()
    BL.rail()
    BL.vegwater()
    print("Begrenzung auf Stufe 2:", begrenzen(FILES, ALT))
    A = pickle.load(open(STAGE / "areas.pkl", "rb"))
    paved(A, ALT)
    if not write:
        print("zeigen: nichts übernommen (Stage in", STAGE, ")")
        return
    for src, dst in FILES:
        if (src.stat().st_mtime_ns, src.stat().st_size) != stamp[src]:
            raise SystemExit(f"ABBRUCH: {src} wurde inzwischen von jemand anderem geändert – nichts übernommen, neu starten")
    for src, dst in FILES:
        bak = src.with_name(src.stem + "_vor_ost2" + src.suffix)
        if not bak.exists():
            shutil.copy2(src, bak)
        os.replace(dst, src)
    os.replace(STAGE / "ost2_paved.wkb", OSM_DIR / "ost2_paved.wkb")
    print("übernommen:", ", ".join(s.name for s, _ in FILES), "+ ost2_paved.wkb")


def uebernehmen(cutoff):
    """Stage eines 'zeigen'-Laufs übernehmen, falls keine Zieldatei nach `cutoff` (Unix-Zeit, Start des Laufs) geändert
    wurde (spart den zweiten Lauf über die drei Extrakte)."""
    for src, dst in FILES:
        if src.stat().st_mtime > cutoff or not dst.exists():
            raise SystemExit(f"ABBRUCH: {src} nach dem zeigen-Lauf geändert oder Stage fehlt – neu laufen lassen")
    for src, dst in FILES:
        bak = src.with_name(src.stem + "_vor_ost2" + src.suffix)
        if not bak.exists():
            shutil.copy2(src, bak)
        os.replace(dst, src)
    os.replace(STAGE / "ost2_paved.wkb", OSM_DIR / "ost2_paved.wkb")
    print("übernommen:", ", ".join(s.name for s, _ in FILES), "+ ost2_paved.wkb")


if __name__ == "__main__":
    if sys.argv[1:2] == ["uebernehmen"]:
        uebernehmen(float(sys.argv[2]))
    else:
        main(write=sys.argv[1:] != ["zeigen"])
