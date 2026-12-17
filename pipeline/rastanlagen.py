"""Rastanlagen an den Autobahnen.

Quelle: OSM highway=rest_area / highway=services (Fläche) im Kartengebiet, höchstens SITE_MAX_M von einer Autobahn.
Gebaut wird je Anlage:
  - die Fahrgassen (highway=service / motorway_link innerhalb der Anlage, öffentlich) als Straßen -> extra_wege
    (nur Wege, die über ihre Knoten mit dem Straßennetz verbunden sind – keine Inseln)
  - die Parkflächen (amenity=parking, die die Anlage berühren) als Asphalt -> paved.py (paved_extra.wkb)

    python rastanlagen.py scan   -> data/osm/rast_wege.pkl (extra_wege-Format), data/osm/rast_paved.wkb, Liste
Danach: python paved.py, python build.py prepare, betroffene Blöcke neu (rebuild_stage), far, Bäume, Ausstattung.
Daten © OpenStreetMap-Mitwirkende (ODbL).
"""
import pickle
import sys
from collections import defaultdict

import numpy as np
import shapely

from config import OSM_DIR, tiles_2km

WEGE = OSM_DIR / "rast_wege.pkl"
PAVED = OSM_DIR / "rast_paved.wkb"
SITE_MAX_M = 60.0
RAND_M = 25.0            # Wege bis so weit außerhalb der Anlagenfläche gehören dazu (Ein-/Ausfahrten)
PARKSTREIFEN_M = 7.5      # halbe Breite Fahrgasse + LKW-Parkstreifen, wo OSM keine Parkfläche hat
BREITE = {"": 6.5, "parking_aisle": 6.0, "driveway": 4.5, "motorway_link": 6.0}


def _in_karte(x, y, bl):
    return (int((x / 1000 - 1) // 2) * 2 + 1, int(y // 2000) * 2) in bl


def scan():
    import osmium
    from pyproj import Transformer
    from roads import load_roads
    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    fab = osmium.geom.WKBFactory()
    bl = set(tiles_2km())

    def proj(g):
        return shapely.transform(g, lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1])))

    class H(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.sites, self.park, self.wege = [], [], []

        def area(self, a):
            t = a.tags
            art = t.get("highway") if t.get("highway") in ("rest_area", "services") else (
                "parking" if t.get("amenity") == "parking" else None)
            if art is None or t.get("access") in ("no", "private"):
                return
            try:
                g = proj(shapely.from_wkb(fab.create_multipolygon(a)))
            except Exception:  # noqa: BLE001
                return
            if not _in_karte(*g.centroid.coords[0], bl):
                return
            (self.park if art == "parking" else self.sites).append(dict(art=art, name=t.get("name", ""), geom=g))

        def way(self, w):
            t = w.tags
            hw = t.get("highway")
            if hw not in ("service", "motorway_link") or t.get("access") in ("no", "private") \
                    or t.get("service") in ("emergency_access",) or t.get("area") == "yes":
                return
            try:
                ll = np.array([(n.lon, n.lat) for n in w.nodes])
            except osmium.InvalidLocationError:
                return
            x, y = tr.transform(ll[:, 0], ll[:, 1])
            if not _in_karte(x[0], y[0], bl):
                return
            sv = t.get("service", "") if hw == "service" else "motorway_link"
            self.wege.append(dict(id=w.id, hw=hw, xy=np.stack([x, y], 1), nodes=[n.ref for n in w.nodes],
                                  name=t.get("name", ""), ref=t.get("ref", ""), lanes=t.get("lanes"),
                                  width=BREITE.get(sv, 5.0), oneway=t.get("oneway", "no"),
                                  bridge=t.get("bridge", "no") != "no", tunnel=t.get("tunnel", "no") != "no",
                                  layer=int(t.get("layer", "0")) if t.get("layer", "0").lstrip("-").isdigit() else 0,
                                  surface=t.get("surface", ""), junction=t.get("junction", ""), brf=None, fsz=None,
                                  _sv=sv))

    h = H()
    h.apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True)
    if WEGE.exists():
        WEGE.unlink()                   # eigene Wege nicht als „schon vorhanden“ zählen
    roads = load_roads()
    have = {r["id"] for r in roads}
    netz = {n for r in roads for n in r["nodes"]}
    mw = shapely.union_all([r["line"] for r in roads if r["hw"] == "motorway"])
    sites = [s for s in h.sites if s["geom"].area >= 900 and s["geom"].distance(mw) < SITE_MAX_M]
    zone = shapely.union_all([s["geom"].buffer(RAND_M) for s in sites])
    shapely.prepare(zone)
    kand = {w["id"]: w for w in h.wege if w["id"] not in have and not w["tunnel"]
            and zone.intersects(shapely.LineString(w["xy"]))}
    # nur, was über Knoten mit dem Netz verbunden ist (Wege auch untereinander)
    an_knoten = defaultdict(set)
    for w in kand.values():
        for n in w["nodes"]:
            an_knoten[n].add(w["id"])
    ok, stack = set(), [i for i, w in kand.items() if any(n in netz for n in w["nodes"])]
    while stack:
        i = stack.pop()
        if i in ok:
            continue
        ok.add(i)
        for n in kand[i]["nodes"]:
            stack.extend(an_knoten[n] - ok)
    wege = [{k: v for k, v in kand[i].items() if k != "_sv"} for i in sorted(ok)]
    for w in wege:
        w["xy"] = np.asarray(w["xy"], float)
    pickle.dump(wege, open(WEGE, "wb"))
    park = [p["geom"] for p in h.park if p["geom"].intersects(zone)]
    pu = shapely.union_all(park) if park else shapely.Polygon()
    # Rastplätze ohne kartierte Parkfläche: Parkstreifen beiderseits der Fahrgasse (LKW längs), nur innerhalb der Anlage
    for s in sites:
        if pu.intersection(s["geom"]).area >= 300:
            continue
        g = s["geom"].buffer(-2.0)
        li = [shapely.LineString(w["xy"]) for w in wege if shapely.LineString(w["xy"]).intersects(g)]
        if li:
            park.append(shapely.union_all([x.buffer(PARKSTREIFEN_M, cap_style="flat") for x in li]).intersection(g))
    pav = shapely.make_valid(shapely.union_all([g.buffer(0.2) for g in park])) if park else shapely.GeometryCollection()
    PAVED.write_bytes(shapely.to_wkb(pav))
    print(f"{len(sites)} Anlagen, {len(ok)}/{len(kand)} Wege verbunden "
          f"({sum(shapely.LineString(w['xy']).length for w in wege) / 1000:.1f} km), "
          f"{len(park)} Parkflächen {pav.area / 1e4:.1f} ha")
    for s in sorted(sites, key=lambda s: s["geom"].centroid.x):
        g = s["geom"]
        n = sum(1 for w in wege if shapely.LineString(w["xy"]).intersects(g.buffer(RAND_M)))
        print(f"  {s['art']:9s} {s['name'][:28]:28s} {g.area / 1e4:5.2f} ha  E{g.centroid.x:.0f} N{g.centroid.y:.0f}"
              f"  Wege {n:2d}  Park {pav.intersection(g).area:6.0f} m²")
    pickle.dump([dict(art=s["art"], name=s["name"], wkb=shapely.to_wkb(s["geom"])) for s in sites],
                open(OSM_DIR / "rast_anlagen.pkl", "wb"))


def extra_roads(roads):
    if not WEGE.exists():
        return []
    have = {r["id"] for r in roads}
    out = [dict(w, xy=np.asarray(w["xy"], float), nodes=list(w["nodes"])) for w in pickle.load(open(WEGE, "rb"))
           if w["id"] not in have]
    if HARDTWALD_TANKFLAECHE:
        out = hardtwald_wege(out)
    return out


def paved():
    g = shapely.from_wkb(PAVED.read_bytes()) if PAVED.exists() else None
    if HARDTWALD_TANKFLAECHE:
        tf = shapely.union_all([hardtwald_flaeche(sid) for sid in HARDTWALD])
        g = tf if g is None else shapely.union_all([g, tf])
    return g


# ---------------------------------------------------------------- Hardtwald West/Ost: Tankspuren + Tankfläche
# In OSM laufen unter den beiden LoD2-Tankdächern 4,5 m breite Fahrgassen nur 3,8–4,1 m auseinander (Ost) bzw. diagonal
# (West, Ostteil) – dazwischen passt keine Zapfinsel. Mit dem Schalter an werden die Fahrgassen IM VORFELD (|u| < VORFELD_U
# um die Dachmitte, je Dachteil links/rechts vom Shop) durch gerade, schmalere Tankspuren ersetzt; zwischen ihnen stehen
# die Inseln (tankstellen.py liest hardtwald_inseln). Die Wege außerhalb bleiben unverändert und werden über weiche
# Verbindungsstücke an ihren alten Knoten (Anker) angeschlossen. Das Vorfeld (Dach + 4 m, ohne Shop) kommt als befestigte
# Fläche (Fahrbahnphysik, über paved() -> build._paved_extra_for) in den Block. Schalter aus -> alles wie vorher.
# Rahmen je Station aus dem LoD2-Dach (tankstellen.canopy_info, vermessen in build/perf/tankstellen/hardtwald/rahmen.py):
# o = Dachmitte, d = Durchfahrt (Dach-Kurzseite, nach Norden), v quer (nach Osten); Teile = (v_von, v_bis, Inseln, Art)
# zwischen Hauptfahrgasse (6,5 m) und Shop/Dachstützen (Spurrand ≥ 0,35 m zur Hauptgasse, ≥ 0,6 m zu Shop/Stützen).
HARDTWALD_TANKFLAECHE = True
HARDTWALD = {
    6129594304: dict(name="Hardtwald West", o=(473168.70, 5466529.12), d=(0.0406, 0.9992), hu=5.67,
                     teile=[(-21.30, -10.80, 1, "lkw"), (0.85, 22.90, 3, "pkw")],
                     shop=(-41.09, 3.57, -10.08, 0.12), luft=(4.9, -3.0)),
    6129594303: dict(name="Hardtwald Ost", o=(473270.52, 5466346.87), d=(0.0388, 0.9992), hu=5.68,
                     teile=[(-22.40, -0.85, 3, "pkw"), (10.85, 22.25, 1, "lkw")],
                     shop=(-3.57, 41.03, -0.08, 10.09), luft=(-4.6, 8.5)),
}
HW_KOLL = 0.47              # halbe Breite des Insel-Kollisionsquaders (tankstellen.insel)
HW_ABSTAND = 0.6            # Mindestabstand Kollisionsquader – Spurrand
HW_RESERVE = 0.05           # Planungsreserve darauf (Rundungen der Fahrbahnpolygone)
HW_SPUR_MAX = {"pkw": 4.0, "lkw": 4.2}
HW_U1 = 3.5                 # Tankspur gerade bis |u| = HW_U1 (Insel ±2,5 m)
VORFELD_U = 4.0             # Vorfeld/Ersetzungszone: Dach ±(hu + VORFELD_U)
HW_ID0 = -9140000000        # eigene Weg-/Knoten-IDs (negativ, wie rallye.py)


def _hw_rahmen(sid):
    h = HARDTWALD[sid]
    d = np.asarray(h["d"], float)
    d = d / np.linalg.norm(d)
    return np.asarray(h["o"], float), d, np.array([d[1], -d[0]])


def _hw_p(sid, u, v):
    o, d, c = _hw_rahmen(sid)
    return o + d * u + c * v


def hardtwald_spuren(sid):
    """Tankspuren und Inseln je Dachteil: [(art, [(v_mitte, breite), ...], [v_insel, ...])] im Stationsrahmen."""
    out = []
    slot = 2 * (HW_KOLL + HW_ABSTAND + HW_RESERVE)
    for lo, hi, n, art in HARDTWALD[sid]["teile"]:
        w = min((hi - lo - n * slot) / (n + 1), HW_SPUR_MAX[art])
        ges = (n + 1) * w + n * slot
        v = (lo + hi) / 2 - ges / 2
        spuren, inseln = [], []
        for i in range(n + 1):
            spuren.append((v + w / 2, w))
            v += w
            if i < n:
                inseln.append(v + slot / 2)
                v += slot
        out.append((art, spuren, inseln))
    return out


def hardtwald_inseln(sid):
    """Inselmitten (Welt) und Durchfahrtsrichtung für tankstellen.py, oder None."""
    if not HARDTWALD_TANKFLAECHE or sid not in HARDTWALD:
        return None
    _, d, _ = _hw_rahmen(sid)
    return [(_hw_p(sid, 0.0, v), d, art) for art, _, ins in hardtwald_spuren(sid) for v in ins]


def hardtwald_flaeche(sid):
    """befestigtes Vorfeld: Dach ±VORFELD_U längs, quer über alle Dachteile (Tankspuren inkl.), ohne Shop."""
    h = HARDTWALD[sid]
    U = h["hu"] + VORFELD_U
    teile = []
    for art, spuren, _ in hardtwald_spuren(sid):
        lo = min(min(v - w / 2 for v, w in spuren), h["teile"][len(teile)][0])
        hi = max(max(v + w / 2 for v, w in spuren), h["teile"][len(teile)][1])
        teile.append(shapely.Polygon([_hw_p(sid, a, b) for a, b in ((-U, lo), (U, lo), (U, hi), (-U, hi))]))
    dach = shapely.Polygon([_hw_p(sid, a * h["hu"], b * 19.55) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    u0, u1, v0, v1 = h["shop"]
    shop = shapely.Polygon([_hw_p(sid, a, b) for a, b in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]).buffer(
        0.3, join_style="mitre")
    return shapely.union_all(teile + [dach]).difference(shop)


def _hw_zone(sid, lo, hi):
    U = HARDTWALD[sid]["hu"] + VORFELD_U
    return shapely.Polygon([_hw_p(sid, a, b) for a, b in ((-U, lo), (U, lo), (U, hi), (-U, hi))])


def hardtwald_wege(wege, protokoll=None):
    """ersetzt die Fahrgassen (≤ 4,5 m) im Vorfeld beider Hardtwald-Stationen durch Tankspuren (siehe oben)."""
    o_ids = iter(range(HW_ID0, HW_ID0 - 100000, -1))
    for sid in HARDTWALD:
        o, d, c = _hw_rahmen(sid)
        uv = lambda p: ((np.asarray(p, float) - o) @ d, (np.asarray(p, float) - o) @ c)
        for (lo, hi, _, art), (_, spuren, _) in zip(HARDTWALD[sid]["teile"], hardtwald_spuren(sid)):
            Z = _hw_zone(sid, lo, hi)
            neu, weg, anker, richt = [], [], {}, 0.0
            for w in wege:
                if w["hw"] != "service" or w["width"] > 4.5 or w["tunnel"] or w["bridge"] or len(w["xy"]) < 2:
                    neu.append(w)
                    continue
                xy = np.asarray(w["xy"], float)
                schlecht = [shapely.LineString(xy[i:i + 2]).intersects(Z) for i in range(len(xy) - 1)]
                if not any(schlecht):
                    neu.append(w)
                    continue
                weg.append(w["id"])
                for i, b in enumerate(schlecht):
                    if b:
                        richt += uv(xy[i + 1])[0] - uv(xy[i])[0]
                # Stücke aus zusammenhängenden guten Abschnitten behalten (erstes Stück behält die ID)
                stuecke, cur = [], [0]
                for i, b in enumerate(schlecht):
                    if b:
                        if len(cur) >= 2:
                            stuecke.append(cur)
                        cur = [i + 1]
                    else:
                        cur.append(i + 1)
                if len(cur) >= 2:
                    stuecke.append(cur)
                for k, idx in enumerate(stuecke):
                    neu.append(dict(w, id=w["id"] if k == 0 else next(o_ids), xy=xy[idx], nodes=[w["nodes"][i] for i in idx]))
                for i, b in enumerate(schlecht):                       # Anker: Knoten an geschnittenen Abschnitten
                    if b:
                        for j in (i, i + 1):
                            if not shapely.contains_xy(Z, *xy[j]):
                                anker[w["nodes"][j]] = xy[j]
            # nur Anker, die in einem behaltenen Weg vorkommen
            beh = {n for w in neu for n in w["nodes"]}
            anker = {n: p for n, p in anker.items() if n in beh}
            sued = sorted([(uv(p)[1], n, p) for n, p in anker.items() if uv(p)[0] < 0], key=lambda t: t[0])
            nord = sorted([(uv(p)[1], n, p) for n, p in anker.items() if uv(p)[0] >= 0], key=lambda t: t[0])
            vor = richt >= 0                                           # Fahrtrichtung: +u (Süd -> Nord)

            def zuordnen(anks):
                vs = [v for v, _ in spuren]
                if len(anks) == len(vs):
                    return {i: [a] for i, a in enumerate(anks)}
                z = {}
                for a in anks:
                    z.setdefault(int(np.argmin([abs(a[0] - v) for v in vs])), []).append(a)
                return z
            zs, zn = zuordnen(sued), zuordnen(nord)
            for i, (vc, bw) in enumerate(spuren):
                kS, kN = next(o_ids), next(o_ids)
                pS, pN = _hw_p(sid, -HW_U1, vc), _hw_p(sid, HW_U1, vc)
                stuecke = [([kS, kN], [pS, pN])]
                for seite, liste in ((-1, zs.get(i, [])), (1, zn.get(i, []))):
                    for va, na, pa in liste:
                        ua = uv(pa)[0]
                        ts = np.linspace(0, 1, 7)[1:-1]
                        s3 = ts * ts * (3 - 2 * ts)
                        zw = [_hw_p(sid, seite * HW_U1 + (ua - seite * HW_U1) * t, vc + (va - vc) * s)
                              for t, s in zip(ts, s3)]
                        kn = [kS if seite < 0 else kN] + [next(o_ids) for _ in zw] + [na]
                        stuecke.append((kn, [pS if seite < 0 else pN] + zw + [pa]))
                for kn, pts in stuecke:
                    pts = np.asarray(pts, float)
                    # Richtung wie die ersetzten Gassen (oneway)
                    if (uv(pts[-1])[0] - uv(pts[0])[0] >= 0) != vor:
                        kn, pts = kn[::-1], pts[::-1]
                    neu.append(dict(id=next(o_ids), hw="service", xy=pts, nodes=list(kn), name="", ref="", lanes="1",
                                    width=round(float(bw), 2), oneway="yes", bridge=False, tunnel=False, layer=0,
                                    surface="asphalt", junction="", brf=None, fsz=None, hardtwald=sid))
            if protokoll is not None:
                protokoll.append(dict(station=HARDTWALD[sid]["name"], teil=art, ersetzt=weg,
                                      anker_sued=[round(v, 2) for v, _, _ in sued],
                                      anker_nord=[round(v, 2) for v, _, _ in nord],
                                      spuren=[(round(v, 2), round(b, 2)) for v, b in spuren],
                                      richtung="+u" if vor else "-u"))
            wege = neu
    return wege


if __name__ == "__main__":
    scan() if sys.argv[1:] == ["scan"] else print(__doc__)
