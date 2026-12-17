"""Ausstattungsdaten Nord + hessischer Altgebiet-Rand.

Ursache (belegt, build/maengel_rest/nord/analyse.log): details.py, zaeune.py und benches.py lesen in scan() nur den
Karlsruhe-Extrakt im Rechteck E 457–495 / N 5452–5486 (Bestand: 0 Einträge nördlich N 5 486 000), zaeune.scan
zusätzlich nur Wege, die GANZ im Rechteck liegen; ausstattung_ost.py nimmt nur Blöcke ab E 495. Deshalb fehlten
  - in den 14 Nord-Blöcken (config.NORD_BLOCKS) alle Haltestellen, Poller, Tore, Zäune, Mauern, Hecken, Bänke,
  - im Altgebiet die Objekte, die nur im Hessen-Extrakt stehen (Odenwald-Nordrand E 481–495 / N 5480–5486),
  - Zaunwege, die den Rechteckrand kreuzen (v. a. Naht N 5486 zum Nordteil), komplett.
Dieses Modul liest dieselben OSM-Merkmale (Regeln wie ausstattung_ost.py) aus allen drei lokalen Extrakten im
Gebiet „Kartenfläche westlich E 495“ (Rechteck + Nord-Blöcke), 3 m nach innen versetzt NUR am Außenrand der Karte,
ohne Gewässerflächen (Basis-DLM vegwater.pkl + OSM-Wasserflächen der Extrakte, + 0,5 m), und nimmt nur, was weder
im Bestand (data/osm/<name>.pkl) noch in der Ost-Ergänzung (<name>_ost.pkl) steht (OSM-ID-Abgleich; Zaunwege der
Ost-Ergänzung nur mit ihrem Teil westlich E 495, der dort fehlt).
Hessische Straßen/Gleise sind teils nicht gebaut (Luftbild zeigt sie): neue Punktobjekte in solchen OSM-Fahrbahnen
(Kfz-Straßen, Breite wie roads.BASE_W × Spuren) werden wie in details.build quer an den Rand gesetzt (gelingt das
nicht oder < 3,5 m an nicht gebauten Gleisen: weg), neue Zäune werden dort ausgeschnitten.

Ausgabe: details_nord.pkl, zaeune_nord.pkl, benches_nord.pkl in data/osm (oder AUSSTATTUNG_NORD_DATEN=<Ordner>).
details/zaeune/benches hängen sie HINTER Bestand + Ost an (laden_nord) – Reihenfolge und Zufallsfolge im übrigen
Gebiet bleiben unverändert.

    python ausstattung_nord.py            alle drei Dateien (3 Prozesse, je ein Extrakt)

Daten: (c) OpenStreetMap-Mitwirkende, ODbL
"""
import collections
import json
import os
import pickle
from pathlib import Path

import numpy as np
import shapely

from config import BUILD, OSM_DIR

PBFS = [OSM_DIR / "karlsruhe-regbez.osm.pbf", BUILD / "bonfeld" / "stuttgart-regbez.osm.pbf",
        BUILD / "ost2" / "hessen.osm.pbf"]
E_WEST = 495                    # östlich davon: ausstattung_ost.py
INNEN = 3.0                     # m nach innen am Kartenaußenrand
# Prüfung 17.12. (pruefung_nord.py): Tor an Einmündung, Flügel ragen in die Fahrbahn Suezkanalweg (Weinheim);
# Tor auf Treppe, 1,6 m unter der gebauten Oberfläche
# Bänke mit OSM-Richtung, deren Sitzfläche in die Fahrbahn ragt (Bachgasse/Kirchengasse Hemsbach, Laudenbach-Nord)
AUSLASSEN = {2665212274, 3191414171, 1931361566, 12186769586, 1362336467}
# Prüfung 17.12. (build/maengel_rest/nord/hoehen_ids.py): gesetzte Höhe (DGM + gehweg_dz) > 0,5 m über bzw. unter der
# gebauten Oberfläche in build/kn5 (Bahnhof Weinheim, Plätze, Böschungen) -> nicht bauen
AUSLASSEN_HOEHE = {
    16712922, 271678857, 528320567, 614709858, 769067175, 1018835406, 1039343917, 1098311164, 1280053886,
    1750518681, 2258521600, 2258521603, 2258521604, 2258521614, 3191414165, 3379797373, 3476297391, 3741249710,
    4099057725, 4703818575, 4705559882, 5026222547, 5026222548, 5028841890, 5553453955, 5667601939, 5667601941,
    5677979054, 5693596957, 5694767459, 6615908632, 7050420773, 7193388491, 7236518452, 7626376303, 8148258900,
    8201128824, 8201128890, 8201128891, 8201128920, 8201128921, 8758525705, 9026284121, 9543493449, 9807421799,
    10593995947, 10593995948, 10593995949, 10593995950, 10600002732, 10936619278, 11051902005, 11051902079,
    11345989852, 11368512509, 11404964486, 11406977504, 11407010833, 11691489903, 11781516057, 12075139111,
    12186176537, 12186187667, 12211170435, 12301697607, 12322839978, 12322840353, 12358088101, 12368630774,
    12420196255, 12431851405, 12473563789, 12473581441, 12673258024, 12768472402, 12788066007, 12842248207,
    13077702211, 13097962588, 13103566849, 13103577094, 13103577098, 13204420083, 13772626001, 14047421260,
    14238347962, 14338184682, 14354426002, 14354439004, 14354445101}
AUSLASSEN = AUSLASSEN | AUSLASSEN_HOEHE
RAIL = {"rail", "light_rail", "tram", "narrow_gauge", "subway", "preserved"}
RAIL_CLEAR = 3.5


def daten_ordner():
    d = os.environ.get("AUSSTATTUNG_NORD_DATEN")
    return Path(d) if d else OSM_DIR


def laden_nord(name):
    """Liste der Nord-Ergänzung zu data/osm/<name>.pkl (leer, wenn noch nicht übernommen)."""
    p = daten_ordner() / f"{name}_nord.pkl"
    return pickle.load(open(p, "rb")) if p.exists() else []


def hoehe(name, x, y, z):
    """Höhen einzelner Punkte auf die GEBAUTE Oberfläche (hoehe_korr.pkl:
    {name: [(E, N, z)]}, erzeugt von build/restmaengel/hoehen.py). Punkte ohne Eintrag bleiben unverändert."""
    d = os.environ.get("AUSSTATTUNG_SAMMELN")
    if d:
        np.save(Path(d) / f"punkte_{name}.npy", np.column_stack([x, y, z]))
    p = daten_ordner() / "hoehe_korr.pkl"
    k = pickle.load(open(p, "rb")).get(name) if p.exists() else None
    if k is None or not len(k):
        return z
    from scipy.spatial import cKDTree
    k = np.asarray(k, float)
    a, i = cKDTree(k[:, :2]).query(np.column_stack([x, y]), distance_upper_bound=0.05)
    m = np.isfinite(a)
    z = np.array(z, float)
    z[m] = k[i[m], 2]
    return z


def karte():
    import config
    return shapely.union_all([shapely.box(e * 1000, n * 1000, e * 1000 + 2000, n * 1000 + 2000)
                              for e, n in config.tiles_2km()])


def gebiet_roh():
    import config
    a = karte().buffer(-INNEN, join_style="mitre")
    return a.intersection(shapely.box(config.E_MIN * 1000 - 10, 0, E_WEST * 1000, 1e8))


def _breite(hw):
    import roads
    k = hw[:-5] if hw.endswith("_link") else hw
    if k not in roads.BASE_W:
        return None
    return roads.BASE_W[k] * (1 if hw.endswith("_link") else roads.DEFAULT_LANES[k])


def _lauf(f):
    """Ein Extrakt -> Kandidaten (Punkte, Tore mit Richtung, Zaunwege roh) + Kfz-Straßen, Gleise, Wasserflächen."""
    import osmium
    from pyproj import Transformer
    import details
    import zaeune
    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    inv = Transformer.from_crs(25832, 4326, always_xy=True)
    x0, y0, x1, y1 = gebiet_roh().bounds
    lo, hi = inv.transform(x0 - 500, y0 - 500), inv.transform(x1 + 500, y1 + 500)
    det, bank, zn, hw_, rl, wa = {}, {}, {}, {}, {}, {}

    def lxy(w):
        ll = np.array([(nd.lon, nd.lat) for nd in w.nodes if nd.location.valid()])
        if len(ll) < 2 or not ((ll[:, 0] >= lo[0]) & (ll[:, 0] <= hi[0]) & (ll[:, 1] >= lo[1])
                               & (ll[:, 1] <= hi[1])).any():
            return None
        return np.column_stack(tr.transform(ll[:, 0], ll[:, 1]))

    class H(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.tore = {}

        def node(self, n):
            loc = n.location
            if not (lo[0] <= loc.lon <= hi[0] and lo[1] <= loc.lat <= hi[1]):
                return
            t = n.tags
            art = next((a for k, v, a in details.TYPEN if t.get(k) == v), None)     # wie details.scan
            bench = t.get("amenity") == "bench"                                      # wie benches.scan
            if art is None and not bench:
                return
            x, y = tr.transform(loc.lon, loc.lat)
            if art is not None:
                o = dict(id=n.id, art=art, xy=(x, y), shelter=t.get("shelter", ""), cap=t.get("capacity", ""),
                         htyp=t.get("fire_hydrant:type", ""), access=t.get("access", ""))
                det[n.id] = o
                if art in ("schranke", "tor"):
                    self.tore[n.id] = o
            if bench:
                bank[n.id] = dict(id=n.id, xy=(x, y), direction=t.get("direction", ""),
                                  backrest=t.get("backrest", ""), material=t.get("material", ""),
                                  seats=t.get("seats", ""))

        def way(self, w):
            t = w.tags
            hw, bar = t.get("highway"), t.get("barrier")
            if hw or bar:
                ids = [nd.ref for nd in w.nodes]
                for i, ref in enumerate(ids):                                        # wie details.scan (Tore)
                    o = self.tore.get(ref)
                    if o is None or (o.get("weg") == "highway" and not hw):
                        continue
                    try:
                        a = w.nodes[max(i - 1, 0)].location
                        b = w.nodes[min(i + 1, len(ids) - 1)].location
                        pa, pb = tr.transform(a.lon, a.lat), tr.transform(b.lon, b.lat)
                    except Exception:  # noqa: BLE001
                        continue
                    d = np.array(pb) - np.array(pa)
                    if np.linalg.norm(d) < 1e-3:
                        continue
                    o["richtung"] = tuple(d / np.linalg.norm(d))
                    o["weg"] = "highway" if hw else "barrier"
                    o["hw"] = hw or ""
                    o["wid"] = w.id
                    o["bruecke"] = t.get("bridge", "no") not in ("no", "") or t.get("man_made") in ("weir", "dam") \
                        or t.get("waterway") is not None or t.get("layer", "0") not in ("0", "")
            rw, nat, ww = t.get("railway"), t.get("natural"), t.get("waterway")
            zaun = bar in ("fence", "wall", "hedge")
            strasse = hw is not None and _breite(hw) is not None and t.get("tunnel", "no") in ("no", "") \
                and t.get("bridge", "no") in ("no", "") and t.get("area") != "yes"
            gleis = rw in RAIL and t.get("tunnel", "no") in ("no", "")
            wasser = (nat == "water" or ww == "riverbank") and w.is_closed()
            if not (zaun or strasse or gleis or wasser):
                return
            try:
                xy = lxy(w)
            except Exception:  # noqa: BLE001
                return
            if xy is None:
                return
            if zaun:                                                                 # wie zaeune.scan
                if not (t.get("bridge", "no") != "no" or t.get("layer", "0") not in ("0", "")
                        or t.get("indoor") == "yes" or t.get("wall") in ("city_wall", "retaining_wall", "noise_barrier")):
                    zn[w.id] = dict(id=w.id, art=bar, xy=xy, h=zaeune._hoehe(t), typ=t.get("fence_type", ""),
                                    mat=t.get("material", ""), wall=t.get("wall", ""))
            if strasse:
                hw_[w.id] = (hw, xy)
            if gleis:
                rl[w.id] = xy
            if wasser and len(xy) >= 4:
                wa[w.id] = xy

    h = H()
    h.apply_file(str(f), locations=True, idx="flex_mem")
    return f.name, det, bank, zn, hw_, rl, wa


def scan():
    from multiprocessing import Pool
    from roads import load_roads
    import ausstattung_ost
    G0 = gebiet_roh()
    with Pool(3) as p:
        erg = p.map(_lauf, [f for f in PBFS if f.exists()])
    for name, det, bank, zn, hw_, rl, wa in erg:
        print(name, ":", len(det), "Details,", len(bank), "Bänke,", len(zn), "Zaunwege,", len(hw_), "Kfz-Wege,",
              len(rl), "Gleise,", len(wa), "Wasserflächen", flush=True)
    # Gewässer: Basis-DLM + OSM-Wasserflächen
    from config import DATA
    W = pickle.load(open(DATA / "bdlm" / "vegwater.pkl", "rb"))["waters"]
    ws = [shapely.from_wkb(w[0]) for w in W]
    seen = set()
    for _, _, _, _, _, _, wa in erg:
        for i, xy in wa.items():
            if i not in seen:
                seen.add(i)
                ws.append(shapely.Polygon(xy).buffer(0))
    ws = [g for g in ws if g.intersects(G0)]
    G = G0.difference(shapely.union_all(ws).buffer(0.5)) if ws else G0
    shapely.prepare(G)
    # nicht gebaute Kfz-Straßen / Gleise (Hessen-Teile): Sperrflächen für NEUE Objekte
    rids = {r["id"] for r in load_roads()}
    railids = {q["id"] for q in pickle.load(open(OSM_DIR / "rail.pkl", "rb"))["rails"]}
    # BW-Wege: das gebaute Netz ist maßgeblich (load_roads/rail.pkl tragen dort nicht durchweg OSM-IDs; details.build
    # setzt Objekte selbst aus Fahrbahnen) -> nur Wege, die NICHT im Karlsruhe-Extrakt stehen (Hessen, Stuttgart)
    ka = next(e for e in erg if e[0].startswith("karlsruhe"))
    seen_s, seen_r = set(ka[4]), set(ka[5])
    sp_str, sp_rail, str_ln = [], [], []
    for _, _, _, _, hw_, rl, _ in erg:
        for i, (hw, xy) in hw_.items():
            if i in rids or i in seen_s:
                continue
            seen_s.add(i)
            ln = shapely.LineString(xy)
            if ln.intersects(G0):
                sp_str.append(ln.buffer(_breite(hw) / 2 + 0.3))
                str_ln.append((ln, _breite(hw)))
        for i, xy in rl.items():
            if i in railids or i in seen_r:
                continue
            seen_r.add(i)
            ln = shapely.LineString(xy)
            if ln.intersects(G0):
                sp_rail.append(ln.buffer(RAIL_CLEAR))
    SP = shapely.union_all(sp_str + sp_rail) if (sp_str or sp_rail) else shapely.Polygon()
    shapely.prepare(SP)
    SR = shapely.union_all(sp_rail) if sp_rail else shapely.Polygon()
    stree = shapely.STRtree([x[0] for x in str_ln]) if str_ln else None

    def an_den_rand(x, y):
        """Punkt in nicht gebauter Fahrbahn -> quer an den Rand (w/2 + 0,5 m, wie details.build), höchstens 2 Versuche;
        None, wenn er danach noch in einer Fahrbahn bzw. am Gleis liegt."""
        for _ in range(2):
            if not shapely.contains_xy(SP, x, y):
                return x, y
            if shapely.contains_xy(SR, x, y) or stree is None:
                return None
            p = shapely.Point(x, y)
            ln, w = str_ln[stree.nearest(p)]
            q = ln.interpolate(ln.project(p))
            v = np.array([x - q.x, y - q.y])
            if np.linalg.norm(v) < 0.05:
                s_ = ln.project(p)
                a_, b_ = ln.interpolate(max(s_ - 1, 0)), ln.interpolate(min(s_ + 1, ln.length))
                v = np.array([-(b_.y - a_.y), b_.x - a_.x])
            v = v / max(np.linalg.norm(v), 1e-9)
            x, y = q.x + v[0] * (w / 2 + 0.5), q.y + v[1] * (w / 2 + 0.5)
        return (x, y) if not shapely.contains_xy(SP, x, y) else None
    print(f"nicht gebaut: {len(sp_str)} Kfz-Wege, {len(sp_rail)} Gleise im Gebiet", flush=True)

    alt = {k: {o["id"] for o in pickle.load(open(OSM_DIR / f"{k}.pkl", "rb"))} for k in ("details", "zaeune", "benches")}
    ost = {k: {o["id"] for o in ausstattung_ost.laden_ost(k)} for k in ("details", "benches")}
    det, bank, zn = {}, {}, {}
    weg = collections.Counter()
    quelle = {}
    for name, d_, b_, z_, _, _, _ in erg:
        for src, ziel, k in ((d_, det, "details"), (b_, bank, "benches")):
            for i, o in src.items():
                if i in ziel or i in alt[k] or i in ost[k] or i in AUSLASSEN:
                    continue
                x, y = o["xy"]
                if not shapely.contains_xy(G, x, y):
                    continue
                if (k == "benches" or o["art"] not in ("schranke", "tor")) and shapely.contains_xy(SP, x, y):
                    neu = an_den_rand(x, y)
                    if neu is None or not shapely.contains_xy(G, *neu):
                        weg[f"{k} in nicht gebauter Fahrbahn/Gleis"] += 1
                        continue
                    weg[f"{k} aus nicht gebauter Fahrbahn an den Rand"] += 1
                    o = dict(o, xy=neu)
                if k == "details" and stree is not None and o["art"] in ("halt", "wertstoff", "litfass"):
                    # Richtung richtet details.build nach der nächsten GEBAUTEN Straße -> an nicht gebauten Straßen
                    # Häuschen weglassen (nur Mast + Schild) und große Objekte 2 m vom Rand abrücken
                    p = shapely.Point(o["xy"])
                    ln, w = str_ln[stree.nearest(p)]
                    d = ln.distance(p)
                    if o["art"] == "halt" and o["shelter"] == "yes" and d < w / 2 + 3.0:
                        o = dict(o, shelter="")
                        weg["Haltestelle an nicht gebauter Straße: ohne Häuschen"] += 1
                    elif o["art"] != "halt" and d < w / 2 + 2.0:
                        q = ln.interpolate(ln.project(p))
                        v = np.array([p.x - q.x, p.y - q.y])
                        v = v / max(np.linalg.norm(v), 1e-9)
                        neu = (q.x + v[0] * (w / 2 + 2.0), q.y + v[1] * (w / 2 + 2.0))
                        if d < 0.05 or shapely.contains_xy(SP, *neu) or not shapely.contains_xy(G, *neu):
                            weg[f"{o['art']} an nicht gebauter Straße ohne Platz"] += 1
                            continue
                        o = dict(o, xy=neu)
                        weg["groß, von nicht gebauter Straße abgerückt"] += 1
                ziel[i] = o
                quelle[(k, i)] = name
        for i, o in z_.items():
            if i in alt["zaeune"] or i in AUSLASSEN:
                continue
            ln = shapely.LineString(o["xy"])
            if not G.intersects(ln):
                continue
            rest = ln.intersection(G)
            if SP.intersects(rest):
                rest = rest.difference(SP)
            stuecke = [g for g in getattr(rest, "geoms", [rest]) if g.geom_type == "LineString" and g.length >= 1.5]
            if not stuecke:
                continue
            vorh = zn.get(i)
            if vorh is not None and sum(shapely.LineString(s["xy"]).length for s in vorh) >= \
                    sum(s.length for s in stuecke):
                continue                                                             # schon (vollständiger) gelesen
            zn[i] = [dict(id=i, art=o["art"], xy=np.asarray(g.coords), h=o["h"], typ=o["typ"], mat=o["mat"],
                          wall=o["wall"]) for g in stuecke]
            quelle[("zaeune", i)] = name
    out = daten_ordner()
    out.mkdir(parents=True, exist_ok=True)
    D = [det[k] for k in sorted(det)]
    Z = [s for k in sorted(zn) for s in zn[k]]
    B = [bank[k] for k in sorted(bank)]
    pickle.dump(D, open(out / "details_nord.pkl", "wb"))
    pickle.dump(Z, open(out / "zaeune_nord.pkl", "wb"))
    pickle.dump(B, open(out / "benches_nord.pkl", "wb"))
    json.dump({f"{k}:{i}": v for (k, i), v in sorted(quelle.items())}, open(out / "ausstattung_nord_quellen.json", "w"),
              indent=0)
    lang = collections.Counter()
    for o in Z:
        lang[o["art"]] += shapely.LineString(o["xy"]).length
    print("weggelassen:", dict(weg))
    print(len(D), "Details", dict(collections.Counter(o["art"] for o in D)))
    print(len(Z), "Zaunstücke", {k: f"{v / 1000:.1f} km" for k, v in lang.items()})
    print(len(B), "Bänke ->", out)
    print("Quellen:", dict(collections.Counter((k, v) for (k, _), v in quelle.items())))


if __name__ == "__main__":
    scan()
