"""Ausstattungsdaten der Ost-Erweiterung.

details.py, zaeune.py und benches.py lesen in scan() nur den Karlsruhe-Extrakt im festen Rechteck E 457–495 /
N 5452–5486. Deshalb hatten Ost-Stufe 1 + 2 und die A-6-/Bonfeld-Blöcke (alles östlich E 495) keine Haltestellen,
Poller, Zäune, Mauern, Hecken und Bänke. Dieses Modul liest DIESELBEN OSM-Merkmale (Regeln aus den drei Modulen
übernommen) aus allen drei lokalen Extrakten (Karlsruhe, Stuttgart, Hessen – wie ost2_roads.PBFS), nur im Ostgebiet:

  Ostgebiet  = alle Kartenblöcke östlich E 495 (OST_BLOCKS + OST_STUFE2 + A-6/Bonfeld), gekappt an der
               Genauigkeitsgrenze E 508 750 (ost2_grenze.SCHNITT_E) und am Nordrand N 5 485 998,
               3 m nach innen versetzt (auch Objektränder bleiben innerhalb), ohne Gewässerflächen
               (Basis-DLM vegwater.pkl, + 0,5 m).
  Punkte     im Ostgebiet; Linien (Zäune) auf das Ostgebiet zugeschnitten.

Ausgabe: details_ost.pkl, zaeune_ost.pkl, benches_ost.pkl in data/osm (oder AUSSTATTUNG_OST_DATEN=<Ordner>).
details/zaeune/benches hängen diese Dateien HINTER ihre bisherigen Daten an (laden_ost) – so bleiben Reihenfolge,
Zufallsfolge und damit alle Altgebiet-Dateien unverändert. Gleiches Objekt in zwei Extrakten: nach OSM-ID entdoppelt.

    python ausstattung_ost.py            alle drei Dateien

Daten: (c) OpenStreetMap-Mitwirkende, ODbL
"""
import collections
import os
import pickle
from pathlib import Path

import numpy as np
import shapely

from config import BUILD, EXTRA_BLOCKS, OSM_DIR

PBFS = [OSM_DIR / "karlsruhe-regbez.osm.pbf", BUILD / "bonfeld" / "stuttgart-regbez.osm.pbf",
        BUILD / "ost2" / "hessen.osm.pbf"]
E_OST = 495                     # Rechteck endet bei E 495 000; alles östlich davon ist Erweiterung
GRENZE_N = 5485998.0
# Tore/Schranken an Einmündungen, deren offene Flügel/Pfosten in die Fahrbahn der Nachbarstraße ragen (Prüfung 16.12.)
AUSLASSEN = {946125280, 1814127672, 1411911598, 7562152962}
INNEN = 3.0                     # m nach innen: auch Objektränder (Wartehäuschen, Container) bleiben innerhalb


def daten_ordner():
    d = os.environ.get("AUSSTATTUNG_OST_DATEN")
    return Path(d) if d else OSM_DIR


def laden_ost(name):
    """Liste der Ost-Ergänzung zu data/osm/<name>.pkl (leer, wenn noch nicht übernommen)."""
    p = daten_ordner() / f"{name}_ost.pkl"
    return pickle.load(open(p, "rb")) if p.exists() else []


def bloecke():
    return sorted({(e, n) for e, n in EXTRA_BLOCKS if e >= E_OST})


def gebiet():
    import ost2_grenze
    a = shapely.union_all([shapely.box(e * 1000, n * 1000, e * 1000 + 2000, n * 1000 + 2000) for e, n in bloecke()])
    a = a.intersection(shapely.box(E_OST * 1000, 0, ost2_grenze.SCHNITT_E, GRENZE_N))
    a = a.buffer(-INNEN, join_style="mitre")
    # nichts im Wasser: Gewässerflächen (Basis-DLM vegwater.pkl, Neckar, Seen, Teiche) + 0,5 m ausgespart
    from config import DATA
    W = pickle.load(open(DATA / "bdlm" / "vegwater.pkl", "rb"))["waters"]
    ws = [shapely.from_wkb(w[0]) for w in W]
    ws = [g for g in ws if g.intersects(a)]
    return a.difference(shapely.union_all(ws).buffer(0.5)) if ws else a


def scan():
    import osmium
    from pyproj import Transformer
    import details
    import zaeune
    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    inv = Transformer.from_crs(25832, 4326, always_xy=True)
    G = gebiet()
    shapely.prepare(G)
    x0, y0, x1, y1 = G.bounds
    lo, hi = inv.transform(x0 - 500, y0 - 500), inv.transform(x1 + 500, y1 + 500)
    det, zn, bank = {}, {}, {}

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
            if not shapely.contains_xy(G, x, y):
                return
            if art is not None and n.id not in det:
                o = dict(id=n.id, art=art, xy=(x, y), shelter=t.get("shelter", ""), cap=t.get("capacity", ""),
                         htyp=t.get("fire_hydrant:type", ""), access=t.get("access", ""))
                det[n.id] = o
                if art in ("schranke", "tor"):
                    self.tore[n.id] = o
            if bench and n.id not in bank:
                bank[n.id] = dict(id=n.id, xy=(x, y), direction=t.get("direction", ""),
                                  backrest=t.get("backrest", ""), material=t.get("material", ""),
                                  seats=t.get("seats", ""))

        def way(self, w):
            t = w.tags
            hw, bar = t.get("highway"), t.get("barrier")
            if not hw and not bar:
                return
            ids = [nd.ref for nd in w.nodes]
            for i, ref in enumerate(ids):                                            # wie details.scan (Tore)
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
            if bar not in ("fence", "wall", "hedge"):                                # wie zaeune.scan
                return
            if t.get("bridge", "no") != "no" or t.get("layer", "0") not in ("0", "") or t.get("indoor") == "yes" \
                    or t.get("wall") in ("city_wall", "retaining_wall", "noise_barrier"):
                return
            try:
                ll = np.array([(nd.lon, nd.lat) for nd in w.nodes if nd.location.valid()])
            except Exception:  # noqa: BLE001
                return
            if len(ll) < 2:
                return
            xy = np.column_stack(tr.transform(ll[:, 0], ll[:, 1]))
            ln = shapely.LineString(xy)
            if not G.intersects(ln):
                return
            stuecke = [g for g in getattr(ln.intersection(G), "geoms", [ln.intersection(G)])
                       if g.geom_type == "LineString" and g.length >= 1.5]
            if not stuecke:
                return
            alt = zn.get(w.id)
            if alt is not None and sum(shapely.LineString(s["xy"]).length for s in alt) >= \
                    sum(s.length for s in stuecke):
                return                                                               # schon (vollständiger) gelesen
            zn[w.id] = [dict(id=w.id, art=bar, xy=np.asarray(g.coords), h=zaeune._hoehe(t), typ=t.get("fence_type", ""),
                             mat=t.get("material", ""), wall=t.get("wall", "")) for g in stuecke]

    for f in PBFS:
        h = H()
        h.apply_file(str(f), locations=True, idx="flex_mem")
        print(f.name, "fertig:", len(det), "Details,", len(zn), "Zaunwege,", len(bank), "Bänke", flush=True)
    out = daten_ordner()
    out.mkdir(parents=True, exist_ok=True)
    D = [det[k] for k in sorted(det) if k not in AUSLASSEN]
    Z = [s for k in sorted(zn) for s in zn[k]]
    B = [bank[k] for k in sorted(bank)]
    pickle.dump(D, open(out / "details_ost.pkl", "wb"))
    pickle.dump(Z, open(out / "zaeune_ost.pkl", "wb"))
    pickle.dump(B, open(out / "benches_ost.pkl", "wb"))
    lang = collections.Counter()
    for o in Z:
        lang[o["art"]] += shapely.LineString(o["xy"]).length
    print(len(D), "Details", dict(collections.Counter(o["art"] for o in D)))
    print(len(Z), "Zaunstücke", {k: f"{v / 1000:.1f} km" for k, v in lang.items()})
    print(len(B), "Bänke ->", out)


if __name__ == "__main__":
    scan()
