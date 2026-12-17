"""Feste Blitzer aus dem OSM-Extrakt -> data/osm/blitzer.pkl

Quelle: Knoten highway=speed_camera + Relationen type=enforcement (enforcement=maxspeed: device/from/to, maxspeed).
Nur Standorte in gebauten Detail-Blöcken (build/kn5/block_E_N.kn5). Daten: (c) OpenStreetMap-Mitwirkende, ODbL

python osm_blitzer.py
"""
import pickle
import re

import osmium
from pyproj import Transformer

from config import BUILD, OSM_DIR

# 30.11.: zweiter Extrakt für Bonfeld/A-6-Korridor (Regierungsbezirk Stuttgart)
PBFS = [p for p in (OSM_DIR / "karlsruhe-regbez.osm.pbf", BUILD / "bonfeld" / "stuttgart-regbez.osm.pbf") if p.exists()]


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.cams, self.rels, self.want = {}, [], set()

    def node(self, n):
        if n.tags.get("highway") == "speed_camera":
            self.cams[n.id] = dict(id=n.id, lon=n.location.lon, lat=n.location.lat, tags=dict(n.tags))

    def relation(self, r):
        if r.tags.get("type") == "enforcement" and r.tags.get("enforcement", "maxspeed") == "maxspeed":
            m = [(x.type, x.ref, x.role) for x in r.members]
            self.rels.append(dict(tags=dict(r.tags), members=m))
            self.want |= {ref for t, ref, role in m if t == "n"}


class N(osmium.SimpleHandler):
    def __init__(self, want):
        super().__init__()
        self.want, self.pos = want, {}

    def node(self, n):
        if n.id in self.want:
            self.pos[n.id] = (n.location.lon, n.location.lat)


def main():
    h = H()
    for pbf in PBFS:
        h.apply_file(str(pbf))
    n = N(h.want)
    for pbf in PBFS:
        n.apply_file(str(pbf))
    seen, rels = set(), []                               # Relationen aus beiden Extrakten nur einmal
    for r in h.rels:
        key = tuple(sorted(r["members"]))
        if key not in seen:
            seen.add(key)
            rels.append(r)
    h.rels = rels
    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    blocks = {tuple(map(int, re.findall(r"\d+", p.stem))) for p in (BUILD / "kn5").glob("block_*.kn5")}
    out = []
    for c in h.cams.values():
        c["xy"] = tr.transform(c["lon"], c["lat"])
        ke, kn = int(c["xy"][0] // 1000), int(c["xy"][1] // 1000)
        if (ke - (0 if ke % 2 else 1), kn - (kn % 2)) not in blocks:
            continue
        c["rel"] = []
        for r in h.rels:
            if ("n", c["id"], "device") in r["members"]:
                pts = {role: tr.transform(*n.pos[ref]) for t, ref, role in r["members"] if t == "n" and role in ("from", "to") and ref in n.pos}
                c["rel"].append(dict(maxspeed=r["tags"].get("maxspeed"), **pts))
        out.append(c)
    pickle.dump(out, open(OSM_DIR / "blitzer.pkl", "wb"))
    print(f"{len(h.cams)} Blitzer im Extrakt, {len(h.rels)} Überwachungs-Relationen, {len(out)} im Kartengebiet "
          f"({sum(bool(c['rel']) for c in out)} mit Relation) -> blitzer.pkl")
    for c in out:
        t = c["tags"]
        print(f"  {c['xy'][0]:.0f} {c['xy'][1]:.0f}  maxspeed={t.get('maxspeed')} dir={t.get('direction')} "
              f"rel={[(r['maxspeed'], sorted(k for k in r if k != 'maxspeed')) for r in c['rel']]} {t.get('name') or ''}")


if __name__ == "__main__":
    main()
