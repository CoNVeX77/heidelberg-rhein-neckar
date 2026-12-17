"""Gleisbrücken prüfen.

Für jede Bahn-/Straßenbahnbrücke aus rail.pkl:
  - Höhe des Gleisdecks über dem Gelände (Enden, Maximum)
  - liegt sie auf/neben einer Straßenbrücke (Straßenbahn auf der Straßenbrücke)? Höhenunterschied zum Straßendeck
  - Stufe zum anschließenden Gleis ohne Brücke (das liegt auf dem Gelände)
Nur lesend.   python audit_gleisbruecken.py  -> build/gleisbruecken.json
"""
import json

import numpy as np
import shapely

import bridges
import build
import rail_clearance


def main():
    build._init_worker()
    ctx = build.RAILCTX
    rails, roads, rtree = ctx["rails"], ctx["roads"], ctx["road_tree"]
    road_bridges = [q for q in roads if q.get("bridge")]
    rb_tree = shapely.STRtree([q["line"] for q in road_bridges])
    out = []
    for r in rails:
        if not r["bridge"] or r["tunnel"] or r["line"].length <= 4:
            continue
        as_bridge = not rail_clearance.conflict(r, roads, rtree)
        s, xy, z, zg = bridges.profile(r)
        mid = r["line"].interpolate(0.5, normalized=True)
        rec = dict(id=int(r["id"]), kind=r["kind"], len=round(float(r["line"].length), 1), e=round(mid.x), n=round(mid.y),
                   as_bridge=bool(as_bridge), end0=round(float(z[0] - zg[0]), 2), end1=round(float(z[-1] - zg[-1]), 2),
                   top=round(float((z - zg).max()), 2), ground_ends=[bool(x) for x in bridges.GROUND_ENDS.get(r["id"], (True, True))])
        # Straßenbrücke daneben/darunter (Achsabstand < halbe Straßenbreite + 3 m auf > 60 % der Länge)
        best = None
        for i in rb_tree.query(r["line"].buffer(12)):
            q = road_bridges[i]
            pts = [shapely.Point(p) for p in xy[::2]]
            d = np.array([q["line"].distance(p) for p in pts])
            near = d < q["w"] / 2 + 3.0
            if near.mean() > 0.6:
                zq = bridges.z_at(q, xy[::2][near])
                dz = z[::2][near] - zq
                cand = dict(road=int(q["id"]), hw=q["hw"], name=str(q.get("name") or q.get("ref") or ""), w=round(float(q["w"]), 1),
                            dist=round(float(np.median(d[near])), 1), inside=round(float((d[near] < q["w"] / 2).mean()), 2),
                            dz_med=round(float(np.median(dz)), 2), dz_min=round(float(dz.min()), 2), dz_max=round(float(dz.max()), 2))
                if best is None or cand["dist"] < best["dist"]:
                    best = cand
        rec["road_bridge"] = best
        out.append(rec)
    p = build.BUILD / "gleisbruecken.json"
    p.write_text(json.dumps(out, indent=0), encoding="utf-8")
    kinds = {}
    for o in out:
        kinds[o["kind"]] = kinds.get(o["kind"], 0) + 1
    print(len(out), "Gleisbrücken:", kinds, "| als Brücke gebaut:", sum(o["as_bridge"] for o in out))
    on_road = [o for o in out if o["road_bridge"]]
    print("auf/neben einer Straßenbrücke:", len(on_road), "| davon innerhalb der Fahrbahn (> 50 %):", sum(o["road_bridge"]["inside"] > 0.5 for o in on_road))
    print("\nStraßenbahn/Bahn auf Straßenbrücken (Gleisdeck minus Straßendeck):")
    for o in sorted(on_road, key=lambda o: -abs(o["road_bridge"]["dz_med"]))[:40]:
        b = o["road_bridge"]
        print(f"  {o['kind']:10s} {o['id']:>11d} E{o['e']} N{o['n']} L {o['len']:6.1f}  {b['hw']:12s} {b['name'][:28]:28s} Abst {b['dist']:4.1f} innen {b['inside']:.2f}"
              f"  dz med {b['dz_med']:+.2f} min {b['dz_min']:+.2f} max {b['dz_max']:+.2f}")
    alone = [o for o in out if not o["road_bridge"] and o["as_bridge"]]
    print("\nfreie Gleisbrücken:", len(alone), "| Ende am Boden, aber Deck > 0,5 m über Gelände:",
          sum(1 for o in alone if (o["ground_ends"][0] and o["end0"] > 0.5) or (o["ground_ends"][1] and o["end1"] > 0.5)))
    for o in sorted(alone, key=lambda o: -max(o["end0"] * o["ground_ends"][0], o["end1"] * o["ground_ends"][1]))[:25]:
        print(f"  {o['kind']:10s} {o['id']:>11d} E{o['e']} N{o['n']} L {o['len']:6.1f}  Enden über Gelände {o['end0']:+.2f}/{o['end1']:+.2f} (Boden {o['ground_ends']})  max {o['top']:+.2f}")


if __name__ == "__main__":
    main()
