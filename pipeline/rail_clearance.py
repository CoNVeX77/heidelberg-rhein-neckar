"""Bahnbrücken ohne lichte Höhe über einer Fahrstraße.

In den Zonen ohne echte Höhendaten (Hessen/Rheinland-Pfalz, Ersatzgelände) und an einzelnen Datenfehlern liegt eine
Bahnbrücke auf Fahrbahnhöhe quer über der Straße – mit Brüstungs-Kollision ist die Straße dann gesperrt (L 535
E488027 N5473127, L 3105/L 3119 bei Neckarsteinach). Solche Brücken werden nicht als Brücke gebaut, sondern wie
ein Gleis auf dem Gelände (auf der Fahrbahn bündig = Bahnübergang).

  conflict(rail, roads, road_tree) -> True, wenn die Brücke eine Fahrstraße auf (fast) gleicher Höhe kreuzt
  python rail_clearance.py            Liste aller betroffenen Bahnbrücken (nur lesend)
"""
import numpy as np
import shapely

# ohne service: Betriebswege kreuzen Straßenbahnbrücken oft höhengleich auf demselben Bauwerk
DRIVE = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
         "tertiary", "tertiary_link", "unclassified", "residential", "living_street"}
LOW, HIGH = -1.5, 2.0        # m: Gleis minus Fahrbahn in diesem Bereich = keine Durchfahrt (weder drüber noch drunter)

_cache = {}


def _road_z(q, pt):
    import bridges
    from roads import road_profile
    if q.get("bridge"):
        s, xy, z, _ = bridges.profile(q)
    else:
        xy, z = road_profile(q)
    st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    return float(np.interp(q["line"].project(pt), st, z))


def clearances(rail, roads, road_tree):
    """-> Liste (Weg-ID, Klasse, Name, Gleishöhe - Fahrbahnhöhe, E, N) je kreuzender Fahrstraße"""
    import bridges
    s, xy, z, _ = bridges.profile(rail)
    out = []
    for i in road_tree.query(rail["line"]):
        q = roads[i]
        if q["hw"] not in DRIVE or q.get("tunnel") or q.get("bridge"):     # Straßenbrücke = eigenes Bauwerk, kein Konflikt
            continue
        x = q["line"].intersection(rail["line"])
        if x.is_empty:
            continue
        for pt in (x.geoms if hasattr(x, "geoms") else [x]):
            if pt.geom_type != "Point":
                pt = pt.centroid
            zr = float(np.interp(rail["line"].project(pt), s, z))
            out.append((q["id"], q["hw"], str(q.get("ref") or q.get("name") or ""), zr - _road_z(q, pt), pt.x, pt.y))
    return out


def conflict(rail, roads, road_tree):
    key = rail["id"]
    if key not in _cache:
        _cache[key] = any(LOW < c[3] < HIGH for c in clearances(rail, roads, road_tree))
    return _cache[key]


if __name__ == "__main__":
    import build
    build._init_worker()                       # derselbe Datenstand wie im Blockbau
    ctx = build.RAILCTX
    rails, allr, tree = ctx["rails"], ctx["roads"], ctx["road_tree"]
    n = hit = 0
    blocks = set()
    for r in rails:
        if not r.get("bridge") or r.get("tunnel") or r["line"].length <= 4:
            continue
        n += 1
        cl = clearances(r, allr, tree)
        bad = [c for c in cl if LOW < c[3] < HIGH]
        low = [c for c in cl if HIGH <= c[3] < 4.2]
        if bad or low:
            mid = r["line"].interpolate(0.5, normalized=True)
            ke, kn = int(mid.x // 1000), int(mid.y // 1000)
            blk = (ke - (0 if ke % 2 else 1), kn - (kn % 2))
            if bad:
                hit += 1
                blocks.add(blk)
            for c in bad + low:
                print(f"  {'SPERRE' if LOW < c[3] < HIGH else 'niedrig'} Bahnbrücke {r['id']} ({r.get('kind')}, {r['line'].length:.0f} m) über "
                      f"{c[1]} {c[2][:22]} (Weg {c[0]}): Gleis {c[3]:+.1f} m über Fahrbahn, E{c[4]:.0f} N{c[5]:.0f}, Block {blk[0]}_{blk[1]}")
    print(f"{n} Bahnbrücken, {hit} ohne Durchfahrt -> werden als Gleis auf Gelände gebaut; Blöcke: "
          + " ".join(f"{e}_{k}" for e, k in sorted(blocks)))
