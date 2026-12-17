"""Findet Höhensprünge/Knicke ("Sprungschanzen") an Knoten und Brückenenden.

python check_jumps.py [klassen]   (Standard: motorway,trunk,primary inkl. _link)
"""
import sys

import numpy as np

import bridges
from roads import load_roads, road_profile

classes = tuple((sys.argv[1] if len(sys.argv) > 1 else "motorway,trunk,primary").split(","))
import chains

roads = load_roads()
bridges.init_ground_ends(roads)
chains.build(roads, use_cache=False)


def surface(r):
    """(xy, z) entlang des Wegs: Brücke = Deckprofil, sonst Straßenprofil."""
    if r["bridge"]:
        s, xy, z, _ = bridges.profile(r)
        return xy, z
    return road_profile(r)


def end_grade(xy, z, at_start, L=10.0):
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    if d[-1] < L:
        L = d[-1]
    if at_start:
        return (np.interp(L, d, z) - z[0]) / max(L, 1e-6)      # Steigung vom Knoten weg
    return (np.interp(d[-1] - L, d, z) - z[-1]) / max(L, 1e-6)


ends = {}
for r in roads:
    if not r["hw"].startswith(classes) or r["line"].length < 4:
        continue
    xy, z = surface(r)
    for at_start, nid in ((True, r["nodes"][0]), (False, r["nodes"][-1])):
        ends.setdefault(nid, []).append((r, z[0] if at_start else z[-1], end_grade(xy, z, at_start)))

issues = []
for nid, lst in ends.items():
    if len(lst) < 2:
        continue
    zs = np.array([e[1] for e in lst])
    step = zs.max() - zs.min()
    # Knick: zwei durchgehende Wege (Fortsetzung) -> Steigung A vom Knoten + Steigung B vom Knoten ≈ 0
    kink = 0.0
    if len(lst) == 2:
        kink = abs(lst[0][2] + lst[1][2])
    if step > 0.15 or kink > 0.04:
        r0 = lst[0][0]
        xy = r0["xy"][0] if r0["nodes"][0] == nid else r0["xy"][-1]
        issues.append((max(step, kink * 10), step, kink, xy, [(e[0]["ref"] or e[0]["name"], e[0]["hw"],
                                                               "Brücke" if e[0]["bridge"] else "") for e in lst]))
issues.sort(key=lambda t: -t[0])
print(f"{len(issues)} auffällige Knoten (Sprung > 15 cm oder Knick > 4 %)")
for sc, step, kink, xy, ws in issues[:25]:
    print(f"  E {xy[0]:.0f} N {xy[1]:.0f}  Sprung {step*100:5.1f} cm  Knick {kink*100:4.1f} %  {ws}")
