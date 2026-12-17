"""Knotenprüfung: an gemeinsamen OSM-Knoten müssen die Profilhöhen aller Wege gleich sein."""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np
from collections import defaultdict
import ai_network, bridges, chains
from roads import load_roads
from config import BUILD
DRIVE = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
         "tertiary", "tertiary_link", "unclassified", "residential", "living_street", "service"}
allr = load_roads(); bridges.init_ground_ends(allr); chains.build(allr, use_cache=True)
R = [r for r in allr if r["hw"] in DRIVE]
at = defaultdict(list)
for r in R:
    xy, st, z = ai_network.profile_z(r)
    nodes = r["nodes"]; pts = np.asarray(r["xy"])[:, :2]
    cs = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    for i, nid in enumerate(nodes):
        at[nid].append((r["id"], r["hw"], str(r.get("ref") or r.get("name") or ""), float(np.interp(cs[i], st, z)), bool(r.get("tunnel")), bool(r.get("bridge")),
                        float(pts[i][0]), float(pts[i][1]), i in (0, len(nodes) - 1), r["line"].length))
bad = []
for nid, lst in at.items():
    if len(lst) < 2: continue
    zs = np.array([l[3] for l in lst])
    if zs.max() - zs.min() > 0.25:
        bad.append((round(float(zs.max() - zs.min()), 2), nid, round(lst[0][6]), round(lst[0][7]), [(l[0], l[1], l[2][:14], round(l[3], 2), "T" if l[4] else "B" if l[5] else "", round(l[9])) for l in lst]))
bad.sort(reverse=True)
json.dump(bad, open(BUILD / "knoten_spruenge.json", "w"), ensure_ascii=False)
main = [b for b in bad if any(l[1] != "service" for l in b[4]) and sum(l[1] != "service" for l in b[4]) >= 2]
print(len(at), "Knoten,", len(bad), "mit Höhenunterschied > 0,25 m,", len(main), "davon mit >= 2 Nicht-Service-Wegen")
for b in main[:45]:
    print(f"  dz {b[0]:5.2f} E{b[2]} N{b[3]}", b[4][:4])
