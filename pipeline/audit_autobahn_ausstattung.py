"""Stehen Leitplanken-Kollision oder Masten der Autobahn-Ausstattung in einer Fahrbahn?"""
import sys, re
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, shapely
import kn5_read, ai_network, bridges, chains
from roads import load_roads
from config import ORIGIN_E, ORIGIN_N
DRIVE = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
         "tertiary", "tertiary_link", "unclassified", "residential", "living_street", "service"}
allr = load_roads(); bridges.init_ground_ends(allr); chains.build(allr, use_cache=True)
roads = [r for r in allr if r["hw"] in DRIVE and not r["tunnel"]]
prof = {}
def zr(r, e, n):
    if r["id"] not in prof: prof[r["id"]] = ai_network.profile_z(r)[1:]
    return float(np.interp(r["line"].project(shapely.Point(e, n)), *prof[r["id"]]))
for path in sys.argv[1:]:
    ms = kn5_read.read(path)[2]
    for label, sel, margin in (("Kollision 1WALL_hwrail", lambda m: m["name"].startswith("1WALL"), 0.6), ("Masten/Leitplanke sichtbar", lambda m: re.match(r"hw_(lamp_metal|guardrail)", m["name"]), 0.3)):
        polys = [shapely.buffer(r["line"], max(0.5, r["w"] / 2 - margin), cap_style="flat") for r in roads]
        tree = shapely.STRtree(polys)
        n_v = 0; hits = []
        for m in ms:
            if not sel(m): continue
            V = np.asarray(m["v"])[:, :3]; n_v += len(V)
            E, N = V[:, 0] + ORIGIN_E, ORIGIN_N - V[:, 2]
            vi, pi = tree.query(shapely.points(E, N), predicate="within")
            for a, b in zip(vi, pi):
                r = roads[b]; z0 = zr(r, E[a], N[a]) - 100.0
                if z0 - 0.3 < V[a, 1] < z0 + 3.0:
                    hits.append((round(float(E[a])), round(float(N[a])), r["hw"], str(r.get("ref") or r.get("name") or "")[:14], bool(r.get("bridge")), round(float(r["w"] / 2 - r["line"].distance(shapely.Point(E[a], N[a]))), 1)))
        spots = {}
        for h in hits: spots.setdefault((h[0] // 30, h[1] // 30), h)
        print(f"{path[-40:]}: {label}: {n_v} Punkte, {len(hits)} in Fahrbahnen an {len(spots)} Stellen")
        for h in sorted(spots.values(), key=lambda h: -h[5])[:12]: print("    ", h)
