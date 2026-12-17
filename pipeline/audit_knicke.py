"""Knicke (Polygonecken) und enge Kurven im Straßennetz, wie es gebaut wird (roads.load_roads)."""
import sys, json, collections
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import roads as R
from config import BUILD
allr = R.load_roads()
CL = ["motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "living_street"]
by = {c: [] for c in CL}
node_use = collections.defaultdict(list)
for r in allr:
    if r["hw"] in by and not r.get("tunnel"):
        by[r["hw"]].append(r)
        node_use[r["nodes"][0]].append((r, 0)); node_use[r["nodes"][-1]].append((r, -1))
deg = collections.Counter()
for r in allr:
    for nid in r["nodes"]: deg[nid] += 1
print(f"{'Klasse':15s} {'km':>7s} {'Ecken>4°':>9s} {'>8°':>6s} {'>15°':>6s} {'>30°':>6s} | Wegübergänge >4° / >8° / >15° | engster Radius < halbe Breite+1")
spots = []
for c in CL:
    km = 0; k = [0, 0, 0, 0]; j = [0, 0, 0]; tight = 0
    for r in by[c]:
        xy = np.asarray(r["xy"], float)[:, :2]; km += r["len"] / 1000
        d = np.diff(xy, axis=0); L = np.linalg.norm(d, axis=1); u = d / np.maximum(L[:, None], 1e-9)
        if len(xy) >= 3:
            turn = np.degrees(np.arccos(np.clip((u[:-1] * u[1:]).sum(1), -1, 1)))
            ok = (L[:-1] >= 4) & (L[1:] >= 4)           # echte Ecke: beide Schenkel mindestens 4 m
            for q, t in enumerate((4, 8, 15, 30)): k[q] += int((ok & (turn > t)).sum())
            for i in np.flatnonzero(ok & (turn > 15)):
                spots.append((round(float(turn[i]), 1), c, str(r.get("ref") or r.get("name") or ""), round(xy[i + 1][0]), round(xy[i + 1][1]), "Ecke im Weg", r["id"]))
            # Radius aus drei Punkten
            a, b, cc = xy[:-2], xy[1:-1], xy[2:]
            la, lb, lc = np.linalg.norm(b - a, axis=1), np.linalg.norm(cc - b, axis=1), np.linalg.norm(cc - a, axis=1)
            area = np.abs((b[:, 0] - a[:, 0]) * (cc[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (cc[:, 0] - a[:, 0])) / 2
            rad = np.where(area > 1e-6, la * lb * lc / np.maximum(4 * area, 1e-9), 1e9)
            tight += int(((rad < r["w"] / 2 + 1.0) & (turn > 20)).sum())
        # Übergang zum Folgeweg (Knoten mit genau zwei Wegenden derselben Klassenfamilie, kein Abzweig)
        for end, sign in ((-1, 1),):
            nid = r["nodes"][end]
            others = [(o, e) for o, e in node_use[nid] if o is not r]
            if len(others) == 1 and deg[nid] == 2:
                o, e = others[0]
                oxy = np.asarray(o["xy"], float)[:, :2]
                v1 = xy[-1] - xy[-2]; v2 = (oxy[1] - oxy[0]) if e == 0 else (oxy[-2] - oxy[-1])
                l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if l1 >= 4 and l2 >= 4:
                    t = float(np.degrees(np.arccos(np.clip(v1 @ v2 / (l1 * l2), -1, 1))))
                    for q, th in enumerate((4, 8, 15)): j[q] += int(t > th)
                    if t > 15: spots.append((round(t, 1), c, str(r.get("ref") or r.get("name") or ""), round(xy[-1][0]), round(xy[-1][1]), "Wegübergang", r["id"]))
    print(f"{c:15s} {km:7.1f} {k[0]:9d} {k[1]:6d} {k[2]:6d} {k[3]:6d} | {j[0]:6d} / {j[1]:5d} / {j[2]:5d} | {tight}")
spots.sort(reverse=True)
json.dump(spots, open(BUILD / "knicke.json", "w", encoding="utf-8"), ensure_ascii=False)
print("schärfste Ecken auf Hauptstraßen (ohne residential):")
n = 0
for s in spots:
    if s[1] in ("residential", "living_street", "unclassified"): continue
    print("   ", s); n += 1
    if n >= 14: break
