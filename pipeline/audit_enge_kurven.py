"""Engste Kurven: Radius der Achse (über 16 m Bogen) gegen die Fahrbahnbreite."""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import roads as R
allr = R.load_roads()
CL = ["primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link", "motorway_link", "trunk_link", "unclassified", "residential", "living_street"]
rows = []
for r in allr:
    if r["hw"] not in CL or r.get("tunnel") or r["line"].length < 20: continue
    line = r["line"]; s = np.arange(0, line.length + 1e-6, 2.0)
    P = np.array([line.interpolate(v).coords[0] for v in s])
    if len(P) < 9: continue
    a, b, c = P[:-8], P[4:-4], P[8:]
    ab, bc, ca = (np.linalg.norm(v, axis=1) for v in (b - a, c - b, a - c))
    area = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / 2
    rad = ab * bc * ca / np.maximum(4 * area, 1e-6)
    i = int(np.argmin(rad))
    rows.append((float(rad[i]), r["hw"], str(r.get("ref") or r.get("name") or ""), r["w"], float(b[i][0]), float(b[i][1]), r["id"], bool(r["oneway"] in ("yes", "1", "-1"))))
main = [x for x in rows if x[1] in CL[:8]]
for lim in (8, 12, 20, 30):
    print(f"Hauptstraßen/Rampen mit engstem Radius < {lim} m: {sum(x[0] < lim for x in main)}   | Wohn-/Nebenstraßen: {sum(x[0] < lim for x in rows if x[1] in CL[8:])}")
crit = [x for x in main if x[0] - x[3] / 2 < 2.5]
print("Hauptstraßen/Rampen, bei denen der Innenrand enger als 2,5 m Radius wird:", len(crit))
for x in sorted(main)[:14]:
    print(f"   R {x[0]:5.1f} m, Breite {x[3]:4.1f} m, Innenrand {x[0] - x[3] / 2:5.1f} m  {x[1]:14s} {x[2][:22]:22s} E{x[4]:.0f} N{x[5]:.0f} {'Einbahn' if x[7] else ''}")
json.dump(sorted(rows)[:300], open(__import__("config").BUILD / "enge_kurven.json", "w", encoding="utf-8"), ensure_ascii=False)
