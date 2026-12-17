"""Sucht Garagen-/Tunnelrampen (Service-Weg, der an einem Ende in einen Tunnel-Weg mündet), die eine Nachbarfahrbahn
im Grundriss überlappen und sie herunterziehen. Misst die Nachbarfahrbahn im installierten Stand."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import json
from pathlib import Path
import numpy as np
import shapely
import ai_network, bridges, chains
import underpass_auto as ua
from roads import load_roads
from config import AC_ROOT, TRACK_NAME, BUILD

DRIVE = ua.DRIVE
allr = load_roads(); bridges.init_ground_ends(allr); chains.build(allr, use_cache=True)
at = ua._installed_road(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(AC_ROOT) / "content" / "tracks" / TRACK_NAME)
tun_nodes = {}
for r in allr:
    if r.get("tunnel"):
        for nid in (r["nodes"][0], r["nodes"][-1]):
            tun_nodes[nid] = r
ramps = [r for r in allr if not r.get("tunnel") and not r.get("bridge") and (r["nodes"][0] in tun_nodes or r["nodes"][-1] in tun_nodes)
         and r["hw"] in ("service", "residential", "unclassified", "living_street", "tertiary", "tertiary_link", "secondary_link", "primary_link")]
roads = [r for r in allr if r["hw"] in DRIVE and not r.get("tunnel") and not r.get("bridge")]
tree = shapely.STRtree([r["line"] for r in roads])
prof = {}
def pz(r, s):
    if r["id"] not in prof: prof[r["id"]] = ai_network.profile_z(r)[1:]
    return float(np.interp(s, *prof[r["id"]]))
out = {}
for ramp in ramps:
    for j in tree.query(ramp["line"].buffer(12)):
        q = roads[j]
        if q is ramp or set(q["nodes"]) & {ramp["nodes"][0], ramp["nodes"][-1]} and False:
            continue
        L = q["line"].length; half = q["w"] / 2
        hits = []
        for s in np.arange(0.5, L, 1.0):
            p = q["line"].interpolate(s)
            d = ramp["line"].distance(p)
            if d > half + ramp["w"] / 2 + 1.0:
                continue
            zr = pz(ramp, ramp["line"].project(p)); zq = pz(q, s)
            if 0.25 < zq - zr < 2.6:
                hits.append(s)
        if len(hits) < 4:
            continue
        s0, s1 = min(hits), max(hits)
        n = bad = 0; worst = 0.0
        for s in np.arange(s0, s1 + 0.01, 1.0):
            p0 = np.array(q["line"].interpolate(s).coords[0]); p1 = np.array(q["line"].interpolate(min(s + 0.4, L)).coords[0])
            t = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9); nrm = np.array([-t[1], t[0]]); zq = pz(q, s)
            for f in (-0.7, 0.0, 0.7):
                h = at(*(p0 + nrm * half * f)); n += 1
                dv = 99.0 if not len(h) else float(np.min(np.abs(h - zq)))
                bad += int(dv > 0.3); worst = max(worst, dv if dv < 90 else 0)
        key = q["id"]
        if bad and (key not in out or bad > out[key]["bad"]):
            p = q["line"].interpolate((s0 + s1) / 2)
            out[key] = dict(hw=q["hw"], name=str(q.get("ref") or q.get("name") or ""), ramp=ramp["id"], range=[round(s0, 1), round(s1, 1)], bad=bad, n=n,
                            worst=round(worst, 2), e=round(p.x), n_=round(p.y))
print(len(ramps), "Rampen an Tunnelwegen,", len(out), "Nachbarfahrbahnen mit Fehlproben")
for k, v in sorted(out.items(), key=lambda kv: -kv[1]["bad"]):
    print(f"  {v['bad']:3d}/{v['n']:3d} max {v['worst']:.2f} m  Weg {k} {v['hw']:12s} {v['name'][:24]:24s} E{v['e']} N{v['n_']} Abschnitt {v['range']} (Rampe {v['ramp']})")
(BUILD / "rampen_nachbarn.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
