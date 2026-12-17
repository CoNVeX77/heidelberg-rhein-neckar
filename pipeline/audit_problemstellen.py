"""Problemstellen-Suche in der gebauten Karte
. Nur lesend.

Prüft die installierten KN5 (build/kn5 + Zusatzmodelle im Track-Ordner):
  1. LOCH      – Mittellinie einer Fahrstraße ohne befahrbare Physikfläche darunter (Durchfallgefahr)
  2. HÖHE      – Physikfläche > 1 m neben dem Straßenprofil (falsche Ebene / Kante)
  3. SPRUNG    – Höhensprung > 0,35 m zwischen zwei 4-m-Proben derselben Straße (Schanze/Stufe)
  4. SPLITTER  – Physik-Dreieck mit langer Kante > 40 m und Höhe < 0,5 m (Splitter, Ursache des Hbf-Abhebens)
  5. WAND      – unsichtbare 1WALL-Kollision innerhalb der Fahrbahn (auf Fahrbahnhöhe)
-> build/problemstellen.json + Kurzliste auf stdout

python audit_problemstellen.py [prozesse]
"""
import json
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import shapely

from config import BUILD, ORIGIN_E, ORIGIN_N

DRIVE = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
         "tertiary", "tertiary_link", "unclassified", "residential", "living_street"}
STEP = 4.0
CELL = 8.0


def block_key(e, n):
    ke, kn = int(e // 1000), int(n // 1000)
    return (ke - (0 if ke % 2 else 1), kn - (kn % 2))


def _tris(meshes, want):
    T = [np.asarray(m["v"])[:, :3][np.asarray(m["i"]).reshape(-1, 3)] for m in meshes if want(m["name"])]
    return np.vstack(T) if T else np.zeros((0, 3, 3), np.float32)


def heights_at(T, P):
    """T (k,3,3) AC, P (m,2) AC x/z -> Liste je Punkt: Array aller Trefferhöhen."""
    out = [[] for _ in range(len(P))]
    if not len(T) or not len(P):
        return [np.array(o) for o in out]
    x0, x1 = T[:, :, 0].min(1), T[:, :, 0].max(1)
    z0, z1 = T[:, :, 2].min(1), T[:, :, 2].max(1)
    cx0, cx1 = np.floor(x0 / CELL).astype(int), np.floor(x1 / CELL).astype(int)
    cz0, cz1 = np.floor(z0 / CELL).astype(int), np.floor(z1 / CELL).astype(int)
    grid = defaultdict(list)
    for t in range(len(T)):
        if (cx1[t] - cx0[t] + 1) * (cz1[t] - cz0[t] + 1) > 400:
            continue                                                          # Riesendreieck (Splitter-Prüfung extra)
        for a in range(cx0[t], cx1[t] + 1):
            for b in range(cz0[t], cz1[t] + 1):
                grid[(a, b)].append(t)
    for j, (x, z) in enumerate(P):
        cand = grid.get((int(np.floor(x / CELL)), int(np.floor(z / CELL))), [])
        for t in cand:
            a, b, c = T[t]
            v0, v1 = b - a, c - a
            d = v0[0] * v1[2] - v1[0] * v0[2]
            if abs(d) < 1e-9:
                continue
            u = ((x - a[0]) * v1[2] - v1[0] * (z - a[2])) / d
            w = (v0[0] * (z - a[2]) - (x - a[0]) * v0[2]) / d
            if u >= -1e-5 and w >= -1e-5 and u + w <= 1 + 1e-5:
                out[j].append(float(a[1] + u * v0[1] + w * v1[1]))
    return [np.array(o) for o in out]


def work(job):
    from kn5_read import read
    key, samples = job
    f = BUILD / "kn5" / f"block_{key[0]}_{key[1]}.kn5"
    found = []
    if not f.exists():
        return found
    _, _, meshes, _ = read(f)
    phys = _tris(meshes, lambda n: n[:1].isdigit() and "WALL" not in n.upper())
    # 4. Splitter
    if len(phys):
        e = np.linalg.norm(phys[:, [1, 2, 0]] - phys, axis=2)
        L = e.max(1)
        area = 0.5 * np.linalg.norm(np.cross(phys[:, 1] - phys[:, 0], phys[:, 2] - phys[:, 0]), axis=1)
        h = 2 * area / np.maximum(L, 1e-9)
        bad = np.where((L > 40) & (h < 0.5))[0]
        for t in bad[:200]:
            c = phys[t].mean(0)
            found.append(dict(art="SPLITTER", e=float(c[0] + ORIGIN_E), n=float(ORIGIN_N - c[2]), y=float(c[1]),
                              info=f"Kante {L[t]:.0f} m, Höhe {h[t]:.2f} m"))
    # 1-3. Fahrbahnproben
    for rid, name, P, zg in samples:
        A = np.column_stack([P[:, 0] - ORIGIN_E, -(P[:, 1] - ORIGIN_N)])
        hs = heights_at(phys, A)
        prev = None
        for j, hit in enumerate(hs):
            g = zg[j] - 100.0
            if not len(hit):
                found.append(dict(art="LOCH", e=float(P[j, 0]), n=float(P[j, 1]), y=float(g), info=name, way=rid))
                prev = None
                continue
            y = float(hit[np.argmin(np.abs(hit - g))])
            if abs(y - g) > 1.0:
                found.append(dict(art="HÖHE", e=float(P[j, 0]), n=float(P[j, 1]), y=y, info=f"{name}: {y - g:+.1f} m", way=rid))
            if prev is not None and abs(y - prev) > 0.35:
                found.append(dict(art="SPRUNG", e=float(P[j, 0]), n=float(P[j, 1]), y=y, info=f"{name}: {y - prev:+.2f} m auf {STEP:.0f} m", way=rid))
            prev = y
    return found


def walls(roads, zfun):
    """5. 1WALL-Dreiecke, deren Fußpunkt innerhalb einer Fahrbahn auf Fahrbahnhöhe liegt."""
    from config import AC_ROOT, TRACK_NAME
    from kn5_read import read
    track = AC_ROOT / "content" / "tracks" / TRACK_NAME
    polys = [shapely.buffer(r["line"], max(0.5, r["w"] / 2 - 0.6), cap_style="flat") for r in roads]
    tree = shapely.STRtree(polys)
    found = []
    files = sorted(track.glob("*.kn5"))
    for f in files:
        if f.name.startswith(("far_", "logic_", "trees")):
            continue
        try:
            _, _, meshes, _ = read(f)
        except Exception as ex:                                       # noqa: BLE001
            print("  nicht lesbar:", f.name, ex)
            continue
        for m in meshes:
            if "WALL" not in m["name"].upper():
                continue
            V = np.asarray(m["v"])[:, :3]
            E, N = V[:, 0] + ORIGIN_E, ORIGIN_N - V[:, 2]
            hit = tree.query(shapely.points(E, N), predicate="within")
            seen = set()
            for vi, pi in zip(*hit):
                r = roads[pi]
                zr = zfun(r, E[vi], N[vi]) - 100.0
                if zr + 0.3 < V[vi, 1] < zr + 3.0:                       # ragt über die Fahrbahn (darunter ist harmlos)
                    k = (round(E[vi] / 5), round(N[vi] / 5))
                    if k in seen:
                        continue
                    seen.add(k)
                    found.append(dict(art="WAND", e=float(E[vi]), n=float(N[vi]), y=float(V[vi, 1]),
                                      info=f"{m['name']} in {f.name} auf {r['ref'] or r['name'] or r['hw']}", way=r["id"]))
    return found


def walls_only():
    """nur die Wandprüfung neu (python audit_problemstellen.py --waende) -> ersetzt WAND in problemstellen.json"""
    import ai_network
    import bridges
    import chains
    from roads import load_roads
    allr = load_roads()
    bridges.init_ground_ends(allr)
    chains.build(allr, use_cache=True)
    roads = [r for r in allr if r["hw"] in DRIVE and not r["tunnel"]]
    prof = {r["id"]: (r["line"],) + ai_network.profile_z(r)[1:] for r in roads}

    def zfun(r, e, n):
        line, st, z = prof[r["id"]]
        return float(np.interp(line.project(shapely.Point(e, n)), st, z))
    found = walls(roads, zfun)
    groups = []
    for f in sorted(found, key=lambda f: (f["e"], f["n"])):
        for g in groups:
            if abs(g["e"] - f["e"]) < 25 and abs(g["n"] - f["n"]) < 25:
                g["anzahl"] += 1
                break
        else:
            groups.append(dict(f, anzahl=1, ac=[round(f["e"] - ORIGIN_E, 1), round(f["y"], 1), round(-(f["n"] - ORIGIN_N), 1)]))
    G = [g for g in json.load(open(BUILD / "problemstellen.json", encoding="utf-8")) if g["art"] != "WAND"] + groups
    (BUILD / "problemstellen.json").write_text(json.dumps(G, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wände über Fahrbahnhöhe:", len(groups))


def main():
    import ai_network
    import bridges
    import chains
    from roads import load_roads
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    allr = load_roads()
    bridges.init_ground_ends(allr)
    chains.build(allr, use_cache=True)
    roads = [r for r in allr if r["hw"] in DRIVE and not r["tunnel"]]
    prof = {}
    jobs = defaultdict(list)
    for r in roads:
        xy, st, z = ai_network.profile_z(r)
        prof[r["id"]] = (r["line"], st, z)
        L = r["line"].length
        if L < STEP * 2:
            continue
        s = np.arange(STEP / 2, L - STEP / 2, STEP)
        P = np.array([r["line"].interpolate(v).coords[0] for v in s])
        zg = np.interp(s, st, z)
        keys = np.array([block_key(*p) for p in P])
        for k in {tuple(k) for k in keys}:
            sel = (keys[:, 0] == k[0]) & (keys[:, 1] == k[1])
            jobs[k].append((r["id"], r["ref"] or r["name"] or r["hw"], P[sel], zg[sel]))
    print(f"{len(roads)} Straßen, {sum(len(v) for v in jobs.values())} Abschnitte in {len(jobs)} Blöcken", flush=True)
    with Pool(procs) as pool:
        res = pool.map(work, list(jobs.items()), chunksize=1)
    found = [f for r in res for f in r]

    def zfun(r, e, n):
        line, st, z = prof[r["id"]]
        return float(np.interp(line.project(shapely.Point(e, n)), st, z))
    found += walls(roads, zfun)
    # zusammenfassen: gleiche Art innerhalb 25 m -> eine Stelle
    groups = []
    for f in sorted(found, key=lambda f: (f["art"], f["e"], f["n"])):
        for g in groups:
            if g["art"] == f["art"] and abs(g["e"] - f["e"]) < 25 and abs(g["n"] - f["n"]) < 25:
                g["anzahl"] += 1
                break
        else:
            groups.append(dict(f, anzahl=1))
    for g in groups:
        g["ac"] = [round(g["e"] - ORIGIN_E, 1), round(g["y"], 1), round(-(g["n"] - ORIGIN_N), 1)]
    (BUILD / "problemstellen.json").write_text(json.dumps(groups, ensure_ascii=False, indent=1), encoding="utf-8")
    cnt = defaultdict(int)
    for g in groups:
        cnt[g["art"]] += 1
    print("Stellen:", dict(cnt), "->", BUILD / "problemstellen.json")


if __name__ == "__main__":
    walls_only() if "--waende" in sys.argv else main()
