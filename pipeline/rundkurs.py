"""Große Runde um die Karte auf bestehenden Straßen suchen.

"gibt es an den Randgebieten Punkte, an denen sich eine Rundstrecke bilden lässt - wie eine große Runde um die
Map, aber mit größtenteils bestehenden Straßen?"
Verfahren: Straßengraph (ab Kreisstraße, Nebenstraßen mit Aufschlag), je Richtungssektor ein Knoten nahe am Kartenrand
als Wegpunkt, dazwischen günstigste Wege mit Aufschlag für Abstand vom Kartenrand; Stichwege (hin und zurück auf
derselben Straße) werden entfernt. Zusätzlich: Paare von Straßenenden am Rand, die ein kurzes neues Stück verbinden würde.

python rundkurs.py  -> build/rundkurs/rundkurs.json
"""
import json
import sys
from collections import defaultdict

import numpy as np
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from config import BUILD, tiles_2km
from roads import load_roads

OUT = BUILD / "rundkurs"
CLS = {"motorway": 1.0, "motorway_link": 1.3, "trunk": 1.0, "trunk_link": 1.3, "primary": 1.0, "primary_link": 1.3,
       "secondary": 1.0, "secondary_link": 1.3, "tertiary": 1.1, "tertiary_link": 1.4, "unclassified": 2.2}
SECTORS = 36
EDGE_KM = 6.0           # Wegpunkte nur aus diesem Streifen am Kartenrand
# Varianten: gedachte neue Verbindungen (UTM-Paare) und Pflichtpunkte; `python rundkurs.py nordost`
VARIANTEN = {
    "nordost": dict(neu=[((495223, 5473110), (495009, 5472015))],                 # Schönbrunn <-> Haag, 1,1 km
                    pflicht=[(491600, 5477000), (495100, 5473000), (486900, 5475500), (485300, 5481500)]),
    # endgültige Runde: die Haager Straße (rundkurs_roads.py) ist jetzt Teil des Netzes
    "runde": dict(neu=[], pflicht=[(494735, 5473181), (486900, 5475500), (485300, 5481500)]),
}


def graph(roads):
    net = [i for i, r in enumerate(roads) if r["hw"] in CLS and len(r["nodes"]) >= 2 and not r["tunnel"]]
    occ = defaultdict(int)
    for i in net:
        nd = roads[i]["nodes"]
        for k, nid in enumerate(nd):
            occ[nid] += 2 if k in (0, len(nd) - 1) else 1
    gid, gxy, edges = {}, [], []
    for i in net:
        r = roads[i]
        xy = np.asarray(r["xy"], float)[:, :2]
        st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        nd = r["nodes"]
        cut = [k for k, nid in enumerate(nd) if k in (0, len(nd) - 1) or occ[nid] >= 2]
        for a, b in zip(cut[:-1], cut[1:]):
            for k in (a, b):
                if nd[k] not in gid:
                    gid[nd[k]] = len(gxy)
                    gxy.append(xy[k])
            if st[b] - st[a] > 0:
                edges.append((gid[nd[a]], gid[nd[b]], float(st[b] - st[a]), i, a, b))
    return np.array(gxy), edges


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    roads = load_roads()
    area = shapely.union_all([shapely.box(e * 1000, n * 1000, e * 1000 + 2000, n * 1000 + 2000) for e, n in tiles_2km()])
    gxy, edges = graph(roads)
    import sys
    var = VARIANTEN.get(sys.argv[1] if len(sys.argv) > 1 else "", None)
    name = sys.argv[1] if var else "rundkurs"
    kd0 = cKDTree(gxy)
    n_real = len(edges)
    for a, b in (var["neu"] if var else []):
        ia_, ib_ = int(kd0.query(a)[1]), int(kd0.query(b)[1])
        edges.append((ia_, ib_, float(np.linalg.norm(gxy[ia_] - gxy[ib_])) * 1.15, -1, 0, 0))
    N = len(gxy)
    dB = shapely.distance(area.boundary, shapely.points(gxy))          # Abstand zum Kartenrand
    ia = np.array([e[0] for e in edges])
    ib = np.array([e[1] for e in edges])
    ln = np.array([e[2] for e in edges])
    fac = np.array([CLS[roads[e[3]]["hw"]] if e[3] >= 0 else 1.0 for e in edges])
    und = csr_matrix((np.r_[ln, ln], (np.r_[ia, ib], np.r_[ib, ia])), shape=(N, N))
    nc, lab = connected_components(und, directed=False)
    big = np.bincount(lab).argmax()
    in_big = lab == big
    print(f"Graph: {N} Knoten, {len(edges)} Kanten, {ln.sum() / 1000:.0f} km; größter Zusammenhang {in_big.mean() * 100:.0f} % der Knoten")
    # Kosten: Länge x Klasse x (1 + Abstand vom Rand / 4 km)
    dmid = (dB[ia] + dB[ib]) / 2
    cost = ln * fac * (1.0 + dmid / 4000.0)
    best = {}
    for k, (a, b) in enumerate(zip(ia, ib)):
        key = (min(a, b), max(a, b))
        if key not in best or cost[k] < cost[best[key]]:
            best[key] = k
    ks = np.array(list(best.values()))
    G = csr_matrix((np.r_[cost[ks], cost[ks]], (np.r_[ia[ks], ib[ks]], np.r_[ib[ks], ia[ks]])), shape=(N, N))
    ekey = {(min(ia[k], ib[k]), max(ia[k], ib[k])): k for k in ks}
    c = np.array(area.centroid.coords[0])
    main_cls = np.zeros(N, bool)
    for k in range(len(edges)):
        if fac[k] <= 1.1:
            main_cls[ia[k]] = main_cls[ib[k]] = True
    deg = np.asarray(und.getnnz(axis=1)).ravel()
    ang = np.degrees(np.arctan2(gxy[:, 1] - c[1], gxy[:, 0] - c[0])) % 360
    wps = []
    for s in range(SECTORS):
        m = in_big & main_cls & (ang >= s * 360 / SECTORS) & (ang < (s + 1) * 360 / SECTORS) & (dB < EDGE_KM * 1000)
        if not m.any():
            continue
        idx = np.where(m)[0]
        # nahe am Rand (Ziel 1,5 km), aber kein Straßenende (dort führt nichts weiter)
        score = np.abs(dB[idx] - 1500) + 3000 * (deg[idx] <= 1)
        wps.append(int(idx[np.argmin(score)]))
    if var:                                                # selbst gewählte Wegpunkte nahe an Pflichtpunkten entfallen
        wps = [w for w in wps if all(np.hypot(gxy[w, 0] - q[0], gxy[w, 1] - q[1]) > 1500 for q in var["pflicht"])]
    for q in (var["pflicht"] if var else []):              # Pflichtpunkte nach Winkel einsortieren
        cand = np.where(in_big)[0]                         # Pflichtpunkte dürfen auch auf Nebenstraßen liegen
        j = int(cand[np.argmin(np.hypot(gxy[cand, 0] - q[0], gxy[cand, 1] - q[1]))])
        wps.append(j)
    wps = sorted(set(wps), key=lambda j: ang[j])
    forced = set() if not var else {int(np.where(in_big)[0][np.argmin(np.hypot(gxy[np.where(in_big)[0], 0] - q[0], gxy[np.where(in_big)[0], 1] - q[1]))]) for q in var["pflicht"]}
    print(f"{len(wps)} Wegpunkte in {SECTORS} Sektoren")

    def route(seq):
        D, PR = dijkstra(G, directed=False, indices=seq, return_predecessors=True)
        legs = []
        for q in range(len(seq)):
            a, b = seq[q], seq[(q + 1) % len(seq)]
            if not np.isfinite(D[q, b]):
                legs.append(None)
                continue
            path = [b]
            while path[-1] != a:
                path.append(int(PR[q, path[-1]]))
            legs.append(path[::-1])
        return legs

    seq = list(wps)
    for _ in range(40):                                   # Stichwege entfernen
        legs = route(seq)
        worst, wi = 0.0, None
        for q in range(len(seq)):
            lin, lout = legs[q - 1], legs[q]
            if not lin or not lout:
                wi, worst = q, 9e9
                break
            ein = {(min(a, b), max(a, b)) for a, b in zip(lin[:-1], lin[1:])}
            eout = {(min(a, b), max(a, b)) for a, b in zip(lout[:-1], lout[1:])}
            dup = sum(ln[ekey[e]] for e in ein & eout)
            if seq[q] in forced:
                continue
            if dup > worst:
                worst, wi = dup, q
        if wi is None or worst < 150.0:
            break
        seq.pop(wi)
    legs = route(seq)
    loop = []
    for lg in legs:
        loop += lg[:-1]
    loop.append(loop[0])
    ek = [ekey[(min(a, b), max(a, b))] for a, b in zip(loop[:-1], loop[1:])]
    total = ln[ek].sum()
    use = defaultdict(int)
    for k in ek:
        use[k] += 1
    twice = sum(ln[k] for k, v in use.items() if v > 1)
    print(f"Runde: {total / 1000:.1f} km über {len(seq)} Wegpunkte; doppelt befahren {twice / 1000:.1f} km; "
          f"mittlerer Abstand zum Kartenrand {dB[loop].mean() / 1000:.1f} km, größter {dB[loop].max() / 1000:.1f} km")
    by = defaultdict(float)
    for k in ek:
        by[roads[edges[k][3]]["hw"].replace("_link", "") if edges[k][3] >= 0 else "NEU"] += ln[k]
    print("  nach Straßenart:", {k: f"{v / 1000:.1f} km" for k, v in sorted(by.items(), key=lambda x: -x[1])})
    secs = []
    for k in ek:
        r = roads[edges[k][3]] if edges[k][3] >= 0 else dict(ref="NEUES STÜCK", hw="neu")
        nm = r.get("ref") or r.get("name") or r["hw"]
        if secs and secs[-1][0] == nm:
            secs[-1][1] += ln[k]
        else:
            secs.append([nm, float(ln[k]), r["hw"], gxy[edges[k][0]].round().tolist()])
    merged = []
    for s in secs:                                         # sehr kurze Zwischenstücke zusammenfassen
        if merged and (s[1] < 300 or merged[-1][0] == s[0]):
            merged[-1][1] += s[1]
        else:
            merged.append(s)
    # Lücken am Rand: Straßenenden nahe am Kartenrand, die ein kurzes neues Stück verbinden würde
    ends = np.where((deg == 1) & (dB < 2500) & main_cls & in_big)[0]
    gaps = []
    if len(ends):
        kd = cKDTree(gxy[ends])
        Dl = dijkstra(und, directed=False, indices=ends)
        for i, j in kd.query_pairs(4000):
            a, b = ends[i], ends[j]
            air = float(np.linalg.norm(gxy[a] - gxy[b]))
            if air > 300 and Dl[i, b] > 6 * air:
                gaps.append((round(air), round(float(Dl[i, b])), gxy[a].round().tolist(), gxy[b].round().tolist()))
    gaps.sort()
    # Kanten in Fahrtreihenfolge: [Weg-ID, Station von, Station bis, Zahl der Äste am Zielknoten, davon ab Kreisstraße]
    nb_all, nb_main = defaultdict(set), defaultdict(set)
    for k in range(len(edges)):
        nb_all[ia[k]].add(ib[k]); nb_all[ib[k]].add(ia[k])
        if fac[k] <= 1.1:
            nb_main[ia[k]].add(ib[k]); nb_main[ib[k]].add(ia[k])
    # Die Runde oben ist ungerichtet gesucht; auf getrennten
    # Richtungsfahrbahnen und in Kreisverkehren (21,9 km) braucht jede Fahrtrichtung ihren eigenen Verlauf.
    # Gerichteter Graph mit Einbahnregeln, dieselbe Wegpunktfolge vorwärts (im Listenlauf) und rückwärts.
    def _ow(r):
        if r["junction"] == "roundabout" or r["hw"] == "motorway":
            return 1
        return {"yes": 1, "1": 1, "-1": -1}.get(r["oneway"], 0)

    dia, dib, dcost, dk = [], [], [], []
    one_node = np.zeros(N, bool)
    for k in range(len(edges)):                            # ALLE Kanten: zwei Einbahnwege zwischen denselben Knoten
        ea, eb, _, wi, pa, pb = edges[k]                   # (Verkehrsinsel) sind zwei verschiedene Richtungen
        o = _ow(roads[wi]) if wi >= 0 else 0
        if o:
            one_node[ea] = one_node[eb] = True
        if o >= 0:
            dia.append(ea); dib.append(eb); dcost.append(cost[k]); dk.append(k)
        if o <= 0:
            dia.append(eb); dib.append(ea); dcost.append(cost[k]); dk.append(k)
    # Beide Richtungen sollen dieselben Straßen benutzen: nur Kanten im Korridor um die ungerichtete Runde
    Ld = gxy[loop]
    sd = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Ld, axis=0), axis=1))]
    td = np.arange(0, sd[-1], 15.0)
    dense = np.column_stack([np.interp(td, sd, Ld[:, 0]), np.interp(td, sd, Ld[:, 1])])
    dcor = cKDTree(dense).query(gxy)[0]
    dia0, dib0, dcost0, dk0 = dia, dib, dcost, dk
    dkey = {}
    for a_, b_, c_, k_ in zip(dia0, dib0, dcost0, dk0):
        if (a_, b_) not in dkey or c_ < cost[dkey[(a_, b_)]]:
            dkey[(a_, b_)] = k_
    two = np.where(in_big & ~one_node & (dcor < 5.0))[0]                  # Wegpunkte: auf der Runde, Zweirichtungsstraße
    kd2 = cKDTree(gxy[two])
    seq2 = [int(w) if (not one_node[w] and dcor[w] < 5.0) else int(two[kd2.query(gxy[w])[1]]) for w in seq]
    Gd = None

    def leg(a_, b_, ref_len):
        """Günstigster gerichteter Weg a_ -> b_, Korridor nur so weit geöffnet wie nötig -> (Knotenfolge, Breite)."""
        for width in (60.0, 150.0, 400.0, 1000.0, 1e9):
            if width >= 1e9:
                # letzter Versuch: alles erlaubt, aber Abstand von der Runde kostet -> nur an Rampen/Einbahnen ausweichen
                pen = [dcost0[i] * (1.0 + (dcor[dia0[i]] + dcor[dib0[i]]) / 2 / 120.0) for i in range(len(dia0))]
                Gw = csr_matrix((pen, (dia0, dib0)), shape=(N, N))
            else:
                keep = [i for i in range(len(dia0)) if dcor[dia0[i]] <= width and dcor[dib0[i]] <= width]
                Gw = csr_matrix(([dcost0[i] for i in keep], ([dia0[i] for i in keep], [dib0[i] for i in keep])), shape=(N, N))
            D2, PR2 = dijkstra(Gw, directed=True, indices=[a_], return_predecessors=True)
            if not np.isfinite(D2[0, b_]):
                continue
            path = [b_]
            while path[-1] != a_:
                path.append(int(PR2[0, path[-1]]))
            path = path[::-1]
            real = sum(ln[dkey[(x, y)]] for x, y in zip(path[:-1], path[1:]))
            if real <= 0.4 * total or width >= 1e9:              # nicht „außen herum“ um die ganze Runde
                return path, width
        return None, None

    def directed(order):
        nodes, widths = [], []
        for q in range(len(order)):
            a_, b_ = order[q], order[(q + 1) % len(order)]
            ref = float(dijkstra(und, directed=False, indices=[a_])[0][b_])
            path, w_ = leg(a_, b_, ref)
            if path is None:
                return None
            nodes += path[:-1]
            widths.append(w_)
        nodes.append(nodes[0])
        out = []
        for a_, b_ in zip(nodes[:-1], nodes[1:]):
            k = dkey[(a_, b_)]
            ea, eb, _, wi, pa, pb = edges[k]
            if wi < 0:
                continue
            r = roads[wi]
            xy = np.asarray(r["xy"], float)[:, :2]
            st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            sa, sb = (st[pa], st[pb]) if ea == a_ else (st[pb], st[pa])
            out.append([int(r["id"]), float(sa), float(sb), len(nb_all[b_]), len(nb_main[b_]), len(nb_all[a_]), len(nb_main[a_])])
        return out, nodes, widths

    if "--diag" in sys.argv:                               # wo bricht die Gegenrichtung im Korridor ab?
        order = seq2[::-1]
        keep = [i for i in range(len(dia0)) if dcor[dia0[i]] <= 400 and dcor[dib0[i]] <= 400]
        Gw = csr_matrix(([dcost0[i] for i in keep], ([dia0[i] for i in keep], [dib0[i] for i in keep])), shape=(N, N))
        for q in range(len(order)):
            a_, b_ = order[q], order[(q + 1) % len(order)]
            D2 = dijkstra(Gw, directed=True, indices=[a_])[0]
            Du = dijkstra(und, directed=False, indices=[a_])[0]
            if D2[b_] < 3.0 * Du[b_] * 2.5 + 2000:
                continue
            # Knoten der ungerichteten Runde zwischen a_ und b_: wo springt die Entfernung?
            near = np.where((dcor < 30) & np.isfinite(D2) & (Du < Du[b_] * 1.3 + 500))[0]
            near = near[np.argsort(Du[near])]
            ratio = D2[near] / np.maximum(Du[near] * 2.5, 200.0)
            j = int(np.argmax(ratio > 4.0)) if (ratio > 4.0).any() else -1
            if j > 0:
                n0, n1 = near[j - 1], near[j]
                print(f"  Teilstück {q}: Gegenrichtung blockiert zwischen E{gxy[n0][0]:.0f} N{gxy[n0][1]:.0f} und E{gxy[n1][0]:.0f} N{gxy[n1][1]:.0f} (Luftlinie von a {Du[n1]:.0f} m)")
            else:
                print(f"  Teilstück {q}: lang ({D2[b_]:.0f}), Stelle nicht eingegrenzt")
        return
    res_f, res_r = directed(seq2), directed(seq2[::-1])
    if res_f is None or res_r is None:
        raise SystemExit("gerichtete Runde nicht geschlossen")
    print("  Korridor je Teilstück (m): Listenlauf", [int(min(w, 9999)) for w in res_f[2]], "Gegenlauf", [int(min(w, 9999)) for w in res_r[2]])
    res_f, res_r = res_f[:2], res_r[:2]
    kanten, nodes_f = res_f
    kanten_r, nodes_r = res_r
    lf = sum(abs(k[2] - k[1]) for k in kanten) / 1000
    lr = sum(abs(k[2] - k[1]) for k in kanten_r) / 1000
    print(f"  gerichtet: im Listenlauf {lf:.1f} km, im Gegenlauf {lr:.1f} km")
    loop = nodes_f
    json.dump(dict(kanten=kanten, kanten_r=kanten_r, linie_r=[gxy[n].round(1).tolist() for n in nodes_r],
                   km_f=lf, km_r=lr, km=float(total / 1000), doppelt_km=float(twice / 1000), wegpunkte=[gxy[w].round().tolist() for w in seq],
                   linie=[gxy[n].round(1).tolist() for n in loop], rand_km=[round(float(v) / 1000, 2) for v in dB[loop]],
                   abschnitte=[[s[0], round(s[1]), s[2], s[3]] for s in merged], luecken=gaps[:60]),
              open(OUT / f"{name}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"  {len(merged)} Abschnitte; {len(gaps)} mögliche Lückenschlüsse am Rand -> {OUT / 'rundkurs.json'}")


if __name__ == "__main__":
    main()
