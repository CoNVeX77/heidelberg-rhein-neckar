"""Gerichtete Fahrwege entlang einer Straßennummer (z. B. B 3) für KI-Splines.

Graph über ALLE Knoten der Wege (Wege kreuzen sich auch an Zwischenknoten), Einbahnstraßen gerichtet.
routes(roads, ref, nmin, nmax) -> [(Segmente Nord->Süd), (Segmente Süd->Nord)], Segment = (way, i, fwd):
Abschnitt zwischen Knoten i und i+1 des Wegs, fwd = in Wegrichtung befahren.
Fremde Straßen nur mit Strafgewicht, um kleine Lücken im OSM-ref zu überbrücken.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

CAR = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
       "tertiary", "tertiary_link", "unclassified", "residential"}


def has_ref(r, ref):
    return ref in [q.strip() for q in r["ref"].split(";")]


def routes(roads, ref, nmin=-1e18, nmax=1e18, penalty=6.0, foreign=("primary", "secondary", "trunk", "tertiary")):
    idx, pos = {}, []
    src, dst, wt, seg = [], [], [], []

    def nid(n, xy):
        if n not in idx:
            idx[n] = len(pos)
            pos.append(xy)
        return idx[n]
    for r in roads:
        own = has_ref(r, ref)
        if r["hw"] not in CAR or (not own and not r["hw"].startswith(foreign)) or r["hw"].startswith("motorway"):
            continue
        xy = r["xy"]
        d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        f = 1.0 if own else penalty
        for i in range(len(xy) - 1):
            a, b = nid(r["nodes"][i], xy[i]), nid(r["nodes"][i + 1], xy[i + 1])
            if r["oneway"] != "-1":
                src.append(a); dst.append(b); wt.append(d[i] * f + 1e-3); seg.append((r, i, True))
            if r["oneway"] not in ("yes", "1"):
                src.append(b); dst.append(a); wt.append(d[i] * f + 1e-3); seg.append((r, i, False))
    P = np.array(pos)
    n = len(P)
    # bei parallelen Kanten die leichteste behalten
    best = {}
    for k, (a, b, w) in enumerate(zip(src, dst, wt)):
        if (a, b) not in best or w < wt[best[(a, b)]]:
            best[(a, b)] = k
    ks = np.array(list(best.values()))
    G = coo_matrix((np.array(wt)[ks], (np.array(src)[ks], np.array(dst)[ks])), shape=(n, n)).tocsr()
    own_nodes = np.array(sorted({idx[r["nodes"][j]] for r in roads if has_ref(r, ref) and r["hw"] in CAR
                                 for j in range(len(r["nodes"])) if r["nodes"][j] in idx}))
    own_nodes = own_nodes[(P[own_nodes, 1] >= nmin) & (P[own_nodes, 1] <= nmax)]
    north = int(own_nodes[np.argmax(P[own_nodes, 1])])
    south = int(own_nodes[np.argmin(P[own_nodes, 1])])
    out = []
    for a, want_south in ((north, True), (south, False)):
        D, pred = dijkstra(G, indices=a, return_predecessors=True)
        ok = own_nodes[np.isfinite(D[own_nodes])]
        b = int(ok[np.argmin(P[ok, 1])]) if want_south else int(ok[np.argmax(P[ok, 1])])
        path = [b]
        while path[-1] != a:
            path.append(int(pred[path[-1]]))
        path = path[::-1]
        out.append([seg[best[(u, v)]] for u, v in zip(path, path[1:])])
    return out


def polyline(segs):
    """Segmente -> (xy (n,2), Weg je Punkt-Abschnitt, fwd je Abschnitt)."""
    pts, ways, fwds = [], [], []
    for r, i, fwd in segs:
        a, b = (r["xy"][i], r["xy"][i + 1]) if fwd else (r["xy"][i + 1], r["xy"][i])
        if not pts:
            pts.append(a)
        pts.append(b)
        ways.append(r)
        fwds.append(fwd)
    return np.array(pts), ways, fwds
