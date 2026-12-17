"""Fahrbahnmarkierungen als Geometrie (Strichlinien, Rand-/Mittellinien)."""
import numpy as np
import shapely
from shapely.geometry import LineString, Point

NO_MARK = {"residential", "living_street", "service", "road", "unclassified"}


def junctions(roads):
    """Knoten-ID -> (x, y, Radius), wo sich >= 3 Wegenden/Durchgänge treffen."""
    cnt, pos, wmax = {}, {}, {}
    for r in roads:
        ids = r["nodes"]
        for i, nid in enumerate(ids):
            c = 1 if i in (0, len(ids) - 1) else 2
            cnt[nid] = cnt.get(nid, 0) + c
            pos[nid] = r["xy"][i]
            wmax[nid] = max(wmax.get(nid, 0), r["w"])
    return {n: (pos[n][0], pos[n][1], wmax[n] / 2 + 2.0) for n, c in cnt.items() if c >= 3}


def _offset(xy, off):
    d = np.diff(xy, axis=0)
    seg = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    tan = np.zeros_like(xy)
    tan[:-1] += seg
    tan[1:] += seg
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
    cosang = np.ones(len(xy))
    if len(xy) > 2:
        cosang[1:-1] = np.clip((seg[:-1] * seg[1:]).sum(1), -1, 1)
    miter = 1 / np.maximum(np.sqrt((1 + cosang) / 2), 0.5)
    return xy + nrm * (off * miter)[:, None]


def _substring(line, a, b, step=2.0):
    a, b = max(0.0, a), min(line.length, b)
    if b - a < 0.3:
        return None
    n = max(2, int(np.ceil((b - a) / step)) + 1)
    s = np.linspace(a, b, n)
    return np.array([line.interpolate(v).coords[0] for v in s])


def line_specs(r, urban):
    """Liste (Querversatz, Breite, Strich, Lücke); Strich=0 -> durchgezogen."""
    hw = r["hw"]
    base = hw.replace("_link", "")
    if base in NO_MARK and not (base == "unclassified" and not urban):
        return []
    w = r["w"]
    oneway = r["oneway"] in ("yes", "1", "-1") or base == "motorway" or r["junction"] == "roundabout"
    specs = []
    if base == "motorway" and hw.endswith("_link"):
        return [(w / 2 - 0.3, 0.15, 0, 0), (-w / 2 + 0.3, 0.30, 0, 0)]
    if base == "motorway":
        lanes = r.get("fsz") or max(1, round((w - 3.0) / 3.75))
        left = w / 2 - 0.75
        specs.append((left, 0.15, 0, 0))
        for i in range(1, lanes):
            specs.append((left - i * 3.75, 0.15, 6.0, 12.0))
        specs.append((left - lanes * 3.75, 0.30, 0, 0))
        return specs
    dash, gap = (3.0, 6.0) if urban else (6.0, 12.0)
    if oneway:
        lanes = r.get("fsz") or max(1, round(w / 3.3))
        lanes = min(lanes, max(1, int(w // 2.75)))
        lw = w / lanes
        for i in range(1, lanes):
            specs.append((w / 2 - i * lw, 0.12, dash, gap))
        if not urban or base in ("trunk", "primary"):
            specs += [(w / 2 - 0.3, 0.12, 0, 0), (-w / 2 + 0.3, 0.12, 0, 0)]
        return specs
    lanes = r.get("fsz") or max(2, round(w / 3.2))
    lanes = min(lanes, max(2, int(w // 2.75)))
    if lanes >= 4:
        specs += [(0.1, 0.12, 0, 0), (-0.1, 0.12, 0, 0)]
        lw = w / lanes
        for i in range(1, lanes // 2):
            specs += [(i * lw, 0.12, dash, gap), (-i * lw, 0.12, dash, gap)]
    elif w >= 5.5:
        specs.append((0.0, 0.12, dash, gap))
    if not urban and w >= 5.5:
        specs += [(w / 2 - 0.25, 0.12, 0, 0), (-w / 2 + 0.25, 0.12, 0, 0)]
    return specs


def way_marking_pieces(r, junc, is_urban):
    """-> Liste von (xy-Punkte Nx2, Breite) im Weltmaß; Kreuzungsbereiche ausgespart."""
    line = r["line"]
    if line.length < 12:
        return []
    mid = line.interpolate(0.5, normalized=True)
    urban = is_urban(mid.x, mid.y)
    specs = line_specs(r, urban)
    if not specs:
        return []
    # Sperrintervalle entlang des Wegs um Kreuzungsknoten
    blocked = []
    for i, nid in enumerate(r["nodes"]):
        if nid in junc:
            x, y, rad = junc[nid]
            s = line.project(Point(x, y))
            blocked.append((s - rad, s + rad))
    blocked.sort()
    free, cur = [], 0.0
    for a, b in blocked:
        if a > cur:
            free.append((cur, a))
        cur = max(cur, b)
    if cur < line.length:
        free.append((cur, line.length))
    out = []
    for off, mw, dash, gap in specs:
        for a, b in free:
            if b - a < 1.0:
                continue
            if dash == 0:
                pieces = [(a + k, min(b, a + k + 25.0)) for k in np.arange(0, b - a, 25.0)]
            else:
                P = dash + gap
                k0 = np.floor(a / P)
                pieces = []
                s = k0 * P
                while s < b:
                    pa, pb = max(s, a), min(s + dash, b)
                    if pb - pa > 0.4:
                        pieces.append((pa, pb))
                    s += P
            for pa, pb in pieces:
                xy = _substring(line, pa, pb)
                if xy is None:
                    continue
                if abs(off) > 1e-6:
                    xy = _offset(xy, off)
                out.append((xy, mw))
    return out


def overlap_mask(ri, roads, tree, node_ways):
    """Fläche anderer Straßen derselben Ebene, die Weg ri überlappen (ohne reine Fortsetzungen)."""
    r = roads[ri]
    cont = {ri}
    for nid in (r["nodes"][0], r["nodes"][-1]):
        ws = node_ways.get(nid, [])
        if len(ws) <= 2:
            cont.update(ws)
    geoms = []
    for i in tree.query(r["line"].buffer(r["w"] / 2 + 15)):
        o = roads[i]
        if int(i) in cont or o["bridge"] != r["bridge"]:
            continue
        geoms.append(shapely.buffer(o["line"], o["w"] / 2 + 0.3, quad_segs=3))
    if not geoms:
        return None
    m = shapely.union_all(geoms)
    shapely.prepare(m)
    return m


def clip_pieces(pieces, mask):
    if mask is None:
        return pieces
    out = []
    for xy, mw in pieces:
        ls = LineString(xy)
        if not mask.intersects(ls):
            out.append((xy, mw))
            continue
        rest = ls.difference(mask)
        for g in getattr(rest, "geoms", [rest]):
            if g.geom_type == "LineString" and g.length > 0.6:
                out.append((np.array(g.coords), mw))
    return out


def _quad(c, t, n, a0, a1, l0, l1):
    """Rechteck: entlang t von a0..a1, quer (n) von l0..l1."""
    return np.array([c + t * a0 + n * l0, c + t * a1 + n * l0, c + t * a1 + n * l1, c + t * a0 + n * l1])


def _frame(line, s):
    s = float(np.clip(s, 0.5, line.length - 0.5))
    p = np.array(line.interpolate(s).coords[0])
    q = np.array(line.interpolate(min(line.length, s + 1)).coords[0])
    o = np.array(line.interpolate(max(0, s - 1)).coords[0])
    t = q - o
    t /= max(np.linalg.norm(t), 1e-9)
    return p, t, np.array([-t[1], t[0]])


def junction_marks(roads, tree, node_ways, junc, nodes, sig_kd, sig_pts, get_mask):
    """Haltelinien, Zebrastreifen, Furten -> Liste von (Mittelpunkt, Quad 4x2, Weg).

    junc/nodes: bereits auf die Kachel eingeschränkt. get_mask(index) -> Überlappungsmaske.
    """
    out = []
    by_id = {}
    for n in nodes:
        by_id.setdefault(n["kind"], []).append(n)
    # Haltelinien an Kreuzungen mit Ampel bzw. Stopp/Vorfahrt-gewähren
    stop_pts = np.array([[n["x"], n["y"]] for n in by_id.get("stop", []) + by_id.get("give_way", [])]) \
        if by_id.get("stop") or by_id.get("give_way") else np.zeros((0, 2))
    from scipy.spatial import cKDTree
    stop_kd = cKDTree(stop_pts) if len(stop_pts) else None
    for nid, (x, y, rad) in junc.items():
        near_sig = len(sig_pts) and sig_kd.query([x, y])[0] < 30
        for wi in node_ways.get(nid, []):
            r = roads[wi]
            if r["hw"] in ("service",) or r["line"].length < 15 or r["bridge"]:
                continue
            at_start = r["nodes"][0] == nid
            at_end = r["nodes"][-1] == nid
            if not (at_start or at_end):
                continue
            # Haltestelle nur auf Zufahrten mit Ampel oder Stopp/Vorfahrt-Schild in der Nähe
            if not near_sig:
                if stop_kd is None:
                    continue
                d, _ = stop_kd.query(np.array(r["line"].interpolate(10 if at_start else r["line"].length - 10).coords[0]))
                if d > 15:
                    continue
            oneway = r["oneway"] in ("yes", "1") or r["hw"].startswith("motorway")
            if oneway and at_start:
                continue                       # Einbahn führt aus der Kreuzung heraus
            # Abstand: bis die Fahrbahn die anderen Straßen verlässt
            line = r["line"]
            mask = get_mask(wi)
            s_list = np.arange(1.0, min(40.0, line.length - 1), 0.5)
            s_from_j = None
            for sv in s_list:
                s = sv if at_start else line.length - sv
                if mask is None or not mask.contains(shapely.Point(line.interpolate(s).coords[0])):
                    s_from_j = sv + 1.0
                    break
            if s_from_j is None:
                continue
            s = s_from_j if at_start else line.length - s_from_j
            p, t, n = _frame(line, s)
            if at_start:
                t, n = -t, -n                   # t zeigt zur Kreuzung
            w = r["w"]
            l0, l1 = (-w / 2 + 0.3, w / 2 - 0.3) if oneway else (-w / 2 + 0.3, -0.15)
            out.append((p, _quad(p, t, n, -0.25, 0.25, l0, l1), r))
    # Zebrastreifen und Furten an Fußgängerüberwegen
    for kind in ("zebra", "signals_crossing"):
        for nd in by_id.get(kind, []):
            pt = shapely.Point(nd["x"], nd["y"])
            i = tree.nearest(pt)
            r = roads[i]
            if r["line"].distance(pt) > 2.5 or r["hw"].startswith("motorway") or r["bridge"]:
                continue
            s = r["line"].project(pt)
            if s < 2 or s > r["line"].length - 2 or r["line"].length < 20:
                continue
            p, t, n = _frame(r["line"], s)
            m = get_mask(int(i))
            if m is not None and m.contains(shapely.Point(p)):
                continue                       # liegt in der Kreuzungsfläche einer anderen Straße
            w = r["w"]
            if kind == "zebra":
                k = int((w - 0.6) // 1.0)
                for j in range(k):
                    l0 = -w / 2 + 0.3 + j * 1.0 + 0.25
                    out.append((p, _quad(p, t, n, -2.0, 2.0, l0, l0 + 0.5), r))
            else:
                for a in (-2.0, 2.0):            # Furt: zwei unterbrochene Linien quer
                    for l0 in np.arange(-w / 2 + 0.3, w / 2 - 0.3, 0.7):
                        out.append((p, _quad(p, t, n, a - 0.125, a + 0.125, l0, min(l0 + 0.5, w / 2 - 0.3)), r))
    return out


def ribbons(pieces):
    """Viele schmale Bänder -> (Vertices Nx2, Dreiecke)."""
    V, T = [], []
    base = 0
    for xy, mw in pieces:
        left = _offset(xy, mw / 2)
        right = _offset(xy, -mw / 2)
        n = len(xy)
        v = np.empty((2 * n, 2))
        v[0::2], v[1::2] = left, right
        V.append(v)
        for i in range(n - 1):
            a, b, c, e = base + 2 * i, base + 2 * i + 1, base + 2 * i + 2, base + 2 * i + 3
            T += [(a, b, e), (a, e, c)]
        base += 2 * n
    if not V:
        return np.zeros((0, 2)), np.zeros((0, 3), int)
    return np.vstack(V), np.array(T)
