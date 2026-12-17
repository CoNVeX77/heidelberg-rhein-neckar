"""Straßentunnel: Höhen im Berg, bedeckte Abschnitte, Röhre mit Portalen und Licht (build/tunnels.kn5).

Ablauf
  init(roads)   nach chains.build: Tunnelwege zu Netzen verbinden, Innenknoten harmonisch zwischen den
                Portalen interpolieren (gerade Gradiente), Profile in roads._PROFILES ablegen und bedeckte
                Abschnitte (Gelände >= CLEAR über Fahrbahn) in roads.TUNNEL_COVER eintragen.
  build()       Röhre (Fahrbahn 1ROAD, Wände 1WALL, Decke, Leuchten) + Portalwände -> build/tunnels.kn5
  ext_config()  CSP-Lichter (immer an) + Leuchten-Emissive

Bedeckte Abschnitte werden in build.py nicht aus dem Gelände geschnitten (Gelände bleibt über der Röhre);
vor den Portalen bleibt der offene Einschnitt wie bisher.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from shapely.ops import substring

import roads as R
from geo import sample

MIN_LEN = 60.0        # kürzere Tunnelnetze bleiben offene Durchfahrten (Unterführungen)
# L 527 Herrenwiesenstraße Obrigheim unter dem Bahnhofsdamm
# (E508404 N5465810, OSM 144123865 tunnel=yes layer -1, 54 m, Gelände bis 10,6 m über der Fahrbahn). Unter MIN_LEN blieb
# sie eine offene Durchfahrt: Fahrbahn schnitt den Damm auf, die Gleise lagen als Bahnübergang auf der Fahrbahn. Netze mit
# einem dieser Wege werden trotz MIN_LEN Tunnel (Röhre, Portale, Gelände/Gleise darüber). Liegt westlich E 508 750.
MIN_LEN_AUSNAHME = {144123865}
MIN_RUN = 15.0        # kürzere bedeckte Stücke ignorieren
GAP_FILL = 60.0       # kürzere Lücken zwischen bedeckten Stücken schließen (Gelände wird dort angehoben)
SHOULDER = 0.9        # Seitenraum je Seite (Notgehweg/Bankett)
H_WALL = 4.6          # Wandhöhe
H_ARCH = 1.3          # Stich der Deckenwölbung
LIGHT_EVERY = 10.0    # Leuchtenabstand (m)
CLEAR = H_WALL + H_ARCH + 0.3   # ab hier Gewölbe-Röhre

CLEAR_RECT = 4.4 + 0.6        # bedeckt schon ab 5,0 m (Stadttunnel Zollhof/B 36 haben 5,3-5,9 m);
                                # zwischen CLEAR_RECT und CLEAR Rechteckquerschnitt. Vorher blieb dort ein offener
                                # Einschnitt, der die Straßen darüber aufschnitt (Löcher L 523, B 36-Rampe).
ROOF = H_WALL + H_ARCH + 0.4    # Mindesthöhe Gelände über Fahrbahn innerhalb bedeckter Stücke
LOD_OUT = 1200.0
CUT_MIN = 0.4         # ab dieser Geländehöhe über Fahrbahnrand: Stützmauer statt Böschung
SKIP_HW = {"service", "track", "path", "footway", "cycleway"}

H_RECT = 4.4          # Rechteckquerschnitt (z. B. Tunnelanfang in offener Bauweise)
WALKWAY = (0.8, 0.15) # Notgehweg Breite, Höhe

# Tunnel-Stile nach Bildvorlagen (Mapillary, nur als Anhaltspunkt nachgebaut)
STYLE_DEFAULT = dict(wall="tunnel_wall", ceiling="tunnel_ceiling", light="tunnel_light", walkway=False)
STYLES = {
    # Schlossbergtunnel Heidelberg: Westteil Rechteck mit Klinkerwänden + Rippendecke, sonst altes Bahngewölbe
    # mit hellen Wänden; Natriumdampf-Licht; Notgehwege beidseitig.
    155222655: dict(wall="tunnel_wall_beige", ceiling="tunnel_ceiling", light="tunnel_light_sodium", walkway=True,
                    rect_until=105.0, rect_wall="tunnel_wall_brick", rect_ceiling="tunnel_ceiling_ribs"),
}

NETS = []             # [{ways, length, runs: [(way, s0, s1)]}]
_INFO = {}            # way id -> dict(xy, z, s, covered runs)
ROOF_FIX = {}         # way id -> Mindestüberdeckung über der Fahrbahn (parkhaus.py: niedrige Garagenzufahrt)
_ROADS = []           # alle Wege (init), für _wing_limits


def _ways(roads):
    return [r for r in roads if r.get("tunnel") and r["hw"] not in SKIP_HW and not r["bridge"]]


def init(roads):
    """Profile + Bedeckung aller Tunnelnetze ab MIN_LEN; idempotent je Prozess."""
    if NETS:
        return
    _ROADS[:] = roads
    tw = _ways(roads)
    by_node = defaultdict(list)
    for r in tw:
        by_node[r["nodes"][0]].append(r)
        by_node[r["nodes"][-1]].append(r)
    # Netze = Zusammenhangskomponenten über gemeinsame Endknoten
    seen, comps = set(), []
    for r in tw:
        if r["id"] in seen:
            continue
        stack, comp = [r], []
        seen.add(r["id"])
        while stack:
            a = stack.pop()
            comp.append(a)
            for n in (a["nodes"][0], a["nodes"][-1]):
                for b in by_node[n]:
                    if b["id"] not in seen:
                        seen.add(b["id"])
                        stack.append(b)
        comps.append(comp)
    # Knoten, die auch an Nicht-Tunnelwegen hängen = Portale
    tid = {r["id"] for r in tw}
    outside = set()
    for r in roads:
        if r["id"] in tid:
            continue
        outside.add(r["nodes"][0])
        outside.add(r["nodes"][-1])
    for comp in comps:
        total = sum(r["line"].length for r in comp)
        if total < MIN_LEN and not any(r["id"] in MIN_LEN_AUSNAHME for r in comp):
            continue
        ends = defaultdict(int)
        for r in comp:
            ends[r["nodes"][0]] += 1
            ends[r["nodes"][-1]] += 1
        nodes = list(ends)
        idx = {n: i for i, n in enumerate(nodes)}
        portal = [n for n in nodes if n in outside or ends[n] == 1]
        if not portal:
            continue
        xy_of = {}
        for r in comp:
            xy_of[r["nodes"][0]] = r["xy"][0]
            xy_of[r["nodes"][-1]] = r["xy"][-1]
        # harmonische Interpolation (Gewicht 1/Länge) -> bei einfachem Zug lineare Gradiente
        A = np.zeros((len(nodes), len(nodes)))
        b = np.zeros(len(nodes))
        for n in portal:
            i = idx[n]
            A[i, i] = 1.0
            b[i] = R.node_z(n, np.asarray(xy_of[n]), max(r["w"] for r in comp))
        for r in comp:
            i, j = idx[r["nodes"][0]], idx[r["nodes"][-1]]
            wgt = 1.0 / max(r["line"].length, 1.0)
            for p, q in ((i, j), (j, i)):
                if nodes[p] not in portal:
                    A[p, p] += wgt
                    A[p, q] -= wgt
        zn = np.linalg.lstsq(A, b, rcond=None)[0]
        net = dict(ways=comp, length=total, runs=[])
        for r in comp:
            L = r["line"]
            n = max(2, int(np.ceil(L.length / 2.0)) + 1)
            s = np.linspace(0, L.length, n)
            xy = np.array([L.interpolate(v).coords[0] for v in s])
            za, zb = zn[idx[r["nodes"][0]]], zn[idx[r["nodes"][-1]]]
            z = za + (zb - za) * s / max(s[-1], 1e-6)
            R._PROFILES[r["id"]] = (xy, z)
            R._NODEZ.setdefault(r["nodes"][0], float(za))
            R._NODEZ.setdefault(r["nodes"][-1], float(zb))
            clear = sample(xy[:, 0], xy[:, 1]) - z
            cov = clear >= CLEAR_RECT
            zusatz = np.zeros(len(s), bool)
            if r["id"] in MIN_LEN_AUSNAHME:
                cov0 = cov
                cov = _unter_gleisen(xy, s, clear, cov, r)
                zusatz = cov & ~cov0           # zählen nicht für is_low (Querschnitt bleibt Gewölbe)
            if r["id"] in HOUSE_PORTAL:
                cov = _under_buildings(xy, s, clear, cov)
            runs = _runs(s, cov)
            _INFO[r["id"]] = dict(xy=xy, z=z, s=s, runs=runs, r=r, clear=clear, zusatz=zusatz)
            if runs:
                R.TUNNEL_COVER[r["id"]] = shapely.MultiLineString([substring(L, a, c) for a, c in runs])
                net["runs"] += [(r, a, c) for a, c in runs]
        NETS.append(net)
    import parkhaus                              # Tiefgarage Bismarckgarten trägt ihre Wege selbst ein
    parkhaus.register(roads)


HOUSE_PORTAL = {24635973}   # nur hier geprüft (allgemein hätte es u. a. die Westtangente Weinheim verlängert)

# Das DGM hat über der Unterführung
# nur einen ~30 m breiten Dammrücken; das Gütergleis 146721841 quert die Straße 1,5 m vor dem Ostportal (s 9,5, Portal s 8,0)
# und lag dort mit dem Schotterband über der offenen Zufahrt (DGM-Kerbe bis 151,1 statt 154,0 m). Bei den Ausnahme-Tunneln
# reicht die Bedeckung jetzt mindestens so weit, wie Gleise samt Schotter + GLEIS_RAND über dem Straßenquerschnitt liegen.
GLEIS_RAND = 1.0     # m über den Schotterfuß (rails.BALLAST_BOT) hinaus


def _unter_gleisen(xy, s, clear, cov, r):
    """Stationen, deren Querschnitt (Fahrbahn + SHOULDER) ein Gleisband berührt, zusätzlich bedeckt
    (nur im Damm: clear > 0, und nur anschließend an schon bedeckte Stationen)."""
    import pickle
    from config import DATA
    import rails as RL
    p = DATA / "osm" / "rail.pkl"
    if not cov.any() or not p.exists():
        return cov
    d = pickle.load(open(p, "rb"))
    d = d if isinstance(d, list) else d.get("rails", [])
    near = r["line"].buffer(r["w"] / 2 + SHOULDER + RL.BALLAST_BOT + GLEIS_RAND + 1.0)
    band = [shapely.LineString(np.asarray(w["xy"])[:, :2]) for w in d
            if not w.get("tunnel") and not w.get("bridge") and len(w["xy"]) > 1]
    band = [g.buffer(RL.BALLAST_BOT + GLEIS_RAND) for g in band if g.intersects(near)]
    if not band:
        return cov
    band = shapely.union_all(band)
    half = r["w"] / 2 + SHOULDER
    t = np.gradient(xy, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([-t[:, 1], t[:, 0]])
    seg = shapely.linestrings(np.stack([xy - n * half, xy + n * half], 1))
    hit = shapely.intersects(seg, band) & (clear > 0.0)
    out = cov.copy()
    i0, i1 = np.nonzero(cov)[0][[0, -1]]
    for i in range(i0 - 1, -1, -1):                    # nach vorn/hinten nur zusammenhängend erweitern
        if not hit[i]:
            break
        out[i] = True
    for i in range(i1 + 1, len(s)):
        if not hit[i]:
            break
        out[i] = True
    return out


def _under_buildings(xy, s, clear, cov, reach=12.0):
    """Steht ein
    LoD2-Haus über dem Einschnitt direkt vor der Röhre, beginnt die Bedeckung schon unter dem Haus (sonst offener Graben
    unter dem Haus, Blick nach oben ins Hausinnere). Nur Stationen im Einschnitt, höchstens `reach` m vor der Röhre."""
    if not cov.any():
        return cov
    sc = s[cov]
    cand = ~cov & (clear > -0.5) & (np.abs(s[:, None] - sc[None, :]).min(1) < reach)
    if not cand.any():
        return cov
    hb = _in_house(xy[cand, 0], xy[cand, 1])
    cov = cov.copy()
    cov[np.nonzero(cand)[0][hb]] = True
    return cov


def _in_house(x, y):
    """Punkt unter einem LoD2-Gebäude (ohne Verkehrsbauwerke 53001 – Brücken über dem Tunnelweg sind keine Häuser)."""
    import lod2
    out = np.zeros(len(x), bool)
    for e, n in {(int(a // 1000), int(c // 1000)) for a, c in zip(x, y)}:
        L = lod2.parse(e, n)
        if not len(L["roofs"]):
            continue
        f = L["func"].astype(str)
        ok = ~np.char.startswith(f[L["roof_bid"]], "53001")
        g = shapely.union_all([shapely.Polygon(t[:, :2]).buffer(0.05) for t in L["roofs"][ok]])
        m = (np.floor(x / 1000) == e) & (np.floor(y / 1000) == n)
        out[m] = shapely.contains_xy(g, x[m], y[m])
    return out


def adjust_building(ke, kn, b):
    """LoD2-Wände, die quer durch die
    Fahrbahn eines Tunnelwegs (Röhre oder offene Zufahrt) bis zum Boden reichen, bekommen eine Öffnung in Röhrenhöhe –
    die Hausfassade bleibt darüber als Sturz stehen (Haus sitzt auf dem Portal), Kollision folgt den Dreiecken."""
    if not _INFO or not len(b["walls"]):
        return b
    tb = shapely.box(ke * 1000 - 50, kn * 1000 - 50, ke * 1000 + 1050, kn * 1000 + 1050)
    cor = []
    for wid, d in _INFO.items():
        r = d["r"]
        if wid in ROOF_FIX or not r["line"].intersects(tb):        # Parkhaus-Wege: eigene Geometrie
            continue
        top = (H_RECT if any(is_low(wid, a, c) for a, c in d["runs"]) else H_WALL + H_ARCH) + 0.1
        cor.append((shapely.buffer(r["line"], r["w"] / 2 + SHOULDER + 0.2), r, top))
    if not cor:
        return b
    W = b["walls"]
    lo, hi = W[:, :, :2].min(1), W[:, :, :2].max(1)
    drop, add = [], []
    for poly, r, top in cor:
        x0, y0, x1, y1 = poly.bounds
        idx = np.nonzero((hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1))[0]
        for i in idx:
            if i in drop:
                continue
            tri = W[i]
            fn = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            if abs(fn[2]) > 0.1 * np.linalg.norm(fn):                # nur senkrechte Wände
                continue
            dvec = fn[:2][::-1] * [1, -1]
            dvec = dvec / max(np.linalg.norm(dvec), 1e-9)
            u = tri[:, :2] @ dvec
            o = tri[:, :2] - u[:, None] * dvec[None, :]
            base = o.mean(0)
            seg = shapely.LineString([base + dvec * (u.min() - 0.01), base + dvec * (u.max() + 0.01)])
            hit = seg.intersection(poly)
            if hit.is_empty:
                continue
            holes = []
            for g in shapely.get_parts(hit):
                c = np.array(g.coords)
                if len(c) < 2:
                    continue
                uc = c @ dvec
                zt = float(z_at(r, c[:, :2]).max()) + top
                holes.append(shapely.box(uc.min(), -1e4, uc.max(), zt))
            if not holes:
                continue
            q = shapely.Polygon(np.column_stack([u, tri[:, 2]]))
            hole = shapely.union_all(holes)
            if not q.is_valid or q.area < 1e-6 or not q.intersects(hole):
                continue
            drop.append(i)
            rest = q.difference(hole)
            for piece in shapely.get_parts(shapely.constrained_delaunay_triangles(rest)) if not rest.is_empty else []:
                if piece.area < 1e-6 or not rest.buffer(1e-6).contains(piece.centroid):
                    continue
                c = np.array(piece.exterior.coords)[:3]
                xy = base[None, :] + c[:, 0:1] * dvec[None, :]
                T3 = np.column_stack([xy, c[:, 1]])
                if np.cross(T3[1] - T3[0], T3[2] - T3[0]) @ fn < 0:
                    T3 = T3[::-1]
                add.append((T3, b["wall_bid"][i], b["wall_cl"][i] if "wall_cl" in b else False))
    if not drop:
        return b
    keep = np.ones(len(W), bool)
    keep[drop] = False
    b["walls"] = np.vstack([W[keep]] + ([np.array([a[0] for a in add])] if add else []))
    b["wall_bid"] = np.concatenate([b["wall_bid"][keep], np.array([a[1] for a in add], b["wall_bid"].dtype)])
    if "wall_cl" in b:
        b["wall_cl"] = np.concatenate([b["wall_cl"][keep], np.array([a[2] for a in add], bool)])
    print(f"  Tunnel: {len(drop)} Hauswand-Dreiecke über der Fahrbahn geöffnet", flush=True)
    return b


def _runs(s, cov):
    """bedeckte Stationsbereiche [(s0, s1)] mit Lückenschluss und Mindestlänge."""
    out = []
    i = 0
    while i < len(s):
        if cov[i]:
            j = i
            while j + 1 < len(s) and cov[j + 1]:
                j += 1
            out.append([s[i], s[j]])
            i = j + 1
        else:
            i += 1
    merged = []
    for a, c in out:
        if merged and a - merged[-1][1] < GAP_FILL:
            merged[-1][1] = c
        else:
            merged.append([a, c])
    return [(a, c) for a, c in merged if c - a >= MIN_RUN]


def cover_polygon(pad=0.0):
    """Fläche aller bedeckten Tunnelstücke (flache Enden = Portallinien)."""
    g = [shapely.buffer(R.TUNNEL_COVER[i], _INFO[i]["r"]["w"] / 2 + SHOULDER + pad, cap_style="flat")
         for i in R.TUNNEL_COVER]
    return shapely.union_all(g) if g else shapely.Polygon()


_ROOF_TREE = None


def roof_z(x, y):
    """Mindest-Geländehöhe über bedeckten Tunnelstücken (Röhrendach + Reserve) an Punkten."""
    global _ROOF_TREE
    if _ROOF_TREE is None:
        ids = list(R.TUNNEL_COVER)
        _ROOF_TREE = (shapely.STRtree([R.TUNNEL_COVER[i] for i in ids]), ids)
    tree, ids = _ROOF_TREE
    pts = shapely.points(np.column_stack([x, y]))
    j = tree.nearest(pts)
    out = np.full(len(pts), -1e9)
    for k in np.unique(j):
        sel = j == k
        r = _INFO[ids[k]]["r"]
        out[sel] = z_at(r, np.column_stack([np.asarray(x)[sel], np.asarray(y)[sel]])) + roof_of(ids[k])
    return out


def far_cap(x, y, grid):
    """Die Fernstufe der Blöcke
    (build.add_far_block, 25-m-Raster, nahe offener Straßen aufs Geländeminimum gedrückt) lief am Hang quer durch die
    Röhre (gemessen 0,2–5,5 m über der Fahrbahn auf 250–885 m) und ist ab 450 m zur Blockmitte sichtbar.
    -> (Maske im Korridor der bedeckten Stücke, Höchsthöhe dort = Tunnelfahrbahn − 1,5 m): Fernstufe liegt unter der Röhre."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.zeros(len(x), bool)
    cap = np.full(len(x), np.inf)
    if not R.TUNNEL_COVER:
        return m, cap
    pts = shapely.points(np.column_stack([x, y]))
    for wid, cov in R.TUNNEL_COVER.items():
        r = _INFO[wid]["r"]
        ok = shapely.distance(cov, pts) < r["w"] / 2 + SHOULDER + 1.5 * grid
        if ok.any():
            m |= ok
            cap[ok] = np.minimum(cap[ok], z_at(r, np.column_stack([x[ok], y[ok]])) - 1.5)
    return m, cap


def is_low(wid, a, c):
    """Bedecktes Stück [a, c] mit weniger Überdeckung als die Gewölbe-Röhre braucht -> Rechteckquerschnitt."""
    d = _INFO[wid]
    m = (d["s"] >= a) & (d["s"] <= c)
    if "zusatz" in d:
        m &= ~d["zusatz"]
    return bool(m.any() and np.percentile(d["clear"][m], 10) < CLEAR)


def roof_of(wid):
    if wid in ROOF_FIX:
        return ROOF_FIX[wid]
    d = _INFO[wid]
    return H_RECT + 0.4 if any(is_low(wid, a, c) for a, c in d["runs"]) else ROOF


def portal_zone():
    """Offene Zufahrten + Portalnähe: hier keine Gehwege anschließender Straßen."""
    g = []
    for i, d in _INFO.items():
        r = d["r"]
        line = r["line"]
        cov = R.TUNNEL_COVER.get(i)
        if cov is not None:
            line = line.difference(shapely.buffer(cov, 0.05))
            for part in cov.geoms:
                for pt in (part.coords[0], part.coords[-1]):
                    g.append(shapely.Point(pt).buffer(r["w"] / 2 + 8.0))
        if not line.is_empty:
            g.append(shapely.buffer(line, r["w"] / 2 + 0.6))
    return shapely.union_all(g) if g else shapely.Polygon()


def zone_polygon():
    """Portalbereiche + offene Zufahrten aller Tunnelnetze (Gelände bleibt dort auf DGM-Höhe)."""
    g = [cover_polygon(0.6)]
    for i, d in _INFO.items():
        r = d["r"]
        line = r["line"]
        if i in R.TUNNEL_COVER:
            line = line.difference(shapely.buffer(R.TUNNEL_COVER[i], 0.05))
        if not line.is_empty:
            g.append(shapely.buffer(line, r["w"] / 2 + 0.6))
    return shapely.union_all(g)


FLARE_WAYS = {29419860}   # nur hier (andere Portale bräuchten neu gebaute Blöcke, sonst passt die Fahrbahn nicht)
FLARE = 6.0               # m: Länge der Aufweitung von der Röhrenbreite auf die Fahrbahnbreite


def _flare_extra(wid):
    """Je Station des Wegs zusätzlicher Halbbreiten-Zuschlag (0..SHOULDER) im offenen Stück vor einem Portal.
    Die Stützmauer des offenen
    Stücks stand an der Fahrbahnkante, 0,9 m innerhalb der Röhrenwand -> stumpfe Kante quer zur Fahrt. Jetzt läuft die
    Mauer über FLARE m schräg von der Röhrenwand auf die Fahrbahnkante, die Fahrbahn wird bis an sie verbreitert."""
    d = _INFO[wid]
    s = d["s"]
    ex = np.zeros(len(s))
    if wid not in FLARE_WAYS:
        return ex
    for a, c in d["runs"]:
        for end, sgn in ((a, -1), (c, 1)):
            room = end if sgn < 0 else s[-1] - end
            if room < 0.5:
                continue
            # immer über FLARE m
            # auslaufen – ist das offene Stück kürzer (Einfahrt: 2 m bis 35010600), setzt portal_flares() den Rest
            # entlang der Fortsetzung an; vorher lief der Keil auf 2 m aus und Gelände füllte Bankett/Portalmund
            u = (s - end) * sgn                      # Abstand vom Portal ins offene Stück
            m = (u >= -0.01) & (u <= FLARE)
            ex[m] = np.maximum(ex[m], SHOULDER * (1 - np.clip(u[m], 0, FLARE) / FLARE))
    return ex


def portal_flares():
    """Fahrbahnfläche der Aufweitungen (Polygon) – build.py vereinigt sie mit der Fahrbahn."""
    g = []
    for wid in FLARE_WAYS:
        if wid not in _INFO:
            continue
        d = _INFO[wid]
        ex = _flare_extra(wid)
        if not ex.any():
            continue
        _, nrm = _frames(d["xy"], d["z"])
        hw = d["r"]["w"] / 2 + ex
        k = np.nonzero(ex > 0)[0]
        for grp in np.split(k, np.nonzero(np.diff(k) > 1)[0] + 1):
            if len(grp) < 1:
                continue
            i0, i1 = max(grp[0] - 1, 0), min(grp[-1] + 1, len(ex) - 1)
            idx = np.arange(i0, i1 + 1)
            L = d["xy"][idx] + nrm[idx] * hw[idx, None]
            Rr = d["xy"][idx] - nrm[idx] * hw[idx, None]
            poly = shapely.Polygon(np.vstack([L, Rr[::-1]]))
            if poly.is_valid and poly.area > 0.1:
                g.append(poly)
        # Keil über das Wegende hinaus verlängern (Tangente), bis der Zuschlag 0 ist
        _tt, _ = _frames(d["xy"], d["z"])
        for i, sgn in ((0, -1.0), (len(ex) - 1, 1.0)):
            if ex[i] <= 0.01:
                continue
            rest = ex[i] / SHOULDER * FLARE
            u = np.linspace(0.0, rest, max(int(rest / 0.5), 2) + 1)
            c = d["xy"][i] + _tt[i] * sgn * u[:, None]
            h = d["r"]["w"] / 2 + ex[i] * (1 - u / rest)
            L = c + nrm[i] * h[:, None]
            Rr = c - nrm[i] * h[:, None]
            poly = shapely.Polygon(np.vstack([L, Rr[::-1]]))
            if poly.is_valid and poly.area > 0.1:
                g.append(poly)
    return shapely.union_all(g) if g else shapely.Polygon()


def retaining_walls(r):
    """Stützmauern entlang der offenen Zufahrt, wo das Gelände den Fahrbahnrand überragt -> [(V, T)]."""
    d = _INFO[r["id"]]
    s, xy, z = d["s"], d["xy"], d["z"]
    open_ = np.ones(len(s), bool)
    for a, c in d["runs"]:
        open_ &= ~((s > a - 0.5) & (s < c + 0.5))
    _, nrm = _frames(xy, z)
    hw = r["w"] / 2 + _flare_extra(r["id"])[:, None]     # Aufweitung am Portal (FLARE_WAYS)
    out = []
    for side in (-1, 1):
        edge = xy + nrm * side * hw
        probe = xy + nrm * side * (hw + 0.4)
        g = sample(probe[:, 0], probe[:, 1])
        need = open_ & (g - z > CUT_MIN)
        i = 0
        while i < len(s):
            if not need[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(s) and need[j + 1]:
                j += 1
            a, c = max(i - 1, 0), min(j + 1, len(s) - 1)
            if c > a:
                bot = np.column_stack([edge[a:c + 1], z[a:c + 1] - 0.4])
                top = np.column_stack([edge[a:c + 1], np.maximum(g[a:c + 1] + 0.3, z[a:c + 1] + 0.5)])
                V, T = _strip(bot, top)
                out.append((V, np.vstack([T, T[:, ::-1]])))
            i = j + 1
    return out


def z_at(r, pts):
    """Fahrbahnhöhe eines Tunnelwegs an Punkten (Projektion aufs eigene Profil)."""
    xy, z = R.road_profile(r)
    st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    s = shapely.line_locate_point(r["line"], shapely.points(np.asarray(pts)[:, :2]))
    return np.interp(s, st, z)


# ---------------------------------------------------------------- Geometrie
def _section(w, kind="arch"):
    """Querschnitt (Abstand von Achse, Höhe) einer Röhre, Reihenfolge links unten -> rechts unten."""
    half = w / 2 + SHOULDER
    if kind == "rect":
        return half, [(-half, 0.0), (-half, H_RECT), (half, H_RECT), (half, 0.0)]
    arch = [(-half * np.cos(t), H_WALL + H_ARCH * np.sin(t)) for t in np.linspace(0, np.pi, 9)]
    return half, [(-half, 0.0), (-half, H_WALL)] + arch[1:-1] + [(half, H_WALL), (half, 0.0)]


def _frames(xy, z):
    t = np.gradient(xy, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.column_stack([-t[:, 1], t[:, 0]])            # links
    return t, nrm


def _strip(P0, P1):
    """Quads zwischen zwei Punktreihen (n×3) -> Dreiecke; Orientierung wird später geprüft."""
    n = len(P0)
    V = np.vstack([P0, P1])
    T = []
    for i in range(n - 1):
        T += [(i, i + 1, n + i + 1), (i, n + i + 1, n + i)]
    return V, np.array(T)


def tube(r, a, c, to_ac, kind="arch", walkway=False):
    """Röhrengeometrie für Weg r zwischen Stationen a..c -> dict(material -> (V, T, UV, inward))."""
    info = _INFO[r["id"]]
    s_all, xy_all, z_all = info["s"], info["xy"], info["z"]
    ss = np.arange(max(0.0, a - 0.6), min(s_all[-1], c + 0.6), 2.0)
    ss = np.append(ss, min(s_all[-1], c + 0.6))
    xy = np.column_stack([np.interp(ss, s_all, xy_all[:, 0]), np.interp(ss, s_all, xy_all[:, 1])])
    z = np.interp(ss, s_all, z_all)
    _, nrm = _frames(xy, z)
    half, sec = _section(r["w"], kind)
    rings = np.stack([np.column_stack([xy[:, 0] + nrm[:, 0] * o, xy[:, 1] + nrm[:, 1] * o, z + h])
                      for o, h in sec], 1)                  # (n, k, 3) UTM
    out = defaultdict(list)
    # Fahrbahn
    L, Rt = rings[:, 0], rings[:, -1]
    out["deck"].append((L, Rt, ss, half * 2))
    # Wände + Decke: Segmente des Querschnitts
    for k in range(len(sec) - 1):
        kind = "wall" if (k == 0 or k == len(sec) - 2) else "ceiling"
        out[kind].append((rings[:, k], rings[:, k + 1], ss, None))
    if walkway:                                            # erhöhte Notgehwege (Bordstein + Gehfläche)
        bw, bh = WALKWAY
        for side in (-1, 1):
            o_in, o_out = side * (half - bw), side * half
            def ring(o, h):
                return np.column_stack([xy[:, 0] + nrm[:, 0] * o, xy[:, 1] + nrm[:, 1] * o, z + h])
            out["kerb"].append((ring(o_in, 0.0), ring(o_in, bh), ss, None))       # Bordsteinkante
            out["kerbtop"].append((ring(o_in, bh), ring(o_out, bh), ss, None))   # Gehfläche
    # Leuchtenband: kurze helle Felder in der Deckenmitte
    lights = []
    crown = sec[len(sec) // 2]
    for s0 in np.arange(ss[0] + 3, ss[-1] - 3, LIGHT_EVERY):
        p = np.array([np.interp(s0, ss, xy[:, 0]), np.interp(s0, ss, xy[:, 1])])
        q = np.array([np.interp(s0 + 1.2, ss, xy[:, 0]), np.interp(s0 + 1.2, ss, xy[:, 1])])
        n0 = np.array([np.interp(s0, ss, nrm[:, 0]), np.interp(s0, ss, nrm[:, 1])])
        zz = np.interp(s0, ss, z) + crown[1] - 0.06
        quad = [np.r_[p + n0 * 0.35, zz], np.r_[q + n0 * 0.35, zz], np.r_[q - n0 * 0.35, zz],
                np.r_[p - n0 * 0.35, zz]]
        lights.append(quad)
    return out, lights, (xy, z, nrm, half, sec, ss)


def _other_z(o, pt):
    """Fahrbahnhöhe eines anderen Wegs am nächsten Punkt zu pt."""
    s = o["line"].project(shapely.Point(pt))
    if o["id"] in _INFO:
        d = _INFO[o["id"]]
        return float(np.interp(s, d["s"], d["z"]))
    xy, zz = R.road_profile(o)
    st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    return float(np.interp(s, st, zz))


def _wing_limits(r, c, n0, z0, half, wing):
    """Portalflügel enden vor
    anderen Fahrbahnen gleicher Höhe. Bei getrennten Richtungsfahrbahnen (B 535 Schwetzingen, ~10 m Achsabstand)
    liegen die Portale versetzt – der 4-m-Flügel der einen Röhre stand quer auf der Nachbarfahrbahn bzw. in deren
    Röhre. Ausgenommen: r selbst und Wege durch die Portalmitte (eigene Fortsetzung). -> [links, rechts]"""
    lim = [wing, wing]
    P = shapely.Point(c)
    for o in _ROADS:
        if o["id"] == r["id"] or o["hw"] in SKIP_HW or o["hw"] in ("steps", "pedestrian", "bridleway"):
            continue
        dP = o["line"].distance(P)
        if dP < 1.0 or dP > wing + o["w"] / 2 + SHOULDER:
            continue
        cor = o["line"].buffer(o["w"] / 2 + SHOULDER - 0.2)
        for k, side in enumerate((-1.0, 1.0)):
            for off in np.arange(half, lim[k] + 1e-6, 0.1):
                q = c + n0 * side * off
                if cor.contains(shapely.Point(q)):
                    # auch bis 4,5 m tiefer – der Flügel reicht bis z0 - 1 hinunter und hing sonst in die
                    # untere Röhre (FEA 29419860 unter dem Schlossberg-Portal, genau 3,0 m Versatz)
                    if -4.5 < _other_z(o, q) - z0 < 3.0:
                        lim[k] = max(half, off - 0.05)
                    break
    return lim


def _wing_stufe(r, c, n0, z0, half, lim, top):
    """höher liegende Straßen neben dem Portal (Rampe B 36, Zollhofstraße Ludwigshafen): der Flügel
    reicht dort nur bis knapp unter deren Fahrbahn statt als Wand darüber hinaus. -> je Seite (Abstand, Höhe) oder None"""
    out = [None, None]
    P = shapely.Point(c)
    for o in _ROADS:
        if o["id"] == r["id"] or o["tunnel"] or o["bridge"] or o["hw"] in SKIP_HW or o["hw"] in ("steps", "pedestrian", "bridleway"):
            continue
        if not 1.0 <= o["line"].distance(P) <= max(lim) + o["w"] / 2 + SHOULDER:
            continue
        cor = o["line"].buffer(o["w"] / 2 + SHOULDER)
        for k, side in enumerate((-1.0, 1.0)):
            for off in np.arange(half, lim[k] + 1e-6, 0.1):
                q = c + n0 * side * off
                if cor.contains(shapely.Point(q)):
                    h = _other_z(o, q) - z0
                    if 3.0 <= h < top + 0.1:
                        a = max(half, off - 0.05)
                        out[k] = (a, h - 0.15) if out[k] is None else (min(a, out[k][0]), min(h - 0.15, out[k][1]))
                    break
    return out


def _stoss(enden, i):
    """Setzt am Ende i eine andere
    Röhre den Tunnel fort (OSM teilt den Tunnel in mehrere Wege)? Dann (halbe Breite, Scheitelhöhe) des Nachbarn, sonst None."""
    xy, z, nrm, half, sec, at_start = enden[i][:6]
    k = 0 if at_start else -1
    p, t = np.asarray(xy[k], float), (xy[0] - xy[1] if at_start else xy[-1] - xy[-2])      # t zeigt aus der Röhre heraus
    best = None
    for j, e in enumerate(enden):
        if j == i:
            continue
        xy2, z2, _, half2, sec2, as2 = e[:6]
        k2 = 0 if as2 else -1
        if np.hypot(*(np.asarray(xy2[k2], float) - p)) > 1.0 or abs(z2[k2] - z[k]) > 1.0:
            continue
        t2 = xy2[0] - xy2[1] if as2 else xy2[-1] - xy2[-2]
        if float(np.dot(t, t2)) < 0:                       # Nachbar kommt von der anderen Seite
            h2 = max(h for _, h in sec2)
            best = (half2, h2) if best is None else (max(best[0], half2), max(best[1], h2))
    return best


def portal(xy, z, nrm, half, sec, at_start, to_ac, r=None, stoss=None):
    """Portalwand mit Öffnung (beidseitig sichtbar) am Anfang/Ende eines bedeckten Stücks.
    stoss: Ende liegt mitten im Tunnel -> nur ein Kragen bis knapp über den Scheitel, keine Wand ins Freie."""
    i = 0 if at_start else -1
    c, n0, z0 = xy[i], nrm[i], z[i]
    terr = float(np.nanmax(sample(np.array([c[0] + n0[0] * o for o in (-half, 0, half)]),
                                  np.array([c[1] + n0[1] * o for o in (-half, 0, half)]))))
    top = max(z0 + H_WALL + H_ARCH + 1.5, terr + 1.0) - z0
    wing = half + 4.0
    wl, wr = _wing_limits(r, c, n0, z0, half, wing) if r is not None else (wing, wing)
    stl, st_r = _wing_stufe(r, c, n0, z0, half, (wl, wr), top) if r is not None and stoss is None else (None, None)
    if stoss is not None:
        top = max([h for _, h in sec] + [stoss[1]]) + 0.15
        wl = wr = max(half, stoss[0])
    pts = lambda o, h: np.r_[c + n0 * o, z0 + h]           # noqa: E731
    V, T = [], []

    def quad(a, b, cc, d):
        k = len(V)
        V.extend([a, b, cc, d])
        T.extend([(k, k + 1, k + 2), (k, k + 2, k + 3), (k + 2, k + 1, k), (k + 3, k + 2, k)])
    if wl > half + 0.05:
        a, h = stl or (wl, top)
        if a > half + 0.01:
            quad(pts(-a, -1.0), pts(-half, -1.0), pts(-half, top), pts(-a, top))
        if wl > a + 0.01:
            quad(pts(-wl, -1.0), pts(-a, -1.0), pts(-a, h), pts(-wl, h))
    if wr > half + 0.05:
        a, h = st_r or (wr, top)
        if a > half + 0.01:
            quad(pts(half, -1.0), pts(a, -1.0), pts(a, top), pts(half, top))
        if wr > a + 0.01:
            quad(pts(a, -1.0), pts(wr, -1.0), pts(wr, h), pts(a, h))
    inner = sec[1:-1]                                      # Wandoberkanten + Bogen
    for (o1, h1), (o2, h2) in zip(inner[:-1], inner[1:]):
        quad(pts(o1, h1), pts(o2, h2), pts(o2, top), pts(o1, top))
    return np.array(V), np.array(T)


def _brick_dds():
    """Klinkertextur aus der übernommenen Ziegeltextur (falls vorhanden), sonst flach."""
    from pathlib import Path
    from PIL import Image
    import textures
    from dds import dds_bc1
    p = Path(__file__).resolve().parent.parent / "data" / "import_assets" / "brick_dark.png"
    if not p.exists():
        return textures.flat_dds((120, 78, 60))
    im = np.asarray(Image.open(p).convert("RGB").resize((512, 512)), np.float32)
    return dds_bc1(Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)))


def _ribs_dds():
    """Rippendecke: dunkle Betonbalken quer zur Fahrtrichtung."""
    from PIL import Image
    from dds import dds_bc1
    S = 256
    img = np.full((S, S, 3), (78, 80, 82), np.float32)
    band = ((np.arange(S) // 32) % 2 == 0)
    img[band] *= 0.55
    img += np.random.default_rng(5).normal(0, 4, (S, S, 1))
    return dds_bc1(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)))


def _transition(xy, z, nrm, sec_arch, i):
    """Abschlussplatte am Übergang Rechteck -> Gewölbe (Fläche zwischen Rechteckdecke und Bogen)."""
    c, n0, z0 = xy[i], nrm[i], z[i]
    pts = lambda o, h: np.r_[c + n0 * o, z0 + h]           # noqa: E731
    V, T = [], []
    arch = sec_arch[1:-1]
    for (o1, h1), (o2, h2) in zip(arch[:-1], arch[1:]):
        k = len(V)
        V += [pts(o1, max(h1, H_RECT)), pts(o2, max(h2, H_RECT)), pts(o2, H_RECT), pts(o1, H_RECT)]
        T += [(k, k + 1, k + 2), (k, k + 2, k + 3), (k + 2, k + 1, k), (k + 3, k + 2, k)]
    return np.array(V), np.array(T)


def build(out_path=None):
    import textures
    from config import BUILD
    from kn5 import KN5
    from build import to_ac, common_materials
    k = KN5("tunnels")
    common_materials(k)
    mats = {
        "tunnel_wall": ((214, 214, 206), 0.18, 0.55, 0.25),
        "tunnel_wall_beige": ((206, 194, 160), 0.16, 0.55, 0.15),
        "tunnel_ceiling": ((70, 72, 74), 0.12, 0.45, 0.0),
        "tunnel_portal": ((150, 148, 140), 0.40, 0.45, 0.0),
        "tunnel_light": ((255, 246, 225), 0.30, 0.30, 0.0),
        "tunnel_light_sodium": ((255, 190, 110), 0.30, 0.30, 0.0),
    }
    for name, (col, amb, dif, spec) in mats.items():
        k.add_texture(f"{name}.dds", textures.flat_dds(col))
        k.add_material(name, "ksPerPixel", {"ksAmbient": amb, "ksDiffuse": dif, "ksSpecular": spec,
                                            "ksSpecularEXP": 30.0, "ksEmissive": (0.0, 0.0, 0.0),
                                            "ksAlphaRef": 0.0}, {"txDiffuse": f"{name}.dds"})
    imp = Path(__file__).resolve().parent.parent / "data" / "import_assets" / "de2"
    for name, src, amb, spec in (("tunnel_wall", "tunnel_tile", 0.2, 0.45), ("tunnel_portal", "tunnel_concrete", 0.4, 0.05)):
        if (imp / f"{src}.dds").exists():                   # Texturen aus dem DrivEarth-Export (überschreibt flach)
            k.textures = [t for t in k.textures if t[0] != f"{name}.dds"]
            k._tex_names.discard(f"{name}.dds")
            k.add_texture(f"{name}.dds", (imp / f"{src}.dds").read_bytes())
            k.add_texture(f"{name}_nm.dds", (imp / f"{src}_nm.dds").read_bytes())
            i = k._mat_index[name]
            k.materials[i].update(shader="ksPerPixelNM", textures={"txDiffuse": f"{name}.dds", "txNormal": f"{name}_nm.dds"},
                                  props={"ksAmbient": amb, "ksDiffuse": 0.45, "ksSpecular": spec, "ksSpecularEXP": 40.0,
                                         "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0})
    for name, data in (("tunnel_wall_brick", _brick_dds()), ("tunnel_ceiling_ribs", _ribs_dds())):
        k.add_texture(f"{name}.dds", data)
        k.add_material(name, "ksPerPixel", {"ksAmbient": 0.16, "ksDiffuse": 0.5, "ksSpecular": 0.05,
                                            "ksSpecularEXP": 20.0, "ksEmissive": (0.0, 0.0, 0.0),
                                            "ksAlphaRef": 0.0}, {"txDiffuse": f"{name}.dds"})
    n_tubes, n_lights, length = 0, 0, 0.0
    enden = []                                                     # Portale erst nach allen Röhren (Stöße)
    for net in NETS:
        for r, a, c in net["runs"]:
            st = dict(STYLE_DEFAULT, **STYLES.get(r["id"], {}))
            pieces = [(a, c, "arch", st["wall"], st["ceiling"])]
            if is_low(r["id"], a, c):                              # flache Stadttunnel
                pieces = [(a, c, "rect", st.get("rect_wall", st["wall"]), st.get("rect_ceiling", st["ceiling"]))]
            elif st.get("rect_until") and c - a > st["rect_until"] + 20:
                m = a + st["rect_until"]
                pieces = [(a, m, "rect", st["rect_wall"], st["rect_ceiling"]),
                          (m, c, "arch", st["wall"], st["ceiling"])]
            length += c - a
            gid = f"{r['id']}"
            geo_first = geo_last = None
            for pi, (pa, pc, kind_sec, wall_mat, ceil_mat) in enumerate(pieces):
                parts, lights, (xy, z, nrm, half, sec, ss) = tube(r, pa, pc, to_ac, kind_sec, st["walkway"])
                if pi == 0:
                    geo_first = (xy, z, nrm, half, sec)
                geo_last = (xy, z, nrm, half, sec)
                if pi == 1:                                   # Übergang Rechteck -> Gewölbe
                    V, T = _transition(xy, z, nrm, sec, 0)
                    Pa = to_ac(V[:, 0], V[:, 1], V[:, 2])
                    k.add_mesh(f"tunnel_transition_{gid}", Pa, T, wall_mat, lod_out=LOD_OUT, cast_shadows=True,
                               group="tunnel_transition")
                for kind, lst in parts.items():
                    for P0, P1, s, width in lst:
                        V, T = _strip(P0, P1)
                        Pa = to_ac(V[:, 0], V[:, 1], V[:, 2])
                        cen = Pa[T].mean(1)
                        fn = np.cross(Pa[T[:, 1]] - Pa[T[:, 0]], Pa[T[:, 2]] - Pa[T[:, 0]])
                        axis = to_ac(np.interp(s, ss, xy[:, 0]), np.interp(s, ss, xy[:, 1]),
                                     np.interp(s, ss, z) + 2.5)
                        ax = np.vstack([axis, axis])[T].mean(1)
                        if kind in ("deck", "kerbtop"):
                            flip = fn[:, 1] < 0
                        else:
                            flip = ((ax - cen) * fn).sum(1) < 0
                        T = np.where(flip[:, None], T[:, ::-1], T)
                        zs = np.interp(s, ss, z)
                        if kind == "deck":
                            u = np.r_[np.zeros(len(P0)), np.full(len(P1), width)] / 5.0
                            v = np.r_[s, s] / 5.0
                            k.add_mesh(f"1ROAD_tunnel_{gid}", Pa, T, "road",
                                       uv=np.column_stack([u, v]).astype(np.float32),
                                       lod_out=LOD_OUT, cast_shadows=False, group="1ROAD_tunnel")
                        elif kind in ("kerb", "kerbtop"):
                            uv = np.column_stack([np.r_[s, s] / 2.0, np.r_[np.zeros(len(s)), np.ones(len(s))]])
                            k.add_mesh(f"1ROAD_tunnelwalk_{gid}", Pa, T, "concrete", uv=uv.astype(np.float32),
                                       lod_out=LOD_OUT, cast_shadows=False, group="1ROAD_tunnelwalk")
                        elif kind == "wall":
                            uv = np.column_stack([np.r_[s, s] / 2.0, (V[:, 2] - np.r_[zs, zs]) / 2.0])
                            k.add_mesh(f"1WALL_tunnel_{gid}", Pa, T, wall_mat, uv=uv.astype(np.float32),
                                       lod_out=LOD_OUT, cast_shadows=True, group="1WALL_tunnel")
                        else:
                            uv = np.column_stack([np.r_[np.zeros(len(s)), np.ones(len(s))], np.r_[s, s] / 4.0])
                            k.add_mesh(f"tunnel_ceiling_{gid}", Pa, T, ceil_mat, uv=uv.astype(np.float32),
                                       lod_out=LOD_OUT, cast_shadows=True, group="tunnel_ceiling")
                if lights:
                    Q = np.array(lights).reshape(-1, 3)
                    Pa = to_ac(Q[:, 0], Q[:, 1], Q[:, 2])
                    T = (np.arange(len(lights))[:, None, None] * 4
                         + np.array([[0, 2, 1], [0, 3, 2]])[None]).reshape(-1, 3)
                    fn = np.cross(Pa[T[:, 1]] - Pa[T[:, 0]], Pa[T[:, 2]] - Pa[T[:, 0]])
                    T = np.where((fn[:, 1] > 0)[:, None], T[:, ::-1], T)   # nach unten leuchten
                    k.add_mesh(f"tunnel_light_{gid}", Pa, T, st["light"], lod_out=LOD_OUT, cast_shadows=False,
                               group="tunnel_light")
                    n_lights += len(lights)
            enden += [(*geo_first, True, gid, r), (*geo_last, False, gid, r)]
            n_tubes += 1
    for i, (xy, z, nrm, half, sec, at_start, gid, r) in enumerate(enden):
        stoss = _stoss(enden, i)
        if stoss is not None:
            print(f"Stoß im Tunnel {gid} {'Anfang' if at_start else 'Ende'}: keine Portalwand "
                  f"(E{xy[0 if at_start else -1][0]:.0f} N{xy[0 if at_start else -1][1]:.0f})")
        V, T = portal(xy, z, nrm, half, sec, at_start, to_ac, r, stoss)
        Pa = to_ac(V[:, 0], V[:, 1], V[:, 2])
        uv = ((V[:, :2] - V[0, :2]).sum(1, keepdims=True) * [0.25, 0] + V[:, 2:3] * [0, 0.25])
        k.add_mesh(f"1WALL_portal_{gid}_{int(at_start)}", Pa, T, "tunnel_portal",
                   uv=uv.astype(np.float32), lod_out=2500.0, cast_shadows=True, group="1WALL_portal")
    n_walls = 0
    for net in NETS:
        for r in net["ways"]:
            if r["id"] not in _INFO:
                continue
            for V, T in retaining_walls(r):
                Pa = to_ac(V[:, 0], V[:, 1], V[:, 2])
                uv = np.column_stack([np.r_[np.arange(len(V) // 2), np.arange(len(V) // 2)] * 0.5,
                                      V[:, 2] * 0.25]).astype(np.float32)
                k.add_mesh(f"1WALL_cut_{r['id']}", Pa, T, "tunnel_portal", uv=uv, lod_out=LOD_OUT,
                           cast_shadows=True, group="1WALL_cut")
                n_walls += 1
    out = out_path or (BUILD / "tunnels.kn5")
    k.write(out)
    msg = f"{n_tubes} bedeckte Tunnelstücke, {length:.0f} m Röhre, {n_lights} Leuchten, {n_walls} Stützmauern -> {out}"
    print(msg)
    return msg


def ext_config():
    return """
[LIGHT_SERIES_...]
; Abschnitt MUSS auf _... oder eine Zahl enden, sonst liest CSP ihn nicht
ACTIVE = 1
DESCRIPTION = Tunnelbeleuchtung (tunnels.py), immer an
MATERIALS = tunnel_light
OFFSET = 0, -0.1, 0
DIRECTION = 0, -1, 0
SPOT = 160
SPOT_SHARPNESS = 0.2
RANGE = 16
RANGE_GRADIENT_OFFSET = 0.2
CLUSTER_THRESHOLD = 15
FADE_AT = 220
FADE_SMOOTH = 30
COLOR = 1, 0.92, 0.80, 6

[MATERIAL_ADJUSTMENT_...]
; Abschnitt MUSS auf _... oder eine Zahl enden, sonst liest CSP ihn nicht
ACTIVE = 1
DESCRIPTION = Tunnelleuchten leuchten immer
MATERIALS = tunnel_light
KEY_0 = ksEmissive
VALUE_0 = 255, 240, 215, 0.08

[LIGHT_SERIES_...]
; Abschnitt MUSS auf _... oder eine Zahl enden, sonst liest CSP ihn nicht
ACTIVE = 1
DESCRIPTION = Natriumdampf-Tunnellicht (Schlossbergtunnel), immer an
MATERIALS = tunnel_light_sodium
OFFSET = 0, -0.1, 0
DIRECTION = 0, -1, 0
SPOT = 160
SPOT_SHARPNESS = 0.2
RANGE = 16
RANGE_GRADIENT_OFFSET = 0.2
CLUSTER_THRESHOLD = 15
FADE_AT = 220
FADE_SMOOTH = 30
COLOR = 1, 0.62, 0.28, 6

[MATERIAL_ADJUSTMENT_...]
; Abschnitt MUSS auf _... oder eine Zahl enden, sonst liest CSP ihn nicht
ACTIVE = 1
DESCRIPTION = Natriumdampfleuchten leuchten immer
MATERIALS = tunnel_light_sodium
KEY_0 = ksEmissive
VALUE_0 = 255, 170, 80, 0.08
"""


if __name__ == "__main__":
    import bridges
    import chains
    roads = R.load_roads()
    bridges.init_ground_ends(roads)
    chains.build(roads, use_cache=True)
    init(roads)
    for net in NETS:
        names = sorted({r["name"] or r.get("ref") or r["hw"] for r in net["ways"]})
        cov = sum(c - a for _, a, c in net["runs"])
        print(f"{net['length']:6.0f} m, bedeckt {cov:6.0f} m  {', '.join(names)[:60]}")
    build()
