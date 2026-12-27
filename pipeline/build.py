"""Erzeugt Gelände + Straßen als KN5 pro 2x2-km-Block.

Aufruf:
  python build.py test            # 3x3 km Handschuhsheim/Neuenheim
  python build.py all             # ganzes Gebiet
  python build.py 477 5474        # ein 2-km-Block (linke untere Ecke)
"""
import sys
import time

import numpy as np
import shapely
import triangle as tr
from PIL import Image
from rasterio import features
from rasterio import transform as rtf
from scipy import ndimage
from shapely.geometry import box
from shapely.strtree import STRtree

from config import BUILD, E_MAX, E_MIN, N_MAX, N_MIN, ORIGIN_E, ORIGIN_N, tile_exists, tiles_2km
from dds import dds_bc1
import geo  # noqa: E402
from geo import Field, dop_tile
from kn5 import KN5, vertex_normals
from roads import bridge_heights, densify, ground_polygon, load_roads, make_road_z, ribbon
import bridges
import chains
import facades
import lod2
import markings
import rails
import runde_style   # Rennbelag + Curbs der großen Runde
import textures
import tiefburg
import tunnels
from roads import load_ortslage  # noqa: F401  (Ortslage wird in main geladen)

BASE_H = 100.0          # AC-y = NHN-Höhe - BASE_H
PAD = 60
CORE_TILES = {(ke, kn) for ke in range(474, 481) for kn in range(5471, 5478)}
FAR_SWITCH = 1000.0     # m: Detail-Gelände/-Straße bis hier, danach Fernstufe
FAR_GRID = 25.0
FAR_OUT = 100000.0
# Die Fernstufe aller 333 Blöcke lag mit je 12.800 Dreiecken
# ständig im Bild (4,3 Mio. Dreiecke). Ab FAR2_IN zur Blockmitte übernimmt ein 100-m-Raster (800 Dreiecke + Schürze).
FAR2_IN = 5000.0
FAR2_STEP = 4               # jeder 4. Rasterpunkt der Fernstufe (25 m -> 100 m)
FAR2_SKIRT = 40.0           # m: Schürze am Rand, verdeckt Spalten zum feineren Nachbarblock
WATER_LOD_OUT = 6000.0      # vorher ohne Grenze
BRIDGE_DECK_LOD_OUT = 3000.0  # Brückenfahrbahn (Brückenkörper: 2000 m); Physik ist davon unabhängig
ROAD_UV = 5.0           # m pro Asphalt-Texturwiederholung


def to_ac(x, y, z):
    return np.stack([x - ORIGIN_E, z - BASE_H, -(y - ORIGIN_N)], 1).astype(np.float32)


def polys(g):
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]


def pslg(lines):
    key = {}
    verts, segs = [], []
    geoms = getattr(lines, "geoms", [lines])
    for ls in geoms:
        if ls.geom_type not in ("LineString", "LinearRing"):
            continue
        prev = None
        for x, y in ls.coords:
            k = (round(x * 1000), round(y * 1000))
            if k not in key:
                key[k] = len(verts)
                verts.append((x, y))
            i = key[k]
            if prev is not None and prev != i:
                segs.append((prev, i))
            prev = i
    segs = np.unique(np.sort(np.array(segs), axis=1), axis=0)
    return np.array(verts), segs


def make_linework(edges):
    """Unterteilen (3 m), verknoten, Ecken in nahe Kanten einrasten, erneut verknoten."""
    lines = shapely.set_precision(shapely.union_all([shapely.segmentize(e, 3.0) for e in edges]), 0.01)
    for _ in range(2):
        lines = shapely.snap(lines, lines, 0.02)
        lines = shapely.union_all(lines)
    return lines


def triangulate_robust(lv, segs, pts, regions):
    """Triangle mit Fallbacks bei degenerierter Eingabe."""
    from scipy.spatial import cKDTree

    def run(v, s, p, opts):
        return tr.triangulate(dict(vertices=np.vstack([v, p]) if len(p) else v,
                                   segments=s, regions=regions), opts)
    try:
        return run(lv, segs, pts, "pq15YYAa")
    except RuntimeError:
        pass
    # Ecken < 2 cm zusammenführen, Füllpunkte < 0,6 m an Kanten entfernen
    key = np.round(lv / 0.02).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    v2 = lv[first]
    s2 = inv.ravel()[segs]
    s2 = s2[s2[:, 0] != s2[:, 1]]
    s2 = np.unique(np.sort(s2, axis=1), axis=0)
    a, b = v2[s2[:, 0]], v2[s2[:, 1]]
    samples = np.vstack([a + (b - a) * f for f in np.linspace(0, 1, 7)])
    d, _ = cKDTree(samples).query(pts) if len(pts) else (np.zeros(0), None)
    p2 = pts[d > 0.6] if len(pts) else pts
    for opts in ("pq15YYAa", "pYYAa", "pq10Aa", "pAa"):
        try:
            return run(v2, s2, p2, opts)
        except RuntimeError:
            continue
    return run(v2, s2, np.zeros((0, 2)), "pAa")


def submesh(V, T, sel):
    tri = T[sel]
    used = np.unique(tri)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    return used, remap[tri]


def terrain_points(e0, n0, ground, mask):
    g = ground.a[PAD:PAD + 1000, PAD:PAD + 1000]
    dist = ndimage.distance_transform_edt(~mask) if mask.any() else np.full(mask.shape, 1e9)
    relief = np.abs(ndimage.gaussian_filter(g, 1.5) - ndimage.gaussian_filter(g, 6))
    pts = []
    for s, rmax, dmax in ((16, None, None), (8, 0.3, 30), (4, 0.6, 9)):
        c = np.arange(s // 2, 1000, s)
        cc, rr = np.meshgrid(c, c)
        if rmax is None:
            sel = np.ones(cc.shape, bool)
        else:
            rel = ndimage.maximum_filter(relief, s)[rr, cc]
            sel = (rel > rmax) | (dist[rr, cc] < dmax)
        sel &= dist[rr, cc] > 1.2
        sel &= (cc > 1) & (cc < 998) & (rr > 1) & (rr < 998)
        pts.append(np.stack([e0 + cc[sel] + 0.0, n0 + 1000 - rr[sel] + 0.0], 1))
    return np.vstack(pts)


REFINE_ROAD, REFINE_SIDE = 7.0, 6.0      # m²: Belag-/Gehwegdreiecke darüber werden nachverdichtet (Soll 4,0 / 3,0)
REFINE_NEAR = 20.0                       # m: nur im Umkreis von Stützmauer-Streifen


def _refine_points(V, T, R, S, zone):
    """Zusatzpunkte (Raster ~1,8 m, 0,5 m Abstand zum Dreiecksrand) in zu großen Fahrbahn- und Gehwegdreiecken, die
    die Zone (Umkreis der Mauerstreifen) berühren."""
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = 0.5 * np.abs((B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (B[:, 1] - A[:, 1]))
    cand = np.where(area > min(REFINE_ROAD, REFINE_SIDE))[0]
    if not len(cand):
        return np.zeros((0, 2))
    cen = (A[cand] + B[cand] + C[cand]) / 3
    in_r = shapely.contains_xy(R, cen[:, 0], cen[:, 1]) if not R.is_empty else np.zeros(len(cand), bool)
    in_s = shapely.contains_xy(S, cen[:, 0], cen[:, 1]) if not S.is_empty else np.zeros(len(cand), bool)
    big = cand[(in_r & (area[cand] > REFINE_ROAD)) | (in_s & ~in_r & (area[cand] > REFINE_SIDE))]
    if len(big):
        tri = shapely.polygons(np.stack([V[T[big, 0]], V[T[big, 1]], V[T[big, 2]]], 1))
        big = big[shapely.intersects(tri, zone)]
    out = []
    for i in big:
        a, b, c = V[T[i, 0]], V[T[i, 1]], V[T[i, 2]]
        lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
        gx, gy = np.meshgrid(np.arange(lo[0] + 0.9, hi[0], 1.8), np.arange(lo[1] + 0.9, hi[1], 1.8))
        p = np.column_stack([gx.ravel(), gy.ravel()])
        if not len(p):
            p = ((a + b + c) / 3)[None, :]
        ok = np.ones(len(p), bool)
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):           # Abstand zu jeder Kante >= 0,5 m, auf der Innenseite
            e = v - u
            n = np.array([-e[1], e[0]]) / max(np.linalg.norm(e), 1e-9)
            if (w - u) @ n < 0:
                n = -n
            ok &= (p - u) @ n >= 0.5
        if not ok.any():
            p, ok = ((a + b + c) / 3)[None, :], np.ones(1, bool)
        out.append(p[ok])
    return np.vstack(out) if out else np.zeros((0, 2))


REFINE_DEV = 0.08        # m: so weit darf die Ebene eines Fahrbahndreiecks innen von road_z abweichen (breit)
REFINE_DEV_STEP = 1.5    # m: Abstand der Prüf-/Zusatzpunkte
REFINE_DEV_MAX = 0.6     # m: größere Abweichungen = zwei Höhenebenen (Brückenende, Hang) -> nicht anfassen
REFINE_DEV_SPAN = 1.5    # m: Dreiecke mit mehr Höhenunterschied zwischen den Ecken auslassen


REFINE_DEV_HW = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
                 "secondary_link", "tertiary", "tertiary_link"}


def _refine_zone(cand, R):
    """Fahrbahnen der klassifizierten Straßen (ohne Brücken/Tunnel) innerhalb des Belags – nur dort wird nachverdichtet
    (Wohn-/Wirtschaftswege am Hang: dort weicht schon das geglättete Profil vom Gelände ab, Gaisbergweg 2.12.)."""
    g = [r["line"].buffer(r["w"] / 2, cap_style="flat") for r in cand
         if r["hw"] in REFINE_DEV_HW and not r["bridge"] and not r.get("tunnel")]
    if not g or R.is_empty:
        return shapely.Polygon()
    z = shapely.union_all(g).intersection(R)
    shapely.prepare(z)
    return z


def _refine_dev(V, T, R, road_z):
    """Fahrbahndreiecke sind
    höchstens 4 m² groß, aber oft lange Splitter quer über die ganze Straße. Bekommt ein Randpunkt eine andere Höhe
    (befestigte Fläche außerhalb der Profilreichweite -> Gelände, +0,35 m), kippt die ganze Spur. Geprüft wird je
    Dreieck die Linie von der Ecke gegenüber der kürzesten Seite zu deren Mitte; wo die Ebene dort mehr als REFINE_DEV
    von road_z abweicht, kommt ein Zusatzpunkt hin."""
    if R.is_empty or not len(T):
        return np.zeros((0, 2))
    cen = V[T].mean(1)
    road = shapely.contains_xy(R, cen[:, 0], cen[:, 1])
    if not road.any():
        return np.zeros((0, 2))
    Tr = T[road]
    zV = np.asarray(road_z(V[:, 0], V[:, 1]), float)
    P = V[Tr]                                                  # (n,3,2)
    Z = zV[Tr]
    el = np.stack([np.linalg.norm(P[:, 1] - P[:, 2], axis=1), np.linalg.norm(P[:, 2] - P[:, 0], axis=1),
                   np.linalg.norm(P[:, 0] - P[:, 1], axis=1)], 1)        # Seite gegenüber Ecke 0/1/2
    k = np.argmin(el, 1)
    i = np.arange(len(Tr))
    apex, zapex = P[i, k], Z[i, k]
    o1, o2 = (k + 1) % 3, (k + 2) % 3
    mid = (P[i, o1] + P[i, o2]) / 2
    zmid = (Z[i, o1] + Z[i, o2]) / 2
    L = np.linalg.norm(mid - apex, axis=1)
    n = np.maximum(1, np.floor(L / REFINE_DEV_STEP)).astype(int)
    keep = (L > 1.0) & (np.ptp(Z, axis=1) <= REFINE_DEV_SPAN)    # kleine und Ebenen übergreifende Dreiecke nicht
    rep = np.repeat(np.flatnonzero(keep), n[keep])
    if not len(rep):
        return np.zeros((0, 2))
    kk = np.concatenate([np.arange(m) for m in n[keep]])
    t = (kk + 0.5) / n[rep]
    q = apex[rep] + t[:, None] * (mid[rep] - apex[rep])
    # Ebene je Dreieck (z = a*x + b*y + c) – auch für Prüfpunkte 1 m neben dem Zusatzpunkt
    tri = rep
    Pa, Pb, Pc = P[tri, 0], P[tri, 1], P[tri, 2]
    Za, Zb, Zc = Z[tri, 0], Z[tri, 1], Z[tri, 2]
    det = (Pb[:, 0] - Pa[:, 0]) * (Pc[:, 1] - Pa[:, 1]) - (Pc[:, 0] - Pa[:, 0]) * (Pb[:, 1] - Pa[:, 1])
    det = np.where(np.abs(det) < 1e-9, 1e-9, det)
    ga = ((Zb - Za) * (Pc[:, 1] - Pa[:, 1]) - (Zc - Za) * (Pb[:, 1] - Pa[:, 1])) / det
    gb = ((Zc - Za) * (Pb[:, 0] - Pa[:, 0]) - (Zb - Za) * (Pc[:, 0] - Pa[:, 0])) / det
    # 2.12. (Gegenprüfung): road_z ist auf steilen Straßen leicht treppig und hat schmale Dellen an Einmündungen; ein
    # Zusatzpunkt übernähme sie (25 neue Stufen 7–10 cm). Daher nur BREITE Abweichungen: am Punkt und 1 m daneben in
    # allen vier Richtungen > REFINE_DEV mit gleichem Vorzeichen.
    devs = []
    for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        xx, yy = q[:, 0] + dx, q[:, 1] + dy
        zpl = Za + ga * (xx - Pa[:, 0]) + gb * (yy - Pa[:, 1])
        devs.append(np.asarray(road_z(xx, yy), float) - zpl)
    devs = np.stack(devs, 1)
    lo, hi = devs.min(1), devs.max(1)
    breit = ((lo > REFINE_DEV) | (hi < -REFINE_DEV)) & (np.abs(devs[:, 0]) <= REFINE_DEV_MAX)
    q = q[breit]
    q = q[shapely.contains_xy(R, q[:, 0], q[:, 1])] if len(q) else q
    if not len(q):
        return np.zeros((0, 2))
    _, u = np.unique(np.round(q / 0.3).astype(np.int64), axis=0, return_index=True)
    return q[np.sort(u)]


def build_tile(ke, kn, roads, tree, k):
    e0, n0 = ke * 1000, kn * 1000
    tb = box(e0, n0, e0 + 1000, n0 + 1000)
    cand = [roads[i] for i in tree.query(tb.buffer(40))]
    ground = Field(e0 - PAD, n0 - PAD, e0 + 1000 + PAD, n0 + 1000 + PAD, smooth=1.2)   # glatter befahrbar
    roadf = Field(e0 - PAD, n0 - PAD, e0 + 1000 + PAD, n0 + 1000 + PAD, smooth=1.5)
    road_z = make_road_z(cand, roadf)      # geglättete Längsprofile der Straßen
    from underpass_surface import lower_road, pavement_edges
    road_z = lower_road(cand, road_z)
    import underpass_auto                      # derselbe Fix für alle gemessenen Unterführungen
    road_z = underpass_auto.lower_road(cand, road_z)
    road_z = underpass_auto.keep_road(cand, road_z)     # Fahrbahn neben Tiefgaragenrampe bleibt auf ihrem Profil

    Rfull = ground_polygon(cand)
    tcov = _tunnel_cover()
    if not tcov.is_empty and tcov.intersects(tb.buffer(PAD)):
        tc = tunnels.R.TUNNEL_COVER
        Rfull = shapely.union_all([ground_polygon([r for r in cand if r['id'] not in tc]),
                                   ground_polygon([r for r in cand if r['id'] in tc]).difference(tcov)])
    ex = _paved_extra_for(tb.buffer(PAD))  # befestigte Zusatzflächen (Parkplätze, Zufahrten, Tankstellen)
    if MUENDUNG_ECKEN_AN:                  # Gehwegnasen an der Mündung Waldweg -> Mühltalstraße
        _me = _muendung_ecken(roads, tree, tb.buffer(PAD))
        if not _me.is_empty:
            ex = _me if ex is None else shapely.union_all([ex, _me])
    fl = tunnels.portal_flares()           # Fahrbahn-Aufweitung an Portalen (tunnels.FLARE_WAYS)
    if not fl.is_empty and fl.intersects(tb.buffer(PAD)):
        fl = fl.intersection(tb.buffer(PAD))
        if not tcov.is_empty:              # nicht ins Röhreninnere (dort lieferte road_z die Dachhöhe -> Betonschräge)
            fl = fl.difference(tcov)
        fl = shapely.set_precision(fl, 0.01)
        ex = fl if ex is None else shapely.union_all([ex, fl])
    if ex is not None:
        import stuetzmauern                # Platz für von Hand gesetzte Stützmauern (Gaisberg West)
        ko = stuetzmauern.keepout()
        if not ko.is_empty and ko.intersects(ex):
            ex = shapely.set_precision(ex.difference(ko), 0.01)
        try:
            Rfull = Rfull.union(shapely.set_precision(ex, 0.01))
        except shapely.errors.GEOSException:
            print(f"  befestigte Flächen in Kachel {ke}_{kn} ausgelassen (Geometriefehler)", flush=True)
    R = shapely.set_precision(_clean(Rfull.intersection(tb), 2.0), 0.01)
    S = _clean(sidewalk_polygon(cand, tb, Rfull), 1.0)
    S = _clean(shapely.set_precision(S, 0.01).difference(R), 1.0) if not S.is_empty else S
    S = shapely.set_precision(S, 0.01) if not S.is_empty else S
    pz = _portal_zone()
    if not S.is_empty and not pz.is_empty and pz.intersects(tb.buffer(PAD)):
        S = _clean(shapely.set_precision(S.difference(pz), 0.01), 1.0)   # keine Gehwege in Tunnelportale
    R, S = _haeuser_frei(ke, kn, R, S)       # kein Gehweg unter Häusern, Engstellen an Hausecken
    ISL = shapely.Polygon()
    if not S.is_empty and not R.is_empty:
        Rb, edge = R.buffer(0.2), tb.boundary.buffer(0.05)
        isl = []
        for q in polys(S):
            if q.area > ISLAND_MAX_AREA:
                continue
            inner = q.boundary.difference(edge)
            if inner.length > 1.0 and inner.intersection(Rb).length / inner.length > 0.85:
                isl.append(q)
        if isl:
            ISL = shapely.union_all(isl)
    paved0 = shapely.union_all([g for g in (R, S) if not g.is_empty]) if not (R.is_empty and S.is_empty) else R
    try:                                   # Feld-/Waldwege: Schotter (1DIRT) und Asphalt (grade1)
        TG, TA = _track_polys(tb, paved0)
        occ = (shapely.union_all([g for g in (paved0, TG, TA) if not g.is_empty])
               if not (TG.is_empty and TA.is_empty) else paved0)
        tb.difference(occ)                 # Probe: Folgeoperationen müssen funktionieren
    except shapely.errors.GEOSException as ex_t:
        print(f"  Wege in Kachel {ke}_{kn} ausgelassen (Geometriefehler: {str(ex_t)[:60]})", flush=True)
        TG = TA = shapely.Polygon()
        occ = paved0
    import stuetzmauern                    # Stützmauern (OSM) als Geländekante, Streifen = Mauer
    try:
        WS, wall_runs = stuetzmauern.strips(tb, occ)
    except shapely.errors.GEOSException as ex_w:
        print(f"  Stützmauern in Kachel {ke}_{kn} ausgelassen (Geometriefehler: {str(ex_w)[:60]})", flush=True)
        WS, wall_runs = shapely.Polygon(), []
    edges = [tb.boundary] + [g.boundary for g in (R, S, TG, TA, WS) if not g.is_empty]
    edges.extend(pavement_edges(cand, tb))
    edges.extend(underpass_auto.pavement_edges(cand, tb))
    if not tcov.is_empty and tcov.intersects(tb):
        edges.append(shapely.set_precision(tcov.intersection(tb), 0.01).boundary)   # Röhrenränder im Gelände
    import schleuse_guttenbach                  # Kammern der Schleuse Guttenbach als Bruchkanten
    edges.extend(schleuse_guttenbach.kanten(tb))
    import schleusen                            # übrige Neckar-Schleusenkammern
    edges.extend(schleusen.kanten(tb))
    lv, segs = pslg(make_linework(edges))

    tf = rtf.from_origin(e0, n0 + 1000, 1, 1)
    paved = shapely.union_all([g for g in (R, S) if not g.is_empty]) if not (R.is_empty and S.is_empty) else R
    mask = (features.rasterize([R], out_shape=(1000, 1000), transform=tf).astype(bool)
            if not R.is_empty else np.zeros((1000, 1000), bool))
    pm_g = [g for g in (occ, WS) if not g.is_empty]      # Geländepunkte halten Abstand von Belag und Mauerstreifen
    pmask = (features.rasterize(pm_g, out_shape=(1000, 1000), transform=tf).astype(bool) if pm_g else mask)
    pts = terrain_points(e0, n0, ground, pmask)
    import hhr_trasse                           # dichteres Raster auf der alten Hockenheim-Trasse
    _hp = hhr_trasse.points(e0, n0, pmask)
    _cp = hhr_trasse.cap_points(e0, n0, pmask)  # auch an den Gabelungen im GP-Gelände (Deckel, hhr_trasse.cap)
    if len(_hp) or len(_cp):
        _hp = np.unique(np.vstack([_hp, _cp]), axis=0)
        pts = np.vstack([pts, _hp])

    regions = [[p.representative_point().x, p.representative_point().y, 1, 4.0] for p in polys(R)]
    regions += [[p.representative_point().x, p.representative_point().y, 2, 3.0] for p in polys(S)]
    regions += [[p.representative_point().x, p.representative_point().y, 3, 5.0] for g in (TG, TA) for p in polys(g)]
    regions += [[p.representative_point().x, p.representative_point().y, 6, 3.0] for p in polys(WS)]
    paved_g = occ.buffer(0.3) if not occ.is_empty else occ
    for p in polys(tb.difference(occ)):
        rp = p.representative_point()
        if p.area > 20 and (paved_g.is_empty or not paved_g.contains(rp)):
            regions.append([rp.x, rp.y, 0, 800.0])
    t = triangulate_robust(lv, segs, pts, np.array(regions))
    V, T = t["vertices"], t["triangles"]
    # Die Höchstfläche je Dreieck hängt an den Regionsmarken;
    # leckt eine Region (zwei fast deckungsgleiche Mauerstreifen am Belagrand), entstehen im Belag Dreiecke von 50–80 m²,
    # die vom Fahrbahnrand bis zur Kaikante spannen – die Fahrbahn hängt dazwischen durch. Zu große Belag-Dreiecke
    # bekommen Zusatzpunkte, dann wird neu trianguliert.
    # Nur im Umkreis der Mauerstreifen: große Belag-Dreiecke gibt es auch anderswo schon länger (z. B. Platz in der
    # Altstadt E478130 N5472930); dort würde das Nachverdichten die Fläche bis 1,9 m verändern – ungeprüft, bleibt.
    for _ in range(2 if not WS.is_empty else 0):
        extra = _refine_points(V, T, R, S, WS.buffer(REFINE_NEAR))
        if not len(extra):
            break
        pts = np.vstack([pts, extra]) if len(pts) else extra
        t = triangulate_robust(lv, segs, pts, np.array(regions))
        V, T = t["vertices"], t["triangles"]
    n_dev = 0
    RZ = _refine_zone(cand, R)
    for _ in range(3):                         # Nachverdichten, wo die Fahrbahnebene von road_z abweicht
        extra = _refine_dev(V, T, RZ, road_z)
        if not len(extra):
            break
        n_dev += len(extra)
        pts = np.vstack([pts, extra]) if len(pts) else extra
        t = triangulate_robust(lv, segs, pts, np.array(regions))
        V, T = t["vertices"], t["triangles"]
    # Zuordnung robust über Dreiecksschwerpunkt (Regionen-Fluten kann durch Haarspalten lecken)
    cen = V[T].mean(1)
    attr = np.zeros(len(T), int)
    if not TG.is_empty:
        attr[shapely.contains_xy(TG, cen[:, 0], cen[:, 1])] = 3
    if not TA.is_empty:
        attr[shapely.contains_xy(TA, cen[:, 0], cen[:, 1])] = 4
    if not WS.is_empty:
        attr[shapely.contains_xy(WS, cen[:, 0], cen[:, 1])] = 6   # Stützmauer-Streifen
    if not S.is_empty:
        attr[shapely.contains_xy(S, cen[:, 0], cen[:, 1])] = 2
    if not ISL.is_empty:
        attr[(attr == 2) & shapely.contains_xy(ISL, cen[:, 0], cen[:, 1])] = 5
    if not R.is_empty:
        attr[shapely.contains_xy(R, cen[:, 0], cen[:, 1])] = 1

    # Höhen: Fahrbahn aus geglättetem DGM, Gelände aus DGM; Gehweg-Innenkante = Fahrbahn + Bordstein
    zg = ground(V[:, 0], V[:, 1])
    zr = road_z(V[:, 0], V[:, 1])
    in_road = np.zeros(len(V), bool)
    in_road[T[attr == 1].ravel()] = True
    in_side = np.zeros(len(V), bool)
    in_side[T[attr == 2].ravel()] = True
    in_trk = np.zeros(len(V), bool)
    in_trk[T[(attr >= 3) & (attr != 6)].ravel()] = True
    import rampen                               # Zusatzflächen höchstens 12 % vom Fahrbahnrand (rampen.py)
    n_ramp = 0
    if rampen.ACTIVE and in_road.any():
        exw = _paved_extra_for(tb.buffer(PAD + 150))
        if exw is not None:
            fs = Field(e0 - PAD - 200, n0 - PAD - 200, e0 + 1000 + PAD + 200, n0 + 1000 + PAD + 200, smooth=rampen.SMOOTH)
            fr = Field(e0 - PAD - 200, n0 - PAD - 200, e0 + 1000 + PAD + 200, n0 + 1000 + PAD + 200, smooth=1.5)
            from roads import road_profile
            ter_only = ~(in_road | in_side | in_trk)
            zr, zg, n_ramp = rampen.apply(V[:, :2], zr, zg, in_road, ter_only, exw, roads, tree, fs, fr, road_profile)
    if in_trk.any():
        trackf = Field(e0 - PAD, n0 - PAD, e0 + 1000 + PAD, n0 + 1000 + PAD, smooth=TRACK_SMOOTH)
        zg = np.where(in_trk, trackf(V[:, 0], V[:, 1]), zg)
    z = np.where(in_road, zr, zg)                         # Gelände + Fahrbahn teilen Kanten
    import median_flat                          # Mittelstreifen aller Autobahnen/Schnellstraßen glätten
    import sinsheim_median                      # nur noch ohne median_flat.LINEAR (Schalter ACTIVE)
    if sinsheim_median.ACTIVE and ke in (488, 489) and kn == 5455:
        z = sinsheim_median.limit_peaks(V, z, ~(in_road | in_side | in_trk))
    z = median_flat.apply(V[:, :2], z, zr, cand, ~(in_road | in_side | in_trk),
                          road_z=road_z if median_flat.LINEAR else None)
    import flat_areas                           # eben befestigte Flächen (Skatepark Ernst-Walz-Brücke)
    z, zr = flat_areas.apply(V[:, :2], z, zr)
    import kaimauer                             # Kaikante Neckarlauer Eberbach auf Kaihöhe
    z, zr = kaimauer.apply(V[:, :2], z, zr)
    import hhr_trasse                           # alte Hockenheim-Waldschleife eben (hockenheim_alt.py)
    z, zr = hhr_trasse.apply(V[:, :2], z, zr)
    z, zr = hhr_trasse.cap(V[:, :2], z, zr)     # Gelände nie über der alten Ring-Fahrbahn
    import rallye                               # Rallye-Strecken – Querschnitt eben, Längsprofil geglättet (rallye.py)
    z = rallye.apply(V[:, :2], z, in_trk, in_road)
    wall_u = None
    if wall_runs and (attr == 6).any():         # Mauerfuß auf die untere, Mauerkrone auf die obere Ebene
        z, wall_u, wall_rf = stuetzmauern.heights(V, T, attr, z, ~(in_road | in_side | in_trk), wall_runs,
                                                  side=(in_side | in_trk) & ~in_road, road=in_road)
        zr = np.where(wall_rf, z, zr)            # Bord und Gehweg-Innenkante folgen dem angehobenen Fahrbahnrand
    z_side = np.where(in_road, zr + CURB_H, np.maximum(zg, zr + CURB_H * 0.5))
    in_ter = np.zeros(len(V), bool)
    in_ter[T[(attr == 0) | (attr >= 3)].ravel()] = True
    z_side = np.where(in_ter & ~in_road, z, z_side)       # Außenkante an Gelände/Weg anschließen
    # Am Hang lief der Gehweg von der
    # Bordkante (Fahrbahn + CURB_H) direkt auf Geländehöhe – eine Rampe von bis zu 0,3 m auf 0,6 m, an der Autos
    # abhoben. Jetzt liegt der ganze Gehweg auf Fahrbahn + CURB_H, das Gelände schließt an der Außenkante auf dieser Höhe
    # an und steigt/fällt erst dahinter. Nur bis SIDEWALK_FLAT_MAX Unterschied; Stützmauer-Streifen bleiben unberührt.
    side_only = in_side & ~in_road
    z_old, z_side_old = z.copy(), z_side.copy()
    in_wall = np.zeros(len(V), bool)
    in_wall[T[attr == 6].ravel()] = True
    z_flat = zr + CURB_H
    if side_only.any() and not R.is_empty:     # Bezug: nächster Punkt der Bordkante (road_z kann in Kehren springen)
        ii = np.nonzero(side_only)[0]
        kp = shapely.get_coordinates(shapely.get_point(shapely.shortest_line(R.boundary, shapely.points(V[ii, :2])), 0))
        z_flat[ii] = road_z(kp[:, 0], kp[:, 1]) + CURB_H
        far_k = np.hypot(kp[:, 0] - V[ii, 0], kp[:, 1] - V[ii, 1]) > SIDEWALK_FLAT_W   # Plätze: nur der Randstreifen
        side_only = side_only.copy()
        side_only[ii[far_k]] = False
    flat = side_only & ~in_wall & (np.abs(np.where(in_ter, z, zg) - z_flat) <= SIDEWALK_FLAT_MAX)
    for _fe, _fn, _fr, _fmax, _fz in SIDEWALK_FLAT_STELLEN:     # Bachweg-Südostecke
        flat |= (side_only & ~in_wall & (np.hypot(V[:, 0] - _fe, V[:, 1] - _fn) < _fr) & (z_flat <= _fz) &
                 (np.abs(np.where(in_ter, z, zg) - z_flat) <= _fmax))
    z_side = np.where(flat, z_flat, z_side)
    edge = flat & in_ter
    if edge.any():
        # Gelände hinter dem Gehweg über SIDEWALK_BLEND m an die neue Außenkante anblenden (sonst sitzt die Stufe nur
        # einen halben Meter weiter hinten)
        from scipy.spatial import cKDTree
        shift = np.zeros(len(V))
        shift[edge] = z_flat[edge] - z[edge]
        ter = in_ter & ~in_side & ~in_road & ~in_wall
        if ter.any():
            ti = np.nonzero(ter)[0]
            d, j = cKDTree(V[edge, :2]).query(V[ti, :2], distance_upper_bound=SIDEWALK_BLEND)
            ok = np.isfinite(d)
            w = np.clip(1.0 - d[ok] / SIDEWALK_BLEND, 0.0, 1.0)
            z[ti[ok]] += shift[np.nonzero(edge)[0][j[ok]]] * w * w * (3 - 2 * w)
        z = np.where(edge, z_flat, z)
    dz_sw = np.where(in_side, z_side - z_side_old, z - z_old)
    kante = _gehweg_kante_hoch(ke, kn, V, T, attr, cand, road_z, z_side)   # GEHWEG_KANTE_STELLEN (Bachweg-Brücke)
    if kante is not None:
        _nur_hi = np.zeros(len(V), bool)
        _nur_hi[T[kante[0]].ravel()] = True
        _nur_hi[T[(attr == 2) & ~kante[0]].ravel()] = False
        dz_sw = np.where(_nur_hi & np.isfinite(kante[1]), kante[1] - z_side_old, dz_sw)
    _save_sidewalk_dz(ke, kn, V, T, attr, dz_sw)
    z, n_deck_ter = _terrain_below_decks(V, z, in_ter & ~in_road & ~in_side, cand)
    import neckar_pegel                         # Flussbett unter den festen Neckar-Pegel (bett_absenken)
    _frei = in_ter & ~in_road & ~in_side & ~in_trk & ~in_wall
    if _frei.any():
        _fi = np.nonzero(_frei)[0]
        _br = [(r["line"], r["w"]) for r in cand if r["bridge"]]
        if RAILCTX:
            _br += [(o["line"], 4.5) for o in (RAILCTX["rails"][i] for i in RAILCTX["rail_tree"].query(tb.buffer(PAD)))
                    if o["bridge"]]
        _zb, n_bett = neckar_pegel.bett_absenken(V[_fi, 0], V[_fi, 1], z[_fi], _br)
        if n_bett:
            z = z.copy()
            z[_fi] = _zb
        _zb, n_kammer = schleuse_guttenbach.sohle(V[_fi, 0], V[_fi, 1], z[_fi])   # Kammersohle
        if n_kammer:
            z = z.copy()
            z[_fi] = _zb
            n_bett += n_kammer
        _zb, n_kammer = schleusen.sohle(V[_fi, 0], V[_fi, 1], z[_fi])   # übrige Kammern
        if n_kammer:
            z = z.copy()
            z[_fi] = _zb
            n_bett += n_kammer
    kante_w = (_gehweg_kante_wand(ke, kn, V, T, attr, kante[0], kante[1], z, z_side, in_road)
               if kante is not None else None)
    P = to_ac(V[:, 0], V[:, 1], z)
    P_side = to_ac(V[:, 0], V[:, 1], z_side)
    N = vertex_normals(P, T)
    P_ter, N_ter = P, N
    tzone = _tunnel_zone()
    n_gk = 0
    if not tzone.is_empty and tzone.intersects(tb.buffer(PAD)):
        # Portale + Einschnitte: Gelände bleibt auf DGM-Höhe, Lücke schließen Portal/Stützmauern (tunnels.py)
        near = shapely.contains_xy(tzone, V[:, 0], V[:, 1]) & in_road & (zg - z > tunnels.CUT_MIN)
        zt = np.where(near, zg, z)
        # auch die Fahrbahn-Endpunkte auf der Portallinie (nur fürs Gelände) – sonst hing vom Fahrbahnende
        # eine schräge Geländehaut ins Röhreninnere (Gaisberg West: „Textur … steht in den Tunnel rein“)
        inc = (shapely.contains_xy(tcov.buffer(0.3), V[:, 0], V[:, 1]) &
               (~in_road | shapely.contains_xy(tcov.buffer(0.05), V[:, 0], V[:, 1]))) if not tcov.is_empty else np.zeros(len(V), bool)
        if inc.any():                     # Gelände nie unter das Röhrendach
            zt[inc] = np.maximum(zt[inc], tunnels.roof_z(V[inc, 0], V[inc, 1]))
        gk = _gleis_krone(tb, roadf)      # Gelände unter den Gleisen über Ausnahme-Röhren (L 527)
        if gk is not None and gk[1]:
            cz = shapely.contains_xy(gk[0], V[:, 0], V[:, 1]) & ~in_road
            if cz.any() and not R.is_empty:
                ci = np.nonzero(cz)[0]
                cz[ci[shapely.distance(R, shapely.points(V[ci, :2])) <= GLEIS_FAHRBAHN_ABSTAND]] = False
            if cz.any():
                ci = np.nonzero(cz)[0]
                kz, kd = _gleis_krone_z(gk, V[ci, 0], V[ci, 1])
                ziel = kz - 0.45 - np.maximum(kd - rails.BALLAST_BOT, 0.0)
                ok = np.isfinite(ziel) & (ziel > zt[ci])
                zt[ci[ok]] = ziel[ok]
                n_gk = int(ok.sum())
                inc = inc | cz
        if near.any() or inc.any():
            P_ter = to_ac(V[:, 0], V[:, 1], zt)
            N_ter = vertex_normals(P_ter, T)

    # Luftbild-Textur
    img = _dop_image(ke, kn)
    # in freigegebenen Pilotkacheln Grünflächen am Straßenrand detaillieren.
    if (ke, kn) in {(479, 5472), (480, 5472), (479, 5473), (480, 5473)}:
        from roadside_grass import apply as roadside_grass
        img = roadside_grass(img, ke, kn, cand)
    tex = f"dop_{ke}_{kn}.dds"
    k.add_texture(tex, dds_bc1(img) if img is not None else textures.flat_dds((96, 110, 80)))
    mat = f"terrain_{ke}_{kn}"
    k.add_material(mat, "ksPerPixel",
                   {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.0, "ksSpecularEXP": 1.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                   {"txDiffuse": tex})

    uv_t = np.stack([(V[:, 0] - e0) / 1000, (n0 + 1000 - V[:, 1]) / 1000], 1).astype(np.float32)
    # UV kachellokal (absolute UTM-Werte -> float32-Zittern); 5 m teilt 1000 m -> nahtlos
    uv_r = ((V - [e0, n0]) / ROAD_UV).astype(np.float32)
    stats = {"verdichtet": n_dev} if n_dev else {}
    if n_ramp:
        stats["rampen"] = n_ramp
    if n_deck_ter:
        stats["gelaende_unter_deck"] = n_deck_ter
    if _frei.any() and n_bett:
        stats["flussbett"] = n_bett
    if n_gk:
        stats["gleis_damm"] = n_gk
    blk = k.root_name
    # Steile Fahrbahndreiecke (Kante zwischen Höhenebenen, z. B. Rampe neben Autobahndamm) -> Stützwand statt Asphaltschanze
    fy = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    fy = np.abs(fy[:, 1]) / np.maximum(np.linalg.norm(fy, axis=1), 1e-9)
    steep = (attr == 1) & (fy < STEEP_NY)
    if steep.any():
        used, tri = submesh(V, T, steep)
        Pw = P[used]
        uvw = np.column_stack([(V[used, 0] - e0 + V[used, 1] - n0) / 3.0, Pw[:, 1] / 3.0]).astype(np.float32)
        k.add_mesh(f"1WALL_level_{ke}_{kn}", Pw, np.vstack([tri, tri[:, ::-1]]), "concrete", uv=uvw,
                   lod_out=FAR_SWITCH, cast_shadows=True, group=f"1WALL_level_{blk}")
        stats["stuetzwand"] = int(steep.sum())
    uv_g = ((V - [e0, n0]) / 2.5).astype(np.float32)       # 2,5 m teilt 1000 m -> nahtlos
    # Fahrbahn der großen Runde -> dunkler Rennbelag (eigenes Mesh, Physik bleibt ROAD)
    on_rk = np.zeros(len(T), bool)
    sel_r = (attr == 1) & ~steep
    if sel_r.any():
        on_rk[sel_r] = runde_style.poly_mask(V[T[sel_r]].mean(1)[:, :2])
    if on_rk.any():
        stats["runde_belag"] = int(on_rk.sum())
    for name, sel, uv, m, grp in ((f"1GRASS_{ke}_{kn}", attr == 0, uv_t, mat, None),
                                  (f"1ROAD_{ke}_{kn}", sel_r & ~on_rk, uv_r, "road", f"1ROAD_{blk}"),
                                  (f"1ROAD_{ke}_{kn}_rk", on_rk, uv_r, "road_rk", f"1ROAD_{blk}_rk"),
                                  (f"1DIRT_{ke}_{kn}", attr == 3, uv_g, "track_gravel", f"1DIRT_{blk}"),
                                  (f"1ROAD_trk_{ke}_{kn}", attr == 4, uv_r, "road", f"1ROAD_trk_{blk}")):
        if sel.any():
            used, tri = submesh(V, T, sel)
            PP, NN = (P, N) if name.startswith(f"1ROAD_{ke}") else (P_ter, N_ter)
            k.add_mesh(name, PP[used], tri, m, normals=NN[used], uv=uv[used], lod_out=FAR_SWITCH,
                       cast_shadows=False, group=grp)
            if "DIRT" in name or "_trk_" in name:
                stats["wege"] = stats.get("wege", 0) + len(tri)
            elif name.endswith("_rk"):
                pass
            else:
                stats[name[:6]] = len(tri)
    if wall_u is not None:                                # Stützmauern: der steile Streifen ist die Mauer (fest)
        tw = T[attr == 6]
        Pw = P_ter[tw].reshape(-1, 3)
        uvw = np.column_stack([wall_u[tw].ravel() / 2.0, -Pw[:, 1] / 2.0]).astype(np.float32)
        if not getattr(k, "_mauer_mat", False):
            stuetzmauern.add_material(k)
            k._mauer_mat = True
        k.add_mesh(f"1WALL_mauer_{ke}_{kn}", Pw, np.arange(len(Pw)).reshape(-1, 3), stuetzmauern.MATERIAL,
                   normals=_flat_normals(Pw), uv=uvw, lod_out=FAR_SWITCH, cast_shadows=True, group=f"1WALL_mauer_{blk}")
        stats["mauern"] = len(tw)
    if (attr == 5).any():                                 # Verkehrsinseln: flach gewölbt, überfahrbar
        used, tri = submesh(V, T, attr == 5)
        P_isl = to_ac(V[:, 0], V[:, 1], np.where(in_road, zr, zr + ISLAND_H))
        uv_i = ((V - [e0, n0]) / SIDEWALK_UV).astype(np.float32)
        k.add_mesh(f"1ROAD_isl_{ke}_{kn}", P_isl[used], tri, "island", normals=vertex_normals(P_isl[used], tri),
                   uv=uv_i[used], lod_out=900.0, cast_shadows=False, group=f"1ROAD_isl_{blk}")
        stats["inseln"] = len(tri)
    if (attr == 2).any():
        sel_sw = (attr == 2) if kante is None else (attr == 2) & ~kante[0]
        tief = _gehweg_kante_tief(T, attr, kante[0], kante[2], z_side, in_road, kante[3]) if kante is not None else None
        if tief is not None:
            sel_sw = sel_sw & ~tief[0]
        uv_s = ((V - [e0, n0]) / SIDEWALK_UV).astype(np.float32)
        used, tri = submesh(V, T, sel_sw)
        if len(tri):
            k.add_mesh(f"1ROAD_sw_{ke}_{kn}", P_side[used], tri, "sidewalk",
                       normals=vertex_normals(P_side[used], tri), uv=uv_s[used], lod_out=900.0,
                       cast_shadows=False, group=f"1ROAD_sw_{blk}")
        if kante is not None and kante[0].any():           # obere Gehwegteile (eigene Eckpunkte) + Wand
            used_h, tri_h = submesh(V, T, kante[0])
            P_hi = to_ac(V[used_h, 0], V[used_h, 1], kante[1][used_h])
            k.add_mesh(f"1ROAD_sw_{ke}_{kn}_kante", P_hi, tri_h, "sidewalk", normals=vertex_normals(P_hi, tri_h),
                       uv=uv_s[used_h], lod_out=900.0, cast_shadows=False, group=f"1ROAD_sw_{blk}")
            stats["gehweg_kante"] = len(tri_h)
            if kante_w is not None:
                Pw, Tw = kante_w
                Pa = to_ac(Pw[:, 0], Pw[:, 1], Pw[:, 2])
                uvw = np.column_stack([(Pw[:, 0] - e0 + Pw[:, 1] - n0) / 3.0, Pw[:, 2] / 3.0]).astype(np.float32)
                k.add_mesh(f"1WALL_kante_{ke}_{kn}", Pa, Tw, "concrete", uv=uvw,
                           lod_out=FAR_SWITCH, cast_shadows=True, group=f"1WALL_kante_{blk}")
                stats["gehweg_wand"] = len(Tw)
        if tief is not None:                                # tiefere Gehwegteile an der Brückenkante
            tm, zl, cap, zt = tief
            tt = T[tm]
            Pl = to_ac(V[tt.ravel(), 0], V[tt.ravel(), 1], zl.ravel())
            Tl = np.arange(len(Pl)).reshape(-1, 3)
            k.add_mesh(f"1ROAD_sw_{ke}_{kn}_tief", Pl, Tl, "sidewalk", normals=vertex_normals(Pl, Tl),
                       uv=uv_s[tt.ravel()], lod_out=900.0, cast_shadows=False, group=f"1ROAD_sw_{blk}")
            Pw, Fw = [], []
            for t, a_, b_ in ((t, j, (j + 1) % 3) for t in range(len(tt)) for j in range(3)):
                if not (cap[t, a_] and cap[t, b_]):
                    continue
                va, vb = tt[t, a_], tt[t, b_]
                i0 = len(Pw)
                Pw += [(V[va, 0], V[va, 1], zt[t, a_]), (V[vb, 0], V[vb, 1], zt[t, b_]),
                       (V[vb, 0], V[vb, 1], zl[t, b_] - GEHWEG_KANTE_FUSS), (V[va, 0], V[va, 1], zl[t, a_] - GEHWEG_KANTE_FUSS)]
                Fw += [(i0, i0 + 1, i0 + 2), (i0, i0 + 2, i0 + 3)]
            stats["gehweg_tief"] = len(tt)
            if Fw:
                Pw, Fw = np.array(Pw), np.array(Fw)
                Pw, Fw = np.vstack([Pw, Pw]), np.vstack([Fw, Fw[:, ::-1] + len(Pw)])
                Pa = to_ac(Pw[:, 0], Pw[:, 1], Pw[:, 2])
                uvw = np.column_stack([(Pw[:, 0] - e0 + Pw[:, 1] - n0) / 3.0, Pw[:, 2] / 3.0]).astype(np.float32)
                k.add_mesh(f"1WALL_kante2_{ke}_{kn}", Pa, Fw, "concrete", uv=uvw,
                           lod_out=FAR_SWITCH, cast_shadows=True, group=f"1WALL_kante_{blk}")
                stats["gehweg_wand_tief"] = len(Fw)
        cv, ct = curb_faces(V, T, attr, zr)
        if len(ct) and not CURB_FLAT:
            k.add_mesh(f"1ROAD_curb_{ke}_{kn}", to_ac(cv[:, 0], cv[:, 1], cv[:, 2]), ct, "curb",
                       uv=(((cv[:, :2] - [e0, n0]).sum(1, keepdims=True) * [1, 0]
                            + cv[:, 2:3] * [0, 1]) / 2.0).astype(np.float32), lod_out=450.0,
                       cast_shadows=False, group=f"1ROAD_curb_{blk}")
        if len(ct):
            gv, gt, guv = gutter_faces(V, T, attr, zr)               # Rinnstein-Schmutz
            if len(gt):
                k.add_mesh(f"gutter_{ke}_{kn}", to_ac(gv[:, 0], gv[:, 1], gv[:, 2]), gt, "gutter",
                           normals=np.tile(np.float32([0, 1, 0]), (len(gv), 1)), uv=guv, lod_out=250.0,
                           cast_shadows=False, transparent=True, group=f"gutter_{blk}")
        stats["sidewalk"] = len(tri)

    stats.update(add_buildings(ke, kn, k, mat, mask, R))
    import parkdecks                            # Parkdecks/Busdecks (Platte, Rand, Aufbauten)
    stats.update(parkdecks.add_decks(k, ke, kn, ground, cand, mat, to_ac, ROAD_UV, FAR_SWITCH))
    if (ke, kn) == (477, 5475):
        stats["tiefburg_zinnen"] = tiefburg.add_details(k, to_ac)
    stats["water"] = add_water(ke, kn, tb, ground, k)
    stats["marks"] = add_markings(ke, kn, cand, road_z, k)
    nk = runde_style.add_kerbs(ke, kn, road_z, k, to_ac)
    if nk:
        stats["curbs"] = nk
    if RAILCTX:
        # Gleise über den bedeckten Stücken der Ausnahme-Tunnel
        # (tunnels.MIN_LEN_AUSNAHME) nie unter dem Röhrendach – am Portal lief das Schotterband sonst mit dem geglätteten
        # Dammhang bis 0,9 m über die Tunnelfahrbahn in die Röhre. Andere Tunnel unverändert.
        # Auch road_z: rails.add_rails drückt Schotter im Fahrbahnpolygon (Zufahrt am Portal) auf road_z - 0,25.
        # dazu Kronenhöhe der Gleise in der Zone (_gleis_krone): glatt statt DGM-Kerbe.
        _rf, _rz = roadf, road_z
        _gk = _gleis_krone(tb, roadf)
        _az = _gk[0] if _gk is not None else shapely.Polygon()
        if not _az.is_empty and _az.intersects(tb.buffer(PAD)):
            def _rz(x, y, _f=road_z, _z=_az, _g=_gk):
                x, y = np.asarray(x, float), np.asarray(y, float)
                zz = np.asarray(_f(x, y), float)
                m = shapely.contains_xy(_z, x, y)
                if m.any():
                    zz = zz.copy()
                    kz, kd = _gleis_krone_z(_g, x[m], y[m])
                    kz = np.where(kd <= GLEIS_NAH, kz, np.nan)
                    zz[m] = np.maximum(np.where(np.isfinite(kz), kz, zz[m]), tunnels.roof_z(x[m], y[m]) + 0.25)
                return zz

            def _rf(x, y, _f=roadf, _z=_az, _g=_gk):
                x, y = np.asarray(x, float), np.asarray(y, float)
                zz = np.asarray(_f(x, y), float)
                m = shapely.contains_xy(_z, x, y)
                if m.any():
                    zz = zz.copy()
                    kz, kd = _gleis_krone_z(_g, x[m], y[m])
                    kz = np.where(kd <= GLEIS_NAH, kz, np.nan)
                    zz[m] = np.maximum(np.where(np.isfinite(kz), kz, zz[m]), tunnels.roof_z(x[m], y[m]))
                return zz
        stats.update(rails.add_rails(k, ke, kn, RAILCTX, _rf, paved, _rz))
    for _nm, _Pw, _Fw, _mat in schleuse_guttenbach.netze(tb):   # Kammermauern + Tore (beidseitig)
        _Pw, _Fw = np.vstack([_Pw, _Pw]), np.vstack([_Fw, _Fw[:, ::-1] + len(_Pw)])
        _Pa = to_ac(_Pw[:, 0], _Pw[:, 1], _Pw[:, 2])
        _uv = np.column_stack([(_Pw[:, 0] - e0 + _Pw[:, 1] - n0) / 3.0, _Pw[:, 2] / 3.0]).astype(np.float32)
        k.add_mesh(f"schleuse_{_nm}_{ke}_{kn}", _Pa, _Fw, _mat, normals=vertex_normals(_Pa, _Fw), uv=_uv,
                   lod_out=FAR_SWITCH, cast_shadows=True, group=f"schleuse_{k.root_name}")
        stats[f"schleuse_{_nm}"] = len(_Fw)
    import schleusen                             # Kammermauern + Tore der übrigen Schleusen
    for _nm, _Pw, _Fw, _mat in schleusen.netze(tb):
        _Pw, _Fw = np.vstack([_Pw, _Pw]), np.vstack([_Fw, _Fw[:, ::-1] + len(_Pw)])
        _Pa = to_ac(_Pw[:, 0], _Pw[:, 1], _Pw[:, 2])
        _uv = np.column_stack([(_Pw[:, 0] - e0 + _Pw[:, 1] - n0) / 3.0, _Pw[:, 2] / 3.0]).astype(np.float32)
        k.add_mesh(f"schleusen_{_nm}_{ke}_{kn}", _Pa, _Fw, _mat, normals=vertex_normals(_Pa, _Fw), uv=_uv,
                   lod_out=FAR_SWITCH, cast_shadows=True, group=f"schleuse_{k.root_name}")
        stats[f"schleusen_{_nm}"] = len(_Fw)

    # Brücken: ganzer Weg in der Kachel seines Mittelpunkts
    nb = 0
    for r in cand:
        if not r["bridge"] or r.get("deck"):      # Parkdeck-Wege – die Platte ist die Fahrbahn
            continue
        mid = r["line"].interpolate(0.5, normalized=True)
        if not (e0 <= mid.x < e0 + 1000 and n0 <= mid.y < n0 + 1000):
            continue
        add_bridge(k, r, r["w"] + (1.0 if r["hw"].startswith("motorway") else 0.6), e0, n0,
                   "road_rk" if r["id"] in runde_style.BRIDGE_IDS else "road",
                   f"{r['id']}", zfun=road_z)
        nb += 1
    stats["bridges"] = nb
    return stats


CURB_H = 0.06             # halbe Bordsteinhöhe
# CURB_FLAT=1 legt die
# Gehwege auf Fahrbahnhöhe und lässt den Bordstein weg; der Rinnstein-Streifen bleibt als Sichtkante.
# nach Test: „Eben behalten“ -> Standard an; CURB_FLAT=0 baut wieder mit Bordstein (6 cm).
CURB_FLAT = __import__("os").environ.get("CURB_FLAT", "1") == "1"
if CURB_FLAT:
    CURB_H = 0.0
SIDEWALK_FLAT_MAX = 0.8   # Gehweg eben, wenn das Gelände an ihm höchstens so weit abweicht (m)
SIDEWALK_FLAT_W = 6.0     # nur bis so weit von der Bordkante (große Plätze behalten ihr Gefälle)
SIDEWALK_BLEND = 4.0     # Gelände dahinter auf so viel m an die ebene Gehweg-Außenkante anblenden
# Dort liegt das Gelände an der Gehweg-Außenkante
# 0,9–1,9 m über Bord (Widerlager/Ladenfront) -> SIDEWALK_FLAT_MAX griff nicht, der Gehweg lief als Schräge hinauf.
# Je Stelle (E, N, Radius, größter Unterschied, z_flat höchstens) eben bis zu diesem Unterschied; z_flat-Grenze hält
# die obere Ebene (B 37, 122,8) heraus.
SIDEWALK_FLAT_STELLEN = [(488268.0, 5472816.0, 9.0, 2.2, 119.0)]
ISLAND_H = 0.035          # Verkehrsinsel: Wölbung über Fahrbahn (Rand bündig)
ISLAND_MAX_AREA = 500.0   # m² je Kachelstück; größere Mittelstreifen bleiben Gehweg mit Bordstein
STEEP_NY = 0.55          # Fahrbahndreieck steiler als ~57° -> Stützwand (1WALL)
CURB_BEVEL_W = 0.35       # ansteigende Kante auf der Fahrbahnseite
SIDEWALK_W = 2.2
SIDEWALK_UV = 1.25
MARK_LIFT = 0.03
SIDEWALK_HW = {"primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
               "primary_link", "secondary_link", "tertiary_link"}
ORT = None        # Ortslage-Geometrie (Basis-DLM)
JUNC = {}         # Kreuzungsknoten
_MARK_CACHE = {}


def _save_sidewalk_dz(ke, kn, V, T, attr, dz):
    """Höhenänderung durch die ebenen Gehwege je Kachel ablegen (build/gehweg_dz/KE_KN.npz) –
    Bäume, Bänke und Laternen stehen auf DGM-Höhe und gleichen sie über gehweg_dz.lookup aus."""
    out = BUILD / "gehweg_dz"
    out.mkdir(exist_ok=True)
    sel = ((attr == 0) | (attr == 2)) & (np.abs(dz[T]) > 0.01).any(1)
    np.savez_compressed(out / f"{ke}_{kn}.npz", xy=V[T[sel]][:, :, :2].astype(np.float64),
                        dz=dz[T[sel]].astype(np.float32))


# Die runden
# Gehweg-Enden (w/2 + SIDEWALK_W = 7,7 m) der B 37 an beiden Enden der Brücke 40047127 greifen über den 6 m tiefer liegenden
# Bachweg samt Ufer. SIDEWALK_FLAT_MAX (0,8 m) greift dort nicht -> die Außenkante hing am Gelände bzw. am Bachweg-Gehweg,
# 2–6 m hohe Schrägen aus Gehweg-Dreiecken. Nur an den Stellen dieser Liste: Gehweg der genannten Wege bleibt eben auf
# Fahrbahn + CURB_H (eigene Eckpunkte, kein gemeinsamer Punkt mit dem tieferen Gehweg), der Sprung zur Umgebung wird eine
# senkrechte Betonwand (1WALL). Andere Blöcke/Stellen unverändert. (E, N, Radius, Weg-IDs der oberen Straße)
GEHWEG_KANTE_STELLEN = [(488260.0, 5472826.0, 30.0, (29994003, 29994004, 40047127))]
GEHWEG_KANTE_MIN = 0.3     # m: kleinere Sprünge bleiben ohne Wand
GEHWEG_KANTE_FUSS = 0.3    # m: Wandfuß so weit unter die tiefere Fläche
GEHWEG_KANTE_OBEN = 1.0    # m: Dreieck gehört zum oberen Gehweg nur, wenn eine Ecke so nah am oberen Längsprofil liegt
# An der Südostecke (E488268 N5472820) lief der Bachweg-Gehweg vom Fahrbahnrand (116,4) auf
# das Widerlager-Gelände (bis 118,4) – Gehweg-Schräge bis 1,9 m, ohne Berührung mit dem oberen Gehweg, daher von
# _gehweg_kante_tief nicht erfasst. Jetzt auch tiefere Gehwegdreiecke bis GEHWEG_KANTE_NAH m neben den oberen Wegen
# (Brücke + Rampen): eben auf ihre tiefste Ecke, Sprung zum Gelände als Wand.
GEHWEG_KANTE_NAH = 6.0


def _gehweg_kante_hoch(ke, kn, V, T, attr, cand, road_z, z_side=None):
    """-> (Dreiecksmaske obere Gehwegteile, Höhe je Eckpunkt (NaN = nicht betroffen)) oder None."""
    e0, n0 = ke * 1000, kn * 1000
    tb = box(e0, n0, e0 + 1000, n0 + 1000)
    hi = np.zeros(len(T), bool)
    zhi = np.full(len(V), np.nan)
    zone_t = np.zeros(len(T), bool)
    nah_t = np.zeros(len(T), bool)
    any_ = False
    for e, n, rad, ids in GEHWEG_KANTE_STELLEN:
        zone = shapely.Point(e, n).buffer(rad)
        if not zone.intersects(tb) or not (attr == 2).any():
            continue
        oben = [r for r in cand if r["id"] in ids]
        rest = [r for r in cand if r["id"] not in ids and not r["bridge"] and r["hw"] in SIDEWALK_HW]
        if not oben:
            continue
        Ho = shapely.union_all([shapely.buffer(r["line"], r["w"] / 2) for r in oben])
        Hr = shapely.union_all([shapely.buffer(r["line"], r["w"] / 2) for r in rest]) if rest else None
        ti = np.nonzero(attr == 2)[0]
        c = V[T[ti]].mean(1)
        inz = shapely.contains_xy(zone, c[:, 0], c[:, 1])
        ti, c = ti[inz], c[inz]
        if not len(ti):
            continue
        zone_t[ti] = True
        pc = shapely.points(c[:, :2])
        d_o = shapely.distance(Ho, pc)
        nah_t[ti[d_o <= GEHWEG_KANTE_NAH]] = True
        d_r = shapely.distance(Hr, pc) if Hr is not None else np.full(len(ti), np.inf)
        ti = ti[d_o <= d_r]
        if not len(ti):
            continue
        vi = np.unique(T[ti].ravel())
        # Höhe aus dem eigenen Längsprofil der oberen Wege (Brücke: bridges.profile; sonst road_z auf der Achse) am
        # Lotfußpunkt des nächsten oberen Wegs – road_z am Flächenrand traf unter der Brücke den Bachweg (116,5 statt 122,8).
        pv = shapely.points(V[vi, :2])
        dd = np.array([shapely.distance(r["line"], pv) for r in oben])
        zz = np.full(len(vi), np.nan)
        for j, r in enumerate(oben):
            m = dd.argmin(0) == j
            if not m.any():
                continue
            if r["bridge"]:
                s_, _, z_, _ = bridges.profile(r)
            else:
                s_ = np.linspace(0.0, r["line"].length, max(2, int(r["line"].length / 1.0) + 1))
                q = shapely.get_coordinates(shapely.line_interpolate_point(r["line"], s_))
                z_ = road_z(q[:, 0], q[:, 1])
            zz[m] = np.interp(shapely.line_locate_point(r["line"], pv[m]), s_, z_)
        zv = np.full(len(V), np.nan)
        zv[vi] = zz + CURB_H
        if z_side is not None:            # nur Dreiecke mit mind. einer Ecke schon auf oberem Niveau (sonst ist es der
            ti = ti[(np.abs(z_side[T[ti]] - zv[T[ti]]) < GEHWEG_KANTE_OBEN).any(1)]   # Bachweg-Gehweg unter dem Deck)
            if not len(ti):
                continue
        hi[ti] = True
        vi = np.unique(T[ti].ravel())
        zhi[vi] = zv[vi]
        any_ = True
    return (hi, zhi, zone_t, nah_t) if any_ else None


def _gehweg_kante_tief(T, attr, hi, zone_t, z_side, in_road, nah_t=None):
    """tiefere Gehwegdreiecke in der Zone (Bachweg u. a.), die mit einem Eckpunkt am Fahrbahnrand der
    oberen Straße hängen: dieser Eckpunkt kommt auf die Höhe der übrigen Ecken (eigene Eckpunkte), am Fahrbahnrand
    entsteht eine Wand. -> (Dreiecksmaske, Höhen je Dreiecksecke (n,3), Wand-Punkte, Wand-Dreiecke) oder None."""
    lo = zone_t & (attr == 2) & ~hi
    _vh = np.zeros(int(T.max()) + 1, bool)           # nur Dreiecke, die den oberen Gehweg berühren
    _vh[T[hi].ravel()] = True
    if nah_t is None:
        lo &= _vh[T].any(1)
    else:                                            # oder nah an den oberen Wegen (Südostecke)
        lo &= _vh[T].any(1) | nah_t
    if not lo.any():
        return None
    li = np.nonzero(lo)[0]
    tl = T[li]
    zt = z_side[tl]
    rd = in_road[tl]
    # Eckpunkte über der tiefsten Ecke (auch außerhalb der Fahrbahn: dort lief z_side vom Brückengehweg herunter)
    zmin = zt.min(1)
    cap = zt - zmin[:, None] > GEHWEG_KANTE_MIN
    sel = cap.any(1)
    if not sel.any():
        return None
    zl = np.where(cap, zmin[:, None], zt)
    m = np.zeros(len(T), bool)
    m[li[sel]] = True
    return m, zl[sel], cap[sel], zt[sel]


def _gehweg_kante_wand(ke, kn, V, T, attr, hi, zhi, z_ter, z_side, in_road):
    """senkrechte Wände an den freien Kanten der oberen Gehwegteile (von zhi bis zur tieferen Fläche:
    unterer Gehweg bzw. Gelände) -> (Punkte UTM+z, Dreiecke) oder None."""
    from collections import Counter
    e0, n0 = ke * 1000, kn * 1000
    th = T[hi]
    ed = np.sort(np.vstack([th[:, [0, 1]], th[:, [1, 2]], th[:, [2, 0]]]), axis=1)
    cnt = Counter(map(tuple, ed))
    frei = [e for e, k in cnt.items() if k == 1]
    low_side = np.zeros(len(V), bool)
    low_side[T[(attr == 2) & ~hi].ravel()] = True
    P, F = [], []
    for a, b in frei:
        if in_road[a] and in_road[b]:                     # Bordkante zur eigenen Fahrbahn
            continue
        xa, ya = V[a, :2]
        xb, yb = V[b, :2]
        if ((abs(xa - xb) < 0.01 and (abs(xa - e0) < 0.01 or abs(xa - e0 - 1000) < 0.01)) or
                (abs(ya - yb) < 0.01 and (abs(ya - n0) < 0.01 or abs(ya - n0 - 1000) < 0.01))):
            continue                                       # Kachelrand: Fortsetzung im Nachbarnetz
        zt = np.array([zhi[a], zhi[b]])
        zb = np.array([z_side[v] if low_side[v] else z_ter[v] for v in (a, b)])
        if np.nanmax(zt - zb) < GEHWEG_KANTE_MIN:
            continue
        zb = np.minimum(zb, zt) - GEHWEG_KANTE_FUSS
        i0 = len(P)
        P += [(xa, ya, zt[0]), (xb, yb, zt[1]), (xb, yb, zb[1]), (xa, ya, zb[0])]
        F += [(i0, i0 + 1, i0 + 2), (i0, i0 + 2, i0 + 3)]
    if not F:
        return None
    P, F = np.array(P), np.array(F)
    return np.vstack([P, P]), np.vstack([F, F[:, ::-1] + len(P)])   # beidseitig, eigene Eckpunkte (Normalen je Seite)


def _clean(g, min_area):
    if g.is_empty:
        return g
    g = g.buffer(-0.05, join_style="mitre").buffer(0.05, join_style="mitre")
    ps = [p for p in polys(g) if p.area > min_area]
    return shapely.union_all(ps) if ps else shapely.Polygon()


# Der 2,2 m breite Gehweg ist seit CURB_FLAT eben und sieht aus wie Fahrbahn; an der L 596 stehen 63 Häuser 0,3–1,1 m
# darin, eines (Peterstaler Straße, E481899 N5474905) 1,0 m in der Fahrbahn selbst (Messung build/perf/parkplatz/zs_cmp.py).
# Jetzt endet der Gehweg HAUS_FREI m vor jeder Hauswand (LoD2-Gebäude 31001_*), und an den Häusern aus HAUS_ENGSTELLEN
# weicht auch die Fahrbahn zurück (Engstelle wie in echt). Wirkt in jedem Block ab seinem nächsten Bau.
HAUS_FREI = 0.3
HAUS_ENGSTELLEN = [(481899.1, 5474905.0, 12.0)]       # (E, N, Radius um die Gebäudemitte)


_HAUS_CACHE = {}
_ENG_LISTE = None


def _engstellen_liste():
    """{LoD2-Kachel: [Gebäudenummern]} aus data/osm/haus_engstellen.pkl –
    Häuser am Fahrbahnrand, denen die Fahrbahn ausweicht (ohne KI: Restbreite ≥ 3,5 m; mit KI: halbe Breite ≥ 2,6 m)."""
    global _ENG_LISTE
    if _ENG_LISTE is None:
        import pickle
        p = BUILD.parent / "data" / "osm" / "haus_engstellen.pkl"
        _ENG_LISTE = pickle.load(open(p, "rb")) if p.exists() else {}
    return _ENG_LISTE


def _haus_daecher(ke, kn):
    """(Dachdreiecke als Polygone, ist Haus 31001_*, ist Engstelle) einer LoD2-Kachel."""
    if (ke, kn) not in _HAUS_CACHE:
        if len(_HAUS_CACHE) > 24:
            _HAUS_CACHE.clear()
        b = lod2.parse(ke, kn)
        if not len(b["roofs"]) or "func" not in b:
            _HAUS_CACHE[ke, kn] = None
        else:
            c = np.asarray(b["centers"], float)
            haus = np.char.startswith(b["func"].astype(str), "31001")
            eng = np.zeros(len(c), bool)
            for e, n, rad in HAUS_ENGSTELLEN:
                eng |= np.hypot(c[:, 0] - e, c[:, 1] - n) < rad
            for g in _engstellen_liste().get((ke, kn), ()):       # kartenweite Auswahl (build/perf/haeuser_fahrbahn.py)
                if g < len(eng):
                    eng[g] = True
            P = shapely.polygons(b["roofs"][:, :, :2])
            ok = shapely.area(P) > 0.01
            _HAUS_CACHE[ke, kn] = (P[ok], haus[b["roof_bid"]][ok], eng[b["roof_bid"]][ok])
    return _HAUS_CACHE[ke, kn]


def _haeuser_frei(ke, kn, R, S):
    if S.is_empty and R.is_empty:
        return R, S
    # auch die Nachbarkacheln: ein Haus gehört zu einer Kachel, sein Grundriss kann über die Kante reichen
    teile = [d for d in (_haus_daecher(ke + i, kn + j) for i in (-1, 0, 1) for j in (-1, 0, 1)) if d is not None]
    if not teile:
        return R, S
    P = np.concatenate([d[0] for d in teile])
    haus = np.concatenate([d[1] for d in teile])
    eng = np.concatenate([d[2] for d in teile])
    try:
        for fl, sel in ((S, haus), (R, eng)):
            if fl.is_empty or not sel.any():
                continue
            idx = np.flatnonzero(sel)
            shapely.prepare(fl)
            idx = idx[shapely.intersects(P[idx], fl)]
            if not len(idx):
                continue
            H = shapely.union_all(shapely.buffer(P[idx], 0.02)).buffer(HAUS_FREI, join_style="mitre")
            neu = _clean(shapely.set_precision(fl.difference(H), 0.01), 1.0)
            neu = shapely.set_precision(neu, 0.01) if not neu.is_empty else neu
            if fl is S:
                S = neu
            else:
                R = neu
    except shapely.errors.GEOSException as ex:
        print(f"  Häuser am Gehweg in Kachel {ke}_{kn} ausgelassen (Geometriefehler: {str(ex)[:60]})", flush=True)
    return R, S


# Am Nordende des Waldwegs laufen Waldweg 1160431689, Bergstraße
# 30215356 und Sophie-Berlinghof-Platz 24485185 auf die Mühltalstraße zu. Der Belag ist die Vereinigung der 5,6-m-Bänder;
# das spitze Dreieck zwischen Waldweg, Sophie-Berlinghof-Platz und Mühltalstraße (60 m², Inkreis 3,2 m) und der Zwickel
# Bergstraße/Waldweg sind ganz Gehweg (Puffer w/2 + 2,2 m) und reichen mit ihren Spitzen bis an die Achsen. Zwischen
# der Gabel (12,8 m breit) und der Mündung (19 m) bleibt ein 10 m langer Hals von 5,6 m zwischen zwei Gehwegspitzen
# (Messung build/perf/waldweg/). Wie ecken.py (Mühlingstraße/B 3): die einspringenden Ecken mit Radius r ausrunden
# (Bänder schließen +r/−r) und als Zusatzbelag in Rfull geben -> Fahrbahn wird nur breiter, Gehweg und Bordstein
# folgen dem Bogen, das Dreieck bleibt als kleiner Gehweg-/Baumplatz (~36 m², wie im Luftbild). Häuser (LoD2) + HAUS_FREI
# bleiben frei. MUENDUNG_ECKEN_AN = False -> Ergebnis wie vorher.
MUENDUNG_ECKEN_AN = True
MUENDUNG_ECKEN = [(477664.0, 5475374.0, 3.0, 18.0, "Waldweg/Bergstraße/Sophie-Berlinghof-Platz -> Mühltalstraße")]
_ME_CACHE = {}


def _muendung_ecken(roads, tree, area):
    """Zusatzbelag der ausgerundeten Ecken aus MUENDUNG_ECKEN im Bereich `area` (UTM-Vieleck, ggf. leer)."""
    teile = []
    for e, n, rad, reach, _name in MUENDUNG_ECKEN:
        c = shapely.Point(e, n)
        if c.distance(area) > reach:
            continue
        if (e, n) not in _ME_CACHE:
            near = [roads[i] for i in tree.query(c.buffer(reach + 40), predicate="intersects")
                    if not roads[i]["bridge"]]
            U = ground_polygon(near)
            fill = U.buffer(rad, quad_segs=8).buffer(-rad, quad_segs=8).difference(U).intersection(c.buffer(reach))
            ke, kn = int(e // 1000), int(n // 1000)
            hs = [d for d in (_haus_daecher(ke + i, kn + j) for i in (-1, 0, 1) for j in (-1, 0, 1)) if d is not None]
            if hs and not fill.is_empty:
                P = np.concatenate([d[0] for d in hs])
                P = P[shapely.intersects(P, fill.buffer(HAUS_FREI + 0.1))]
                if len(P):
                    fill = fill.difference(shapely.union_all(shapely.buffer(P, 0.02)).buffer(HAUS_FREI, join_style="mitre"))
            fill = shapely.set_precision(fill, 0.01)
            _ME_CACHE[e, n] = shapely.union_all([q for q in polys(fill) if q.area > 0.5]) if not fill.is_empty else fill
        if not _ME_CACHE[e, n].is_empty:
            teile.append(_ME_CACHE[e, n])
    if not teile:
        return shapely.Polygon()
    return shapely.union_all(teile).intersection(area)


def sidewalk_polygon(cand, tb, Rfull):
    if ORT is None or ORT.is_empty:
        return shapely.Polygon()
    ort = ORT.intersection(tb.buffer(PAD))
    if ort.is_empty:
        return shapely.Polygon()
    clip = tb.buffer(PAD).boundary        # Zuschnittkante (kein Ortslagenrand, siehe _ohne_kleckse)
    rand = ort.boundary if GEHWEG_KLECKSE_AUS else None
    geoms = []
    stuecke = []                          # (Weg, Schnittstück) für _ohne_kleckse
    for r in cand:
        if r["bridge"] or r["hw"] not in SIDEWALK_HW:
            continue
        piece = r["line"].intersection(ort)
        if r["id"] in tunnels._INFO:          # Tunnel samt Zufahrt: kein Gehweg (Stützmauern)
            continue
        if piece.is_empty:
            continue
        if GEHWEG_KLECKSE_AUS:
            stuecke.append((r, piece))
            continue
        geoms.append(piece.buffer(r["w"] / 2 + SIDEWALK_W, quad_segs=3))
    if GEHWEG_KLECKSE_AUS:
        geoms = [g.buffer(r["w"] / 2 + SIDEWALK_W, quad_segs=3) for r, g in _ohne_kleckse(stuecke, clip, rand)]
    if not geoms:
        return shapely.Polygon()
    return shapely.union_all(geoms).difference(Rfull).intersection(tb)


# Der Gehweg entsteht aus Weg ∩ Ortslage,
# gepuffert mit runden Enden (Radius w/2 + SIDEWALK_W). Läuft die Ortslagengrenze an der Fahrbahnachse entlang oder
# streift sie einen Weg nur (Waldweg 44829790/44860717 am oberen Ende, E478636 N5475446 und E478650 N5475468–488),
# bleiben 0–10 m kurze Schnittstücke übrig; ihr Puffer ergibt beidseits der Fahrbahn einzelne Gehweg-Kleckse von rund
# 10 m Länge mitten im Grünen. Kartenweit 331 solcher Stücke in 122 Blöcken (Zählung
# build/perf/waldweg/zaehlen.py, Liste bloecke_kleckse.txt). Mit Schalter an entfallen reine Berührpunkte und Kleckse: zusammenhängende Gruppen kurzer
# Schnittstücke (je Stück beide Enden höchstens GEHWEG_KLECKS_RAND m vom Ortslagenrand, nicht am Kachelzuschnitt), die
# zusammen kürzer als GEHWEG_KLECKS_MAX sind und kein anderes Gehwegstück berühren. Was an einen durchgehenden Gehweg
# anschließt (kurze Wege an Kreuzungen, in viele kurze OSM-Wege zerlegte Randstraßen), bleibt. Fahrbahn unverändert.
# GEHWEG_KLECKSE_AUS = False -> Ergebnis wie vorher (Standard).
GEHWEG_KLECKSE_AUS = False
GEHWEG_KLECKS_MAX = 12.0      # m
GEHWEG_KLECKS_RAND = 2.0      # m


def _ohne_kleckse(stuecke, clip, rand):
    """[(Weg, Schnittstück)] -> [(Weg, LineString)] ohne Berührpunkte und ohne Kleckse (siehe GEHWEG_KLECKSE_AUS)."""
    teile = [(r, g) for r, piece in stuecke for g in shapely.get_parts(piece)
             if g.geom_type == "LineString" and g.length > 0]
    if not teile:
        return []
    G = np.array([g for _, g in teile], dtype=object)
    L = shapely.length(G)
    a = shapely.points([g.coords[0] for g in G])
    b = shapely.points([g.coords[-1] for g in G])

    def am_rand(q):
        return (shapely.distance(q, rand) < GEHWEG_KLECKS_RAND) & (shapely.distance(q, clip) > 0.05)
    kurz = (L < GEHWEG_KLECKS_MAX) & am_rand(a) & am_rand(b)
    if not kurz.any():
        return teile
    tree = shapely.STRtree(G)
    eltern = {i: i for i in np.flatnonzero(kurz)}

    def wurzel(i):
        while eltern[i] != i:
            eltern[i] = eltern[eltern[i]]
            i = eltern[i]
        return i
    haengt = set()                                     # Gruppen, die ein festes Stück berühren
    for i in np.flatnonzero(kurz):
        for j in tree.query(G[i], predicate="dwithin", distance=0.1):
            if j == i:
                continue
            if kurz[j]:
                eltern[wurzel(i)] = wurzel(j)
            else:
                haengt.add(i)
    laenge = {}
    for i in eltern:
        laenge[wurzel(i)] = laenge.get(wurzel(i), 0.0) + L[i]
    fest = {wurzel(i) for i in haengt}
    weg = {i for i in eltern if wurzel(i) not in fest and laenge[wurzel(i)] < GEHWEG_KLECKS_MAX}
    return [t for i, t in enumerate(teile) if i not in weg]


def curb_faces(V, T, attr, zr):
    """Abgerundete, überfahrbare Kante zwischen Fahrbahn und Gehweg.

    Die Kante läuft auf der Fahrbahn über mehrere flache Streifen aus. Die
    Fahrbahn darunter bleibt erhalten und schließt auch an Ecken und Enden.
    """
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    a = np.tile(attr, 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, a, e = key[order], a[order], e[order]
    same = (key[1:] == key[:-1]).all(1)
    i = np.where(same & (((a[1:] == 1) & (a[:-1] == 2)) | ((a[1:] == 2) & (a[:-1] == 1))))[0]
    if len(i) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    # gerichtete Kante des Fahrbahndreiecks: Fahrbahn liegt links -> Fläche zeigt zur Fahrbahn
    road_edge = np.where((a[i] == 1)[:, None], e[i], e[i + 1])
    p, q = road_edge[:, 0], road_edge[:, 1]
    n = len(p)
    direction = V[q] - V[p]
    length = np.linalg.norm(direction, axis=1)
    inward = np.column_stack([-direction[:, 1], direction[:, 0]]) / np.maximum(length[:, None], 1e-9)
    # Viertelkreisprofil in vier Abschnitten, mit flachem Ansatz auf der Straße.
    angles = np.linspace(0, np.pi / 2, 5)
    offsets = CURB_BEVEL_W * (1 - np.sin(angles))
    heights = CURB_H * (1 - np.cos(angles))
    v = np.empty((n, len(angles), 2, 3))
    for j, (offset, height) in enumerate(zip(offsets, heights)):
        v[:, j, 0, :2] = V[p] + inward * offset
        v[:, j, 1, :2] = V[q] + inward * offset
        v[:, j, 0, 2] = zr[p] + height
        v[:, j, 1, 2] = zr[q] + height
    b = np.arange(n)[:, None] * (2 * len(angles)) + np.arange(len(angles) - 1)[None, :] * 2
    b = b.ravel()
    t = np.concatenate([np.stack([b, b + 2, b + 3], 1), np.stack([b, b + 3, b + 1], 1)])
    v = v.reshape(-1, 3)
    return v, t


GUTTER_W = 0.65          # m Schmutzstreifen auf der Fahrbahn neben dem Bordstein


def gutter_faces(V, T, attr, zr):
    """transparenter Schmutzstreifen (Rinnstein) entlang der Bordsteinkanten, knapp über der Fahrbahn."""
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    a = np.tile(attr, 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, a, e = key[order], a[order], e[order]
    same = (key[1:] == key[:-1]).all(1)
    i = np.where(same & (((a[1:] == 1) & (a[:-1] == 2)) | ((a[1:] == 2) & (a[:-1] == 1))))[0]
    if len(i) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 2), np.float32)
    road_edge = np.where((a[i] == 1)[:, None], e[i], e[i + 1])
    p, q = road_edge[:, 0], road_edge[:, 1]
    d = V[q] - V[p]
    L = np.linalg.norm(d, axis=1)
    ok = L > 0.05
    p, q, d, L = p[ok], q[ok], d[ok], L[ok]
    inward = np.column_stack([-d[:, 1], d[:, 0]]) / L[:, None]
    n = len(p)
    lift = 0.012
    v = np.empty((n, 4, 3))
    g0 = 0.0 if CURB_FLAT else CURB_BEVEL_W * 0.9           # eben: Rinnstein direkt an der Gehwegkante
    v[:, 0, :2], v[:, 1, :2] = V[p] + inward * g0, V[q] + inward * g0
    v[:, 2, :2], v[:, 3, :2] = v[:, 0, :2] + inward * GUTTER_W, v[:, 1, :2] + inward * GUTTER_W
    v[:, [0, 2], 2] = (zr[p] + lift)[:, None]
    v[:, [1, 3], 2] = (zr[q] + lift)[:, None]
    u0 = (V[p, 0] + V[p, 1]) / 2.0
    uv = np.empty((n, 4, 2), np.float32)
    uv[:, 0] = np.column_stack([u0, np.zeros(n)])
    uv[:, 1] = np.column_stack([u0 + L / 2.0, np.zeros(n)])
    uv[:, 2] = np.column_stack([u0, np.ones(n)])
    uv[:, 3] = np.column_stack([u0 + L / 2.0, np.ones(n)])
    b = np.arange(n) * 4
    t = np.concatenate([np.stack([b, b + 1, b + 3], 1), np.stack([b, b + 3, b + 2], 1)])
    # Vorderseite nach oben (AC zeichnet nur Vorderseiten)
    vv = v.reshape(-1, 3)
    fn = np.cross(vv[t[:, 1]] - vv[t[:, 0]], vv[t[:, 2]] - vv[t[:, 0]])
    t[fn[:, 2] < 0] = t[fn[:, 2] < 0][:, ::-1]
    return vv, t, uv.reshape(-1, 2)


def add_markings(ke, kn, cand, roadf, k):
    e0, n0 = ke * 1000, kn * 1000
    pieces = []
    zfun = []
    for r in cand:
        key = r["id"]
        if key not in _MARK_CACHE:
            raw = markings.way_marking_pieces(
                r, JUNC, lambda x, y: ORT is not None and bool(shapely.contains_xy(ORT, x, y)))
            _MARK_CACHE[key] = markings.clip_pieces(raw, _mask(r["idx"])) if raw else []
        for xy, mw in _MARK_CACHE[key]:
            m = xy[len(xy) // 2]
            if e0 <= m[0] < e0 + 1000 and n0 <= m[1] < n0 + 1000:
                pieces.append((xy, mw))
                zfun.append(r)
    # Haltelinien, Zebrastreifen, Furten (Knoten in dieser Kachel)
    inb = lambda x, y: e0 <= x < e0 + 1000 and n0 <= y < n0 + 1000  # noqa: E731
    junc_t = {nid: v for nid, v in JUNC.items() if inb(v[0], v[1])}
    nodes_t = [n for n in NODES if inb(n["x"], n["y"])]
    quads = markings.junction_marks(_W["roads"], _W["tree"], NODE_WAYS, junc_t, nodes_t,
                                    SIG_KD, SIG_PTS, _mask) if (junc_t or nodes_t) else []
    if not pieces and not quads:
        return 0
    V2, T2 = markings.ribbons(pieces)
    nrib = len(V2)
    if quads:
        Q = np.vstack([q for _, q, _ in quads])
        QT = np.arange(len(quads))[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])[None]
        T2 = np.vstack([T2.reshape(-1, 3), QT.reshape(-1, 3) + nrib])
        V2 = np.vstack([V2, Q])
    z = roadf(V2[:, 0], V2[:, 1]) + MARK_LIFT
    # Brücken: Höhe aus Brückenprofil
    off = 0
    for (xy, mw), r in zip(pieces, zfun):
        n = 2 * len(xy)
        if r["bridge"]:
            z[off:off + n] = bridges.z_at(r, V2[off:off + n]) + MARK_LIFT
        elif r["id"] in tunnels._INFO:
            z[off:off + n] = tunnels.z_at(r, V2[off:off + n]) + MARK_LIFT
        off += n
    P = to_ac(V2[:, 0], V2[:, 1], z)
    up = np.tile(np.float32([0, 1, 0]), (len(P), 1))
    k.add_mesh(f"markings_{ke}_{kn}", P, T2, "paint", normals=up,
               uv=((V2[:, :2] - [ke * 1000.0, kn * 1000.0]) / ROAD_UV).astype(np.float32),   # für die Normal-Map
               cast_shadows=False, lod_out=350.0,
               group=f"markings_{k.root_name}")
    return len(pieces) + len(quads)


MASKS = {}
RAILCTX = {}
NODES = []
NODE_WAYS = {}
SIG_KD = None
SIG_PTS = np.zeros((0, 2))


def _mask(i):
    if i not in MASKS:
        MASKS[i] = markings.overlap_mask(i, _W["roads"], _W["tree"], NODE_WAYS)
    return MASKS[i]


BUILDING_LOD_OUT = 1600.0
WALL_PHYSICS_DIST = 25.0   # m zur Straßenfläche


WALL_PUSH_MAX = 1.5      # m: so tief darf eine Hauswand in die Fahrbahnfläche ragen, damit ihre Kollision zurückweicht
WALL_PUSH_SHARE = 0.7    # Gebäude, die zu mehr als diesem Anteil (Wandpunkte) in der Fläche stehen, bleiben (Kiosk o. ä.)


def _wall_push_setup(W, bid, nb, road_poly):
    """Hauswände stehen in engen Ortsdurchfahrten 0,2–1 m IN der Fahrbahnfläche (Weg
    breiter als die Gasse, Achse nicht mittig: Heiligkreuzsteinach, Malsch, Epfenbach, Großsachsen; die KI prallte
    in Großsachsen dagegen). Für die KOLLISION werden Wandpunkte in der Fahrbahn auf deren Rand geschoben; die Optik
    bleibt. -> (Fläche innen, Rand, Gebäude-Freigabe) oder None."""
    if road_poly is None or road_poly.is_empty or len(W) == 0:
        return None
    Rin = road_poly.buffer(-0.05)
    if Rin.is_empty:
        return None
    shapely.prepare(Rin)
    rb = road_poly.boundary
    x, y = W[:, :, 0].ravel(), W[:, :, 1].ravel()
    inn = shapely.contains_xy(Rin, x, y)
    if not inn.any():
        return None
    vb = np.repeat(bid, 3)
    depth = np.zeros(len(x))
    depth[inn] = shapely.distance(rb, shapely.points(x[inn], y[inn]))
    cnt = np.bincount(vb, minlength=nb)
    cin = np.bincount(vb, weights=inn, minlength=nb)
    dmax = np.zeros(nb)
    np.maximum.at(dmax, vb, depth)
    ok = (cin > 0) & (cin / np.maximum(cnt, 1) < WALL_PUSH_SHARE) & (dmax <= WALL_PUSH_MAX)
    return Rin, rb, ok


def _wall_push(t, bb, setup):
    """Kopie von t (n,3,3 Ost/Nord/Höhe) mit herausgeschobenen Punkten der freigegebenen Gebäude bb."""
    if setup is None:
        return t, 0
    Rin, rb, ok = setup
    sel = ok[bb]
    if not sel.any():
        return t, 0
    t = t.copy()
    sub = t[sel]
    x, y = sub[:, :, 0].ravel(), sub[:, :, 1].ravel()
    inn = shapely.contains_xy(Rin, x, y)
    if not inn.any():
        return t, 0
    sl = shapely.shortest_line(rb, shapely.points(x[inn], y[inn]))
    c0 = shapely.get_coordinates(shapely.get_point(sl, 0))
    x, y = x.copy(), y.copy()
    x[inn], y[inn] = c0[:, 0], c0[:, 1]
    sub[:, :, 0], sub[:, :, 1] = x.reshape(-1, 3), y.reshape(-1, 3)
    t[sel] = sub
    return t, int(inn.sum())


def add_buildings(ke, kn, k, roof_mat, road_mask, road_poly=None):
    b = dict(lod2.parse(ke, kn))
    if len(b["centers"]) == 0:
        return {}
    # Trenn-/Brandwände (LoD2 ClosureSurface): schließen Lücken zu niedrigeren Nachbarn
    cl = lod2.closures(ke, kn)
    b["wall_cl"] = np.zeros(len(b["walls"]), bool)
    if len(cl["walls"]):
        b["walls"] = np.vstack([b["walls"], cl["walls"]])
        b["wall_bid"] = np.concatenate([b["wall_bid"], cl["wall_bid"]])
        b["wall_cl"] = np.concatenate([b["wall_cl"], np.ones(len(cl["walls"]), bool)])
    import parkdecks                            # Parkdeck – Dach entfällt, Wände enden unter der Platte
    b = parkdecks.adjust_building(ke, kn, b)
    b = tunnels.adjust_building(ke, kn, b)      # Hauswände über Tunnelfahrbahnen öffnen (Gaisberg West)
    # Brücken/Verkehrsbauwerke (53001_*) baut bridges.py, nicht als Gebäude
    is_struct = np.char.startswith(b["func"].astype(str), "53001")
    # Die Tiefburg ist in LoD2 zusätzlich als massiver, ca. 45 m breiter
    # Bauwerksblock mit einem geschlossenen Dach über dem Hof enthalten.
    # Nur die unplausible Dachfläche entfernen; die Wände bleiben erhalten.
    c = b["centers"]
    import alte_bruecke                    # LoD2-Block des Brückentors ersetzt das eigene Modell
    is_struct = is_struct | alte_bruecke.lod2_mask(ke, kn, c)
    import feuerwache                      # Feuerwachen kommen als eigenes Modell (feuerwache.kn5)
    is_struct = is_struct | feuerwache.lod2_mask(ke, kn, c)
    import tuerme                          # Türme/Schornsteine kommen als Drehkörper (tuerme.kn5)
    is_struct = is_struct | tuerme.lod2_mask(ke, kn, c)
    import hauptbahnhof                    # Hauptbahnhof Heidelberg kommt als eigenes Modell (hauptbahnhof.kn5)
    is_struct = is_struct | hauptbahnhof.lod2_mask(ke, kn, c)
    import sandsteinbau                    # Stadthalle + Universitätsbibliothek (sandsteinbau.kn5)
    is_struct = is_struct | sandsteinbau.lod2_mask(ke, kn, c)
    import schloss_mannheim, wasserturm    # Schloss Mannheim und Wasserturm als eigene Modelle
    is_struct = is_struct | schloss_mannheim.lod2_mask(ke, kn, c) | wasserturm.lod2_mask(ke, kn, c)
    import sap_arena                       # SAP Arena als eigenes Modell (sap_arena.kn5)
    is_struct = is_struct | sap_arena.lod2_mask(ke, kn, c)
    import steinsberg                      # Steinsbergschule Sinsheim als eigenes Modell (steinsberg.kn5)
    is_struct = is_struct | steinsberg.lod2_mask(ke, kn, c)
    import burgen                          # Strahlenburg + Schauenburg als eigenes Modell (burgen.kn5)
    is_struct = is_struct | burgen.lod2_mask(ke, kn, np.asarray(c))
    import feldparkplatz                   # Schuppen auf dem Parkplatz im Handschuhsheimer Feld
    is_struct = is_struct | feldparkplatz.lod2_mask(ke, kn, np.asarray(c))
    import pforte                          # Pforte Kirschnerstraße kommt als eigenes Modell (pforte.kn5)
    is_struct = is_struct | pforte.lod2_mask(ke, kn, np.asarray(c))
    import weisser_stein                   # Aussichtsturm als eigenes Modell
    is_struct = is_struct | weisser_stein.lod2_mask(ke, kn, np.asarray(c))
    is_struct = is_struct | _lod2_bridge_mask(ke, kn, b)        # Brücken als „Gebäude“ (Hirschhorn)
    import orte_roads                       # Kleinbauten/veraltete LoD2-Körper in neuen Ortsfahrbahnen
    is_struct = is_struct | orte_roads.gebaeude_weg(ke, kn, b)
    import schleuse_guttenbach              # LoD2-Schleusenkörper (geschlossene 15-m-Mauer) entfällt
    is_struct = is_struct | schleuse_guttenbach.lod2_mask(ke, kn, b)
    import schleusen                        # übrige LoD2-Schleusenkörper (Ringmauern) entfallen
    is_struct = is_struct | schleusen.lod2_mask(ke, kn, b)
    slab = np.zeros(len(c), dtype=bool)
    if (ke, kn) == (477, 5475):
        slab = ((c[:, 0] > 477245) & (c[:, 0] < 477255) &
                (c[:, 1] > 5475100) & (c[:, 1] < 5475110) &
                (b["func"].astype(str) == "51007_1400"))
    if is_struct.any():
        kw = ~is_struct[b["wall_bid"]]
        kr = ~is_struct[b["roof_bid"]]
        b["walls"], b["wall_bid"], b["wall_cl"] = b["walls"][kw], b["wall_bid"][kw], b["wall_cl"][kw]
        b["roofs"], b["roof_bid"] = b["roofs"][kr], b["roof_bid"][kr]
        if len(b["walls"]) == 0:
            return {}
    # An den Brücken aus roads.BRIDGE_FIX (B 37/B 45 Hirschhorn) führt das hessische LoD2 Brückenränder
    # und Pfeiler als gewöhnliche Gebäude (31001_2000/_9998): lange Wandzüge vom Fluss bis zur Fahrbahn. Wand- und
    # Dachflächen, die ganz im Brückenkorridor liegen, entfallen – Deck, Brüstung und Pfeiler baut bridges.py.
    bz = _bridge_fix_zone()
    if bz is not None and bz.intersects(shapely.box(ke * 1000 - 300, kn * 1000 - 300, ke * 1000 + 1300, kn * 1000 + 1300)):
        kw = ~shapely.contains_xy(bz, b["walls"][:, :, 0].ravel(), b["walls"][:, :, 1].ravel()).reshape(-1, 3).all(1)
        b["walls"], b["wall_bid"], b["wall_cl"] = b["walls"][kw], b["wall_bid"][kw], b["wall_cl"][kw]
        if len(b["roofs"]):
            kr = ~shapely.contains_xy(bz, b["roofs"][:, :, 0].ravel(), b["roofs"][:, :, 1].ravel()).reshape(-1, 3).all(1)
            b["roofs"], b["roof_bid"] = b["roofs"][kr], b["roof_bid"][kr]
        if len(b["walls"]) == 0:
            return {}
    if slab.any():
        keep = ~slab[b["roof_bid"]]
        b["roofs"], b["roof_bid"] = b["roofs"][keep], b["roof_bid"][keep]
    can = b["func"].astype(str) == "51009_1610"
    can_ground = None
    if can.any() and len(b["walls"]):
        can_ground = np.full(len(c), np.inf)
        np.minimum.at(can_ground, b["wall_bid"], b["walls"][:, :, 2].min(1))
        kw = ~can[b["wall_bid"]]
        b["walls"], b["wall_bid"], b["wall_cl"] = b["walls"][kw], b["wall_bid"][kw], b["wall_cl"][kw]
    e0, n0 = ke * 1000, kn * 1000
    # Wände: Unterkante 1,5 m in den Boden verlängern (Geländeglättung kaschieren)
    W = b["walls"].copy()
    bid = b["wall_bid"]
    zmin = np.full(len(b["centers"]), np.inf)
    np.minimum.at(zmin, bid, W[:, :, 2].min(1))
    low = W[:, :, 2] < (zmin[bid][:, None] + 0.05)
    W[:, :, 2] -= low * 1.5
    tc = _tunnel_cover()
    if not tc.is_empty and tc.intersects(shapely.box(e0 - 50, n0 - 50, e0 + 1050, n0 + 1050)):
        # über flachen Tunneln (z. B. Schlossbergtunnel): Wände enden über dem Röhrendach
        wx, wy, wz = W[:, :, 0].ravel(), W[:, :, 1].ravel(), W[:, :, 2].ravel().copy()
        inn = shapely.contains_xy(tc.buffer(1.0), wx, wy)
        if inn.any():
            wz[inn] = np.maximum(wz[inn], tunnels.roof_z(wx[inn], wy[inn]) - 0.1)
            W[:, :, 2] = wz.reshape(-1, 3)
    nb = len(b["centers"])
    zmax = np.full(nb, -np.inf)
    np.maximum.at(zmax, bid, b["walls"][:, :, 2].max(1))
    cats, colors, gf = building_styles(ke, kn, b, zmin, zmax)
    # Landmarken-Scans (landmarks.py) ersetzen die Optik dieser Gebäude; Kollision bleibt
    hid = _landmark_hidden(ke, kn)
    if hid:
        hid = np.array([i for i in hid if i < nb], int)
        cats[hid], gf[hid] = "hidden", False
    import freileitung                     # Freileitungsmasten kommen als Gittermasten (freileitung.kn5)
    _fm = freileitung.lod2_mask(b)
    if _fm.any():
        cats[_fm], gf[_fm] = "hidden", False
        W = freileitung.kollision(b, W)

    # Laden-Erdgeschoss abtrennen
    zcut = np.where(gf[bid], zmin[bid] + facades.GF_H, -np.inf)
    lo, lo_src, hi, hi_src = clip_tris(W, zcut)
    parts = [(lo, lo_src, True), (hi, hi_src, False)]

    # Kollision nur für Gebäude nahe der Straße
    dist = ndimage.distance_transform_edt(~road_mask) if road_mask.any() else np.full(road_mask.shape, 1e9)
    c = b["centers"]
    ci = np.clip((c[:, 0] - e0).astype(int), 0, 999)
    ri = np.clip((n0 + 1000 - c[:, 1]).astype(int), 0, 999)
    near = dist[ri, ci] < WALL_PHYSICS_DIST
    import ns_burgen                       # Burgen Neckarsteinach mit Kollision (nur mit Schalter)
    near |= ns_burgen.kollision(c)
    push = _wall_push_setup(W, bid, nb, road_poly)
    n_push = 0

    fn = np.cross(W[:, 1] - W[:, 0], W[:, 2] - W[:, 0])
    hd_all = np.stack([-fn[:, 1], fn[:, 0]], 1)
    hd_all /= np.maximum(np.linalg.norm(hd_all, axis=1, keepdims=True), 1e-9)
    groups = {}
    for tris, src, is_gf in parts:
        if len(tris) == 0:
            continue
        bb = bid[src]
        cat = np.where(is_gf, np.where(cats[bb] == "math", "mathgf", "shopgf"), cats[bb])
        # Brandwände: Putz ohne Fenster in Hausfarbe (Sondertypen wie castle/hidden/burg* behalten ihr Material)
        cl_t = b["wall_cl"][src] & np.isin(cat, ["res", "office", "industrial", "shopgf", "lab", "math", "mathgf",
                                                  "parking", "barn"])
        cat = np.where(cl_t, "plain", cat)
        # Feste Reihenfolge für Material-IDs, Fassaden und die gemeinsame 1WALL-Gruppe.
        keys = set(zip(cat.tolist(), colors[bb].tolist(), near[bb].tolist()))
        for key in sorted(keys):
            sel = (cat == key[0]) & (colors[bb] == key[1]) & (near[bb] == key[2])
            groups.setdefault(key, []).append((tris[sel], src[sel], is_gf))
    out = {}
    for (cat, col, phys), lst in groups.items():
        t = np.vstack([x[0] for x in lst])
        src = np.concatenate([x[1] for x in lst])
        isg = np.concatenate([np.full(len(x[0]), x[2]) for x in lst])
        if cat == "hidden":                      # nur Kollision, Optik kommt aus landmarks.kn5
            if phys:
                tp, m_ = _wall_push(t, bid[src], push)
                n_push += m_
                P = to_ac(tp[:, :, 0].ravel(), tp[:, :, 1].ravel(), tp[:, :, 2].ravel())
                k.add_mesh("1WALL", P, np.arange(len(P)).reshape(-1, 3), "concrete", normals=_flat_normals(P),
                           cast_shadows=False, visible=True, renderable=False, group=f"1WALL_{k.root_name}")
            continue
        bw, fh = facades.CATS[cat]
        bb = bid[src]
        base = zmin[bb] + np.where(gf[bb] & ~isg, facades.GF_H, 0.0)
        hd = hd_all[src]
        u = ((t[:, :, :2] - [e0, n0]) * hd[:, None, :]).sum(2) / bw
        v = -(t[:, :, 2] - base[:, None]) / (facades.GF_H if cat in ("shopgf", "mathgf") else fh)
        uv = np.stack([u, v], 2).reshape(-1, 2).astype(np.float32)
        mat = facades.ensure_material(k, cat, col)
        P = to_ac(t[:, :, 0].ravel(), t[:, :, 1].ravel(), t[:, :, 2].ravel())
        idx = np.arange(len(P)).reshape(-1, 3)
        Nf = _flat_normals(P)
        # Optik: ein Mesh je Material und 2-km-Block
        k.add_mesh(f"walls_{cat}_{col}", P, idx, mat, normals=Nf, uv=uv, lod_out=BUILDING_LOD_OUT,
                   group=f"walls_{k.root_name}_{cat}_{col}")
        # Kollision: unsichtbar, ein Mesh je Block
        if phys:
            tp, m_ = _wall_push(t, bb, push)      # Kollision aus der Fahrbahn an deren Rand
            n_push += m_
            Pc = P if m_ == 0 else to_ac(tp[:, :, 0].ravel(), tp[:, :, 1].ravel(), tp[:, :, 2].ravel())
            k.add_mesh("1WALL", Pc, idx, "concrete", normals=Nf if m_ == 0 else _flat_normals(Pc), cast_shadows=False,
                       visible=True, renderable=False, group=f"1WALL_{k.root_name}")
        out["walls"] = out.get("walls", 0) + len(t)
    out["shops"] = int(gf.sum())
    if n_push:
        out["wand_aus_fahrbahn"] = n_push
    vis = cats[b["roof_bid"]] != "hidden"
    b["roofs"], b["roof_bid"] = b["roofs"][vis], b["roof_bid"][vis]
    Rf = b["roofs"]
    if len(Rf):
        # Historische Dachflächen des Burghauses und Mauerkronen gesondert texturieren.
        roof_cat = np.full(len(Rf), "aerial", dtype="U12")
        roof_cat[cats[b["roof_bid"]] == "burgwall"] = "burgwall"
        roof_cat[cats[b["roof_bid"]] == "burghouse"] = "burgroof"
        import ns_burgen                   # Burghöfe Neckarsteinach auf Geländehöhe (nur mit Schalter)
        ns_burgen.dach(ke, kn, b, cats, roof_cat)
        # statt Luftbild
        # Ziegel in der je Gebäude gemessenen Luftbildfarbe, flache Flächen Kies/Bitumen (daecher.py).
        import daecher
        ae = roof_cat == "aerial"
        dach_uv = np.zeros((len(Rf) * 3, 2), np.float32)
        if ae.any():
            dkind, duv, _ = daecher.flaechen(Rf[ae], b["roof_bid"][ae], _dop_image(ke, kn), e0, n0)
            roof_cat = roof_cat.astype("U24")
            roof_cat[ae] = dkind
            ns_burgen.dach_farbe(Rf, roof_cat)     # Burgdächer Neckarsteinach dunkel (nur mit Schalter)
            dach_uv[np.repeat(ae, 3)] = duv
        for kind in np.unique(roof_cat):
            rr = Rf[roof_cat == kind]
            P = to_ac(rr[:, :, 0].ravel(), rr[:, :, 1].ravel(), rr[:, :, 2].ravel())
            if kind.startswith(("ziegel_", "flach_")):
                uv = dach_uv[np.repeat(roof_cat == kind, 3)]
                mat = daecher.material(k, kind)
            else:
                uv = ((rr[:, :, :2].reshape(-1, 2) - [e0, n0]) / 4.0).astype(np.float32)
                mat = facades.ensure_material(k, kind, 13)
            k.add_mesh(f"roof_{kind}_{ke}_{kn}", P, np.arange(len(P)).reshape(-1, 3), mat,
                       normals=_flat_normals(P), uv=uv.astype(np.float32), lod_out=BUILDING_LOD_OUT,
                       group=f"roof_{kind}_{ke}_{kn}")
        out["roofs"] = len(Rf)
    import ns_burgen                       # Zinnen, Schildmauer, Rundtürme der Burgen (nur mit Schalter)
    n_burg = ns_burgen.extra(k, ke, kn, b, to_ac, _flat_normals, BUILDING_LOD_OUT, k.root_name)
    if n_burg:
        out["nsburg"] = n_burg
    if can_ground is not None:
        out["ueberdachungen"] = add_canopies(k, ke, kn, b, np.where(can)[0], can_ground)
    return out


def _col_box(c, half, z0, z1):
    x, y = c
    V = np.array([[x + a * half, y + b_ * half, z] for z in (z0, z1) for a, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    T = np.array([(0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)])
    return V, T


CANOPY_ROAD_CLEAR = 0.6   # m über den Fahrbahnrand hinaus frei von Vordach-Stützen


def _on_road(p):
    """True, wenn der Punkt auf einer Fahrbahn (Achse ± w/2 + CANOPY_ROAD_CLEAR) liegt."""
    if "tree" not in _W:
        return False
    pt = shapely.Point(float(p[0]), float(p[1]))
    for j in _W["tree"].query(pt.buffer(12.0)):
        r = _W["roads"][j]
        if r["line"].distance(pt) < r["w"] / 2 + CANOPY_ROAD_CLEAR:
            return True
    return False


def add_canopies(k, ke, kn, b, ids, ground):
    """Überdachungen (Tankstellen-, Bahnsteigdächer, Carports): Dachunterseite sichtbar + Stützen mit Kollision."""
    Rf, rb = b["roofs"], b["roof_bid"]
    UV, UT, CV, CT, n_u, n_c, cnt = [], [], [], [], 0, 0, 0
    n_skip = 0
    for i in ids:
        rr = Rf[rb == i]
        if len(rr) == 0 or not np.isfinite(ground[i]):
            continue
        cnt += 1
        low = rr.copy()
        low[:, :, 2] -= 0.06
        UV.append(low[:, ::-1].reshape(-1, 3))                 # Unterseite (nach unten sichtbar)
        UT.append(np.arange(len(low) * 3).reshape(-1, 3) + n_u)
        n_u += len(low) * 3
        zlo = float(rr[:, :, 2].min())
        if zlo - ground[i] < 1.8:
            continue
        try:
            fp = shapely.union_all([shapely.Polygon(t[:, :2]).buffer(0.05) for t in rr])
            mrr = np.array(fp.minimum_rotated_rectangle.exterior.coords)[:4]
        except (shapely.errors.GEOSException, ValueError, AttributeError):
            continue
        cen = mrr.mean(0)
        pts = []
        for a_, b_ in zip(mrr, np.roll(mrr, -1, axis=0)):
            L = np.linalg.norm(b_ - a_)
            m = max(1, int(np.ceil(L / 7.0)))
            for q in range(m):
                p = a_ + (b_ - a_) * q / m
                d = cen - p
                pts.append(p + d / max(np.linalg.norm(d), 1e-6) * 0.4)
        for p in pts:
            if not shapely.contains_xy(fp, p[0], p[1]):
                continue
            if _on_road(p):                                # keine Stütze in der Fahrbahn (Schlossbergtunnel)
                n_skip += 1
                continue
            V, T = _col_box(p, 0.11, ground[i] - 0.5, zlo)
            CV.append(V)
            CT.append(T + n_c)
            n_c += len(V)
    if UV:
        V = np.vstack(UV)
        k.add_mesh(f"canopy_under_{ke}_{kn}", to_ac(V[:, 0], V[:, 1], V[:, 2]), np.vstack(UT), "concrete",
                   lod_out=600.0, cast_shadows=False, group=f"canopy_under_{k.root_name}")
    if CV:
        V = np.vstack(CV)
        k.add_mesh(f"1WALL_canopy_{ke}_{kn}", to_ac(V[:, 0], V[:, 1], V[:, 2]), np.vstack(CT), "concrete",
                   lod_out=600.0, cast_shadows=True, group=f"1WALL_canopy_{k.root_name}")
    if n_skip:
        STUETZEN_WEG[(ke, kn)] = n_skip
    return cnt


STUETZEN_WEG = {}


TRACK_W = {"gravel": 2.6, "asphalt": 3.0}
TRACK_SMOOTH = 2.0        # m Glättung des Höhenmodells unter Feld-/Waldwegen
_TRACKS = None
_TRACK_WID = None         # Breite je Weg (0 = TRACK_W), gefüllt von _tracks()


def _tracks():
    """Feld-/Waldwege (osm_tracks.py -> data/osm/tracks.pkl): (STRtree, Linien, asphaltiert?)."""
    global _TRACKS
    if _TRACKS is None:
        import pickle
        p = BUILD.parent / "data" / "osm" / "tracks.pkl"
        ws = pickle.load(open(p, "rb")) if p.exists() else []
        pp = p.with_name("park_paths.pkl")              # Parkwege (parks.py wege), eigene Breite "w"
        if pp.exists():
            ws = ws + pickle.load(open(pp, "rb"))
        import inf_wege                                 # Zwischenwege im Neuenheimer Feld (inf_wege.py)
        ws = ws + inf_wege.wege()
        import rallye                                   # Rallye-Strecken als breiter Schotterstreifen (rallye.py)
        ws = ws + rallye.wege()
        import feldwege                                 # befestigte Feldwege sind jetzt Straßen, Erdwege neu
        _fw = feldwege.strassen_ids()
        ws = [w for w in ws if w.get("id") not in _fw] + feldwege.erdwege()
        ws = [w for w in ws if len(w["xy"]) >= 2 and not w.get("bridge")]
        from config import OST2_ACTIVE                  # Genauigkeitsgrenze Ost Stufe 2 (ost2_grenze.py)
        if OST2_ACTIVE:
            import ost2_grenze
            ws = ost2_grenze.wege_kappen(ws)
        lines = [shapely.LineString(w["xy"]) for w in ws]
        global _TRACK_WID
        _TRACK_WID = np.array([float(w.get("w") or 0.0) for w in ws])
        hard = ("asphalt", "concrete", "paved", "concrete:plates", "concrete:lanes", "paving_stones")
        asph = np.array([w.get("tracktype") == "grade1" or w.get("surface") in hard for w in ws], bool)
        _TRACKS = (STRtree(lines) if lines else None, lines, asph)
    return _TRACKS


def _track_polys(tb, paved):
    """-> (Schotterfläche, Asphaltfläche) der Wege in der Kachel, ohne Fahrbahn/Gehweg."""
    tree, lines, asph = _tracks()
    empty = shapely.Polygon()
    if tree is None:
        return empty, empty
    idx = tree.query(tb.buffer(5))
    if len(idx) == 0:
        return empty, empty
    block = paved.buffer(0.4) if not paved.is_empty else None
    # Der Puffer kann am Zentimeterraster eine Selbstüberschneidung
    # bilden (463_5464). Nur reparierte Flächen sind als Aussparung relevant.
    if block is not None and not block.is_valid:
        block = shapely.make_valid(block, method="structure", keep_collapsed=False)

    def mk(sel, w):
        g = [shapely.buffer(lines[i], (_TRACK_WID[i] or w) / 2, quad_segs=2,
                            cap_style="round" if _TRACK_WID[i] else "flat") for i in idx if sel(i)]
        if not g:
            return empty
        u = shapely.set_precision(shapely.make_valid(shapely.union_all(g).intersection(tb)), 0.01)
        if block is not None:
            u = shapely.make_valid(u).difference(block)
        u = _clean(shapely.make_valid(u), 3.0)
        return shapely.set_precision(u, 0.01) if not u.is_empty else empty
    TA = mk(lambda i: asph[i], TRACK_W["asphalt"])
    TG = mk(lambda i: not asph[i], TRACK_W["gravel"])
    if not TA.is_empty and not TG.is_empty:
        TG = _clean(shapely.set_precision(TG.difference(TA.buffer(0.2)), 0.01), 3.0)
    return TG, TA


_TCOV = None


_BFIX = False


def _bridge_fix_zone():
    """Korridor der Wege aus roads.BRIDGE_FIX (11 m beidseits der Achse: Bauwerk ~12 m breit + Achsversatz) oder None."""
    global _BFIX
    if _BFIX is False:
        import roads as R
        rl = _W.get("roads") or R.load_roads()
        ls = [r["line"].buffer(11.0) for r in rl if r["id"] in R.BRIDGE_FIX]
        _BFIX = shapely.unary_union(ls) if ls else None
        if _BFIX is not None:
            shapely.prepare(_BFIX)
    return _BFIX


_LBR = None
LOD2_BRUECKE_FUNC = ("31001_9998", "31001_2000")


def _lod2_bridge_mask(ke, kn, b):
    """LoD2 führt manche Brücken als gewöhnliches Gebäude (31001_9998/_2000). In Hirschhorn
    stand so eine Wand 0,5 m hoch quer über der Schönbrunner Straße (Brücke 353671944). Gebäude dieser Funktionen, deren
    Grundriss zu >= 60 % im Korridor einer OSM-Brücke liegt (halbe Breite + 2 m) UND eine Fahrbahn berührt, entfallen –
    Deck, Brüstung und Pfeiler baut bridges.py. Prüfung über alle Kacheln am 2.12.: trifft nur dieses eine Gebäude."""
    global _LBR
    nb = len(b["centers"])
    mask = np.zeros(nb, bool)
    cand = np.isin(b["func"].astype(str), LOD2_BRUECKE_FUNC)
    if not cand.any():
        return mask
    if _LBR is None:
        import roads as R
        rl = _W.get("roads") or R.load_roads()
        z = shapely.union_all([r["line"].buffer(r["w"] / 2 + 2.0, cap_style="flat") for r in rl if r["bridge"]])
        tree = STRtree([r["line"] for r in rl if not r["bridge"] and not r.get("tunnel")])
        flat = [r for r in rl if not r["bridge"] and not r.get("tunnel")]
        shapely.prepare(z)
        _LBR = (z, tree, flat)
    zone, tree, flat = _LBR
    for i in np.flatnonzero(cand):
        w = b["walls"][b["wall_bid"] == i]
        if len(w) == 0:
            continue
        fp = shapely.MultiPoint(w[:, :, :2].reshape(-1, 2)).convex_hull
        if fp.area < 1 or fp.intersection(zone).area / fp.area < 0.6:
            continue
        if any(fp.intersects(flat[j]["line"].buffer(flat[j]["w"] / 2, cap_style="flat")) for j in tree.query(fp)):
            mask[i] = True
    return mask


def _tunnel_cover():
    """Fläche der bedeckten Tunnelstücke (tunnels.init muss gelaufen sein)."""
    global _TCOV
    if _TCOV is None:
        _TCOV = tunnels.cover_polygon()
    return _TCOV


_PZONE = None


def _portal_zone():
    global _PZONE
    if _PZONE is None:
        _PZONE = tunnels.portal_zone()
    return _PZONE


_TZONE = None


def _tunnel_zone():
    global _TZONE
    if _TZONE is None:
        _TZONE = tunnels.zone_polygon()
    return _TZONE


# Über der Ausnahme-Röhre zeigt
# das DGM an beiden Portalen eine Kerbe (Gleis 146719505 bis 152,0, Gütergleis 146721841 bis 151,1 statt 154,0 m Damm-
# krone); die Gleise folgten ihr und lagen abgesenkt. Gleise in der Zone (Bedeckung + GLEIS_ZONE m) laufen jetzt linear
# zwischen Ein- und Austritt der Zone (roadf dort; Gleisenden in der Zone: mindestens GLEIS_KRONE_Q-Perzentil aller
# Gleispunkte der Zone), nie unter dem Röhrendach. Das Gelände neben dem Gleis wird zum Schotterfuß hin angehoben
# (Krone - 0,45 bis rails.BALLAST_BOT, dann 1:1 fallend), nicht auf/an der offenen Fahrbahn.
GLEIS_ZONE = 18.0         # m; 8 m reichte nicht: Zonenrand lag noch in der Kerbe (Endhöhen 151,1/152,5), ab 16 m alle ~154,0
GLEIS_NAH = 3.0          # m: Punkte so nah an einem Gleisstück bekommen die Kronenhöhe
GLEIS_KRONE_Q = 75
GLEIS_FAHRBAHN_ABSTAND = 1.0


def _gleis_krone(tb, roadf):
    """-> (Zone, [(Gleisstück, z Anfang, z Ende)]) für die Ausnahme-Tunnel in/nahe der Kachel oder None."""
    if not RAILCTX:
        return None
    az = [shapely.buffer(tunnels.R.TUNNEL_COVER[i], GLEIS_ZONE) for i in tunnels.MIN_LEN_AUSNAHME
          if i in tunnels.R.TUNNEL_COVER]
    az = shapely.union_all(az) if az else shapely.Polygon()
    if az.is_empty or not az.intersects(tb.buffer(PAD)):
        return None
    teile = []
    for i in RAILCTX["rail_tree"].query(az):
        r = RAILCTX["rails"][i]
        if r["tunnel"] or r["bridge"]:
            continue
        g = r["line"].intersection(az)
        teile += [q for q in getattr(g, "geoms", [g]) if q.geom_type == "LineString" and q.length > 0.5]
    if not teile:
        return az, []
    alle = np.vstack([shapely.get_coordinates(shapely.line_interpolate_point(q, np.arange(0.0, q.length, 1.0)))
                      for q in teile])
    krone = float(np.percentile(roadf(alle[:, 0], alle[:, 1]), GLEIS_KRONE_Q))
    rand = az.boundary
    out = []
    for q in teile:
        c = np.array([q.coords[0], q.coords[-1]])
        zc = np.asarray(roadf(c[:, 0], c[:, 1]), float)
        innen = shapely.distance(rand, shapely.points(c)) > 0.5
        zc = np.where(innen, np.maximum(zc, krone), zc)
        out.append((q, float(zc[0]), float(zc[1])))
    return az, out


def _gleis_krone_z(gk, x, y):
    """-> (Kronenhöhe je Punkt (NaN = kein Gleis nah), Abstand zum nächsten Gleisstück)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = np.full(len(x), np.nan)
    d = np.full(len(x), np.inf)
    if gk is None or not gk[1]:
        return z, d
    pts = shapely.points(x, y)
    for q, za, zb in gk[1]:
        dq = shapely.distance(q, pts)
        m = dq < d
        if m.any():
            t = shapely.line_locate_point(q, pts[m]) / max(q.length, 1e-6)
            z[m] = za + (zb - za) * t
            d[m] = dq[m]
    z[d > GLEIS_NAH + rails.BALLAST_BOT + 2.0] = np.nan
    return z, d


_PAVED = None


def _paved_extra_for(area):
    """Zusätzliche Asphaltflächen (data/osm/paved_extra.wkb, paved.py) im Bereich `area` oder None."""
    global _PAVED
    if _PAVED is None:
        p = BUILD.parent / "data" / "osm" / "paved_extra.wkb"
        g = shapely.from_wkb(p.read_bytes()) if p.exists() else shapely.Polygon()
        parts = [q for q in polys(g) if q.area > 1.0]
        # zusätzliche öffentlich zugängliche Parkflächen am Königstuhl.
        p = BUILD.parent / "data" / "osm" / "koenigstuhl_paved.wkb"
        if p.exists():
            parts.extend(q for q in polys(shapely.from_wkb(p.read_bytes())) if q.area > 1.0)
        # Drift-Gelände am Hockenheimring (drift.py pad)
        p = BUILD.parent / "data" / "osm" / "drift_paved.wkb"
        if p.exists():
            parts.extend(q for q in polys(shapely.from_wkb(p.read_bytes())) if q.area > 1.0)
        # Erweiterung Bonfeld/A-6-Korridor (bonfeld_layers.py)
        p = BUILD.parent / "data" / "osm" / "bonfeld_paved.wkb"
        if p.exists():
            parts.extend(q for q in polys(shapely.from_wkb(p.read_bytes())) if q.area > 1.0)
        # Nord-Erweiterung Weinheim–Laudenbach (nord_layers.py), nur nördlich N 5486
        p = BUILD.parent / "data" / "osm" / "nord_paved.wkb"
        if p.exists():
            parts.extend(q for q in polys(shapely.from_wkb(p.read_bytes())) if q.area > 1.0)
        # Ost-Erweiterung Neckartal/Eberbach (ost_layers.py), nur mit AC_OST=1
        from config import OST_ACTIVE
        p = BUILD.parent / "data" / "osm" / "ost_paved.wkb"
        if OST_ACTIVE and p.exists():
            parts.extend(q for q in polys(shapely.from_wkb(p.read_bytes())) if q.area > 1.0)
        # Ost Stufe 2 (ost2_layers.py), nur mit AC_OST2=1
        from config import OST2_ACTIVE
        p = BUILD.parent / "data" / "osm" / "ost2_paved.wkb"
        if OST2_ACTIVE and p.exists():
            parts.extend(q for q in polys(shapely.from_wkb(p.read_bytes())) if q.area > 1.0)
        # eben befestigte Flächen (flat_areas.py: Skatepark unter der Ernst-Walz-Brücke)
        import flat_areas
        parts.extend(q for q in polys(flat_areas.paved()) if q.area > 1.0)
        # Stift Neuburg – Parkplätze und Wendeflächen (stift_neuburg.py)
        p = BUILD.parent / "data" / "osm" / "peterstal_paved.wkb"     # Bus-Wendefläche Ortsausgang Peterstal
        if p.exists():
            parts.extend(q for q in polys(shapely.from_wkb(p.read_bytes())) if q.area > 1.0)
        p = BUILD.parent / "data" / "osm" / "stift_paved.wkb"
        if p.exists():
            parts.extend(q for q in polys(shapely.from_wkb(p.read_bytes())) if q.area > 1.0)
        p = BUILD.parent / "data" / "osm" / "inf_paved.wkb"           # Fußgängerflächen Neuenheimer Feld (inf_wege.py)
        if p.exists():
            parts.extend(q for q in polys(shapely.from_wkb(p.read_bytes())) if q.area > 1.0)
        import steinsberg                                             # Parkplätze Steinsbergschule
        parts.extend(q for q in polys(steinsberg.paved()) if q.area > 1.0)
        import rastanlagen                                            # Parkflächen der Autobahn-Rastanlagen
        parts.extend(q for q in polys(rastanlagen.paved() or shapely.Polygon()) if q.area > 1.0)
        p = BUILD.parent / "data" / "osm" / "feuerwache_paved.wkb"    # Höfe der Feuerwachen (feuerwache.py)
        if p.exists():
            parts.extend(q for q in polys(shapely.from_wkb(p.read_bytes())) if q.area > 1.0)
        # ausgerundete Einmündungen (ecken.py)
        p = BUILD.parent / "data" / "osm" / "ecken_paved.wkb"
        if p.exists():
            parts.extend(q for q in polys(shapely.from_wkb(p.read_bytes())) if q.area > 0.5)
        import weisser_stein                                          # Gipfelparkplatz
        parts.extend(q for q in polys(weisser_stein.paved()) if q.area > 1.0)
        if OST2_ACTIVE:                                               # Genauigkeitsgrenze Ost Stufe 2
            import ost2_grenze
            parts = ost2_grenze.flaechen_kappen(parts)
        _PAVED = (STRtree(parts) if parts else None, parts)
    tree, parts = _PAVED
    if tree is None:
        return None
    idx = tree.query(area, predicate="intersects")
    if len(idx) == 0:
        return None
    try:
        return shapely.union_all([parts[i] for i in idx]).intersection(area)
    except shapely.errors.GEOSException:
        return None


_DETAIL = None


def _dop_image(ke, kn):
    """Luftbild der Kachel: 4096 px (20-cm-Bild, data/dop_hi), 2048 px im Kern/Detailkorridor, sonst 1024."""
    global _DETAIL
    hi = BUILD.parent / "data" / "dop_hi" / f"{ke}_{kn}.jpg"
    if hi.exists():
        return Image.open(hi).convert("RGB")
    if _DETAIL is None:
        import json
        p = BUILD.parent / "data" / "osm" / "detail_tiles.json"
        _DETAIL = {tuple(t) for t in json.loads(p.read_text())} if p.exists() else set()
    sharp = (ke, kn) in CORE_TILES or (ke, kn) in _DETAIL or (ke, kn) in DOP_2048_EXTRA
    import ns_burgen                       # Burg-Kacheln Neckarsteinach 0,5 m/px (nur mit Schalter)
    sharp = sharp or ns_burgen.dop_2048(ke, kn)
    import steinsberg                       # Baustelle Steinsbergschule im Luftbild übermalt
    return steinsberg.dop_patch(ke, kn, dop_tile(ke, kn, 2048 if sharp else 1024))


# bebaute Kacheln
# (>= 150 LoD2-Gebäude) um Philippsburg, Oberhausen-Rheinhausen und Waghäusel mit 2048 statt 1024 px (0,5 m/px)
DOP_2048_EXTRA = {(460, 5452), (460, 5453), (460, 5454), (461, 5452), (461, 5453), (461, 5457), (461, 5458),
                  (462, 5455), (462, 5456), (462, 5457), (462, 5458), (463, 5452), (463, 5454), (463, 5455),
                  (463, 5456), (464, 5452), (464, 5453), (464, 5454), (464, 5455), (464, 5459), (491, 5456)}


_LM_HIDDEN = None


def _landmark_hidden(ke, kn):
    """LoD2-Gebäude-Indizes der Kachel, die ein Landmarken-Scan ersetzt (data/landmarks/*_ids.json)."""
    global _LM_HIDDEN
    if _LM_HIDDEN is None:
        import json
        _LM_HIDDEN = {}
        for p in (BUILD.parent / "data" / "landmarks").glob("*_ids.json"):
            for e, n, i in json.loads(p.read_text()):
                _LM_HIDDEN.setdefault((e, n), []).append(i)
    return _LM_HIDDEN.get((ke, kn), [])


_POIS = None


def _pois():
    global _POIS
    if _POIS is None:
        import pickle
        p = BUILD.parent / "data" / "osm" / "pois.pkl"
        d = pickle.load(open(p, "rb")) if p.exists() else dict(pois=np.zeros((0, 2)), colours=[])
        cols = [(shapely.from_wkb(w), facades.parse_osm_colour(c)) for w, c in d["colours"]]
        cols = [(g, c) for g, c in cols if c is not None]
        _POIS = dict(pois=d["pois"], col_geoms=[g for g, _ in cols], col_idx=np.array([c for _, c in cols]),
                     col_tree=STRtree([g for g, _ in cols]))
    return _POIS


def _measured_colors(ke, kn):
    p = BUILD.parent / "data" / "mapillary" / "colors" / f"{ke}_{kn}.npz"
    if not p.exists():
        return {}
    d = np.load(p)
    return dict(zip(d["bid"].tolist(), d["rgb"].tolist()))


def _fassaden_treffer(gebaeude, flaechen):
    """Je Gebäude gewinnt der erste Eintrag der OSM-Quelle, unabhängig vom Suchbaum."""
    order = np.lexsort((flaechen, gebaeude))
    ids = gebaeude[order]
    unique, first = np.unique(ids, return_index=True)
    return unique, flaechen[order[first]]


def building_styles(ke, kn, b, zmin, zmax):
    """-> Typ, Farbindex, Laden-EG je Gebäude."""
    nb = len(b["centers"])
    cg = [facades.category(f) for f in b["func"]]
    cats = np.array([c for c, _ in cg], dtype="U12")
    gf = np.array([g for _, g in cg], bool)
    h = zmax - zmin
    cats[(h < 3.2) & (cats == "res")] = "plain"
    # Läden aus OSM: Punkt in Dachfläche
    P = _pois()
    c = b["centers"]
    if len(P["pois"]) and len(b["roofs"]):
        e0, n0 = ke * 1000, kn * 1000
        pp = P["pois"]
        m = (pp[:, 0] >= e0 - 50) & (pp[:, 0] < e0 + 1050) & (pp[:, 1] >= n0 - 50) & (pp[:, 1] < n0 + 1050)
        if m.any():
            roofs2d = shapely.polygons(b["roofs"][:, :, :2])
            tree = STRtree(roofs2d)
            pi, ti = tree.query(shapely.points(pp[m]), predicate="intersects")
            hit = np.unique(b["roof_bid"][ti])
            ok = np.isin(cats[hit], ["res", "office"])
            gf[hit[ok]] = True
    gf &= h >= facades.GF_H + 2.5
    # Farben: Mapillary-Messung > OSM building:colour > Standard je Typ
    colors = np.array([facades.default_color(cats[i], i * 7919 + ke * 31 + kn) for i in range(nb)])
    if P["col_geoms"]:
        pi, gi = P["col_tree"].query(shapely.points(c), predicate="within")
        pi, gi = _fassaden_treffer(pi, gi)
        colors[pi] = P["col_idx"][gi]
    for i, rgb in _measured_colors(ke, kn).items():
        if i < nb and cats[i] not in ("church", "barn", "parking", "castle"):
            colors[i] = facades.nearest_color(rgb)
    colors[cats == "church"] = 13
    # Schlösser/Burgen: Türme (51001) im Umkreis von 150 m gehören dazu; alles roter Sandstein
    cas = cats == "castle"
    if cas.any():
        tw = np.array([str(f).startswith("51001") for f in b["func"]])
        d = np.hypot(c[:, None, 0] - c[None, cas, 0], c[:, None, 1] - c[None, cas, 1]).min(1)
        cats[tw & (d < 150)] = "castle"
        colors[cats == "castle"] = 13
    colors = np.array([facades.display_color(c) for c in colors])
    if (ke, kn) == (477, 5475):
        # LoD2-Gebäudeteile der Tiefburg: Mauerwerk und Ritterhaus.
        inside = ((c[:, 0] > 477225) & (c[:, 0] < 477255) &
                  (c[:, 1] > 5475088) & (c[:, 1] < 5475125))
        fort = inside & np.isin(b["func"].astype(str), ["51009_1610", "51007_1400"])
        house = inside & (b["func"].astype(str) == "31001_3038")
        cats[fort], colors[fort], gf[fort] = "burgwall", 13, False
        cats[house], colors[house], gf[house] = "burghouse", 1, False
    # Lokale Landmarken: amtliche Geometrie behalten, Fassaden gezielt anpassen.
    # Mathematikon (Bauteile an der Berliner Straße, zusammengefasst in LoD2).
    math = ((c[:, 0] > 476455) & (c[:, 0] < 476480) &
            (c[:, 1] > 5474035) & (c[:, 1] < 5474070) & (h > 15))
    math |= ((c[:, 0] > 476445) & (c[:, 0] < 476475) &
             (c[:, 1] > 5473900) & (c[:, 1] < 5473930) & (h > 15))
    cats[math], colors[math] = "math", 1
    # Technologiepark INF 582/583: Laborbauten statt fensterloser Industriefassaden.
    lab = ((c[:, 0] > 476440) & (c[:, 0] < 476475) &
           (c[:, 1] > 5474400) & (c[:, 1] < 5474490) & (h > 8))
    cats[lab], colors[lab], gf[lab] = "lab", 6, False
    import stift_neuburg                   # Klosterbezirk Stift Neuburg – Putzfassaden statt Büro/Laden
    stift_neuburg.styles(ke, kn, c, cats, colors, gf)
    import burgen                          # Burggasthof Strahlenburg – Putzfassade
    burgen.styles(ke, kn, c, cats, colors, gf)
    import ns_burgen                       # Neckarsteinach, vier Burgen (nur mit Schalter)
    ns_burgen.styles(ke, kn, b, cats, colors, gf)
    import altstadt                        # einzelne Wahrzeichen (Putz mit Sandsteingliederung, Kirchenfarben)
    altstadt.styles(ke, kn, c, cats, colors, gf)
    return cats, colors, gf


def clip_tris(T, zc):
    """Teilt Dreiecke an waagrechter Ebene z = zc (je Dreieck) -> (unten, src, oben, src)."""
    z = T[:, :, 2]
    below = (z <= zc[:, None] + 1e-6).all(1)
    above = (z >= zc[:, None] - 1e-6).all(1)
    lo, lo_s, hi, hi_s = [T[below]], [np.where(below)[0]], [T[above & ~below]], [np.where(above & ~below)[0]]
    for i in np.where(~below & ~above)[0]:
        for keep_below, out, outs in ((True, lo, lo_s), (False, hi, hi_s)):
            poly = []
            tri = T[i]
            for j in range(3):
                a, bpt = tri[j], tri[(j + 1) % 3]
                ina = (a[2] <= zc[i]) if keep_below else (a[2] >= zc[i])
                inb = (bpt[2] <= zc[i]) if keep_below else (bpt[2] >= zc[i])
                if ina:
                    poly.append(a)
                if ina != inb:
                    t = (zc[i] - a[2]) / (bpt[2] - a[2])
                    poly.append(a + (bpt - a) * t)
            for j in range(1, len(poly) - 1):
                out.append(np.array([[poly[0], poly[j], poly[j + 1]]]))
                outs.append(np.array([i]))
    cat = lambda L, d: np.concatenate(L) if L else np.zeros(d)  # noqa: E731
    return (cat(lo, (0, 3, 3)), cat(lo_s, 0).astype(int), cat(hi, (0, 3, 3)), cat(hi_s, 0).astype(int))


def _flat_normals(P):
    t = P.reshape(-1, 3, 3)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return np.repeat(n, 3, axis=0).astype(np.float32)


def _pier_avoid(w):
    """Fahrbahnen und Gleise (ebenerdig) unter der Brücke."""
    area = w["line"].buffer(w.get("w", 5) + 5)
    geoms = [shapely.buffer(o["line"], o["w"] / 2 + 1.0) for o in
             (_W["roads"][i] for i in _W["tree"].query(area)) if not o["bridge"]]
    if RAILCTX:
        geoms += [shapely.buffer(o["line"], 2.5) for o in
                  (RAILCTX["rails"][i] for i in RAILCTX["rail_tree"].query(area))
                  if not o["bridge"] and o is not w]
    return shapely.union_all(geoms) if geoms else None


_WATER = None


def _waters():
    global _WATER
    if _WATER is None:
        import pickle
        p = BUILD.parent / "data" / "bdlm" / "vegwater.pkl"
        ws = pickle.load(open(p, "rb"))["waters"] if p.exists() else []
        geoms = [shapely.make_valid(shapely.from_wkb(w)) for w, _, _ in ws]
        _WATER = (STRtree(geoms) if geoms else None, geoms, [h for _, h, _ in ws])
    return _WATER


def add_water(ke, kn, tb, ground, k):
    import mapbox_earcut as earcut
    tree, geoms, hs = _waters()
    if tree is None:
        return 0
    e0, n0 = ke * 1000, kn * 1000
    n = 0
    import schleusen                             # Schleusenkammern mit eigenem Pegel
    jobs = []
    for i in tree.query(tb):
        part = geoms[i].intersection(tb)
        import neckar_pegel                      # feste Pegel je Stauhaltung (Neckar, Ost Stufe 2)
        stuecke = [t for p0 in polys(part) for t in neckar_pegel.zerlegen(p0)]
        stuecke = schleusen.wasser_teilen(stuecke, lambda q, h=hs[i]: _water_z(q, ground, h))
        jobs += [(poly, zfix, hs[i]) for poly, zfix in stuecke]
    jobs = schleusen.angleichen(tb, jobs, lambda q, h: _water_z(q, ground, h))
    jobs += [(poly, zfix, float("nan")) for poly, zfix in schleusen.wasser_kammern(tb)]
    if True:
        for poly, zfix, h_amtl in jobs:
            if poly.area < 20:
                continue
            poly = shapely.segmentize(shapely.set_precision(poly, 0.05), 25.0)
            rings = [np.array(poly.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in poly.interiors]
            pts = np.vstack(rings)
            ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
            tri = earcut.triangulate_float64(pts, ends).reshape(-1, 3)
            if len(tri) == 0:
                continue
            # alle Dreiecke CCW von oben
            a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
            cw = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) < 0
            tri[cw] = tri[cw][:, ::-1]
            # Wasserspiegel: amtliche Höhe, sonst unteres Drittel des Geländes in der Fläche
            zs = ground(pts[:, 0], pts[:, 1])
            zw = h_amtl if h_amtl == h_amtl else float(np.percentile(zs, 30))
            zw = max(zw, float(np.percentile(zs, 10))) + 0.08
            if zfix is not None:
                zw = zfix
            P = to_ac(pts[:, 0], pts[:, 1], np.full(len(pts), zw))
            uv = ((pts - [e0, n0]) / 20.0).astype(np.float32)
            k.add_mesh(f"water_{ke}_{kn}_{n}", P, tri, "water", uv=uv,
                       normals=np.tile(np.float32([0, 1, 0]), (len(P), 1)), cast_shadows=False,
                       lod_out=WATER_LOD_OUT, group=f"water_{k.root_name}")
            n += 1
    return n


def _water_z(poly, ground, h):
    """Spiegelhöhe einer Wasserfläche genau wie in add_water (für schleusen.wasser_teilen
    und schleusen.angleichen: Spiegel der Nachbarflächen im Umriss der entfernten Schleusenkörper)."""
    poly = shapely.segmentize(shapely.set_precision(poly, 0.05), 25.0)
    rings = [np.array(poly.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in poly.interiors]
    pts = np.vstack(rings)
    zs = ground(pts[:, 0], pts[:, 1])
    zw = h if h == h else float(np.percentile(zs, 30))
    return max(zw, float(np.percentile(zs, 10))) + 0.08


DECK_TER_CLEAR = 0.10    # Gelände mindestens so tief unter einem Brückendeck


def _terrain_below_decks(V, z, sel, cand):
    """Unter
    flachen Brücken (Deck etwa auf Geländehöhe) ragte das Gelände (1GRASS, mit Physik) bis 17 cm durch das Deck –
    das Auto fuhr auf dem Gras statt auf der Brücke. Geländepunkte im Deckumriss höchstens Deck − DECK_TER_CLEAR."""
    ii = np.nonzero(sel)[0]
    n = 0
    if not len(ii):
        return z, n
    for r in cand:
        if not r["bridge"] or r.get("deck") or r.get("tunnel"):
            continue
        _, bxy, bz, _ = bridges.profile(r)
        if len(bxy) < 2:
            continue
        poly = shapely.buffer(shapely.LineString(bxy), r["w"] / 2 + 0.3, cap_style="flat")
        x0, y0, x1, y1 = poly.bounds
        cand_i = ii[(V[ii, 0] >= x0) & (V[ii, 0] <= x1) & (V[ii, 1] >= y0) & (V[ii, 1] <= y1)]
        if not len(cand_i):
            continue
        jj = cand_i[shapely.contains_xy(poly, V[cand_i, 0], V[cand_i, 1])]
        if not len(jj) or z[jj].max() <= bz.min() - DECK_TER_CLEAR:
            continue
        cap = bridges.z_at(r, V[jj, :2]) - DECK_TER_CLEAR
        hi = z[jj] > cap
        if hi.any():
            if n == 0:
                z = z.copy()
            z[jj[hi]] = cap[hi]
            n += int(hi.sum())
    return z, n


def _parapet_block(w, zfun):
    """Geländerpunkte, die auf einer anderen Fahrbahn auf Deckhöhe (±1,5 m) stehen – ebenerdige
    Anschlüsse und parallele Brücken (z. B. B 535 über A 5: zwei Überbauten, deren Decks sich überlappen)."""
    from scipy.spatial import cKDTree
    area = w["line"].buffer(w.get("w", 5) + 8)
    others = [o for o in (_W["roads"][i] for i in _W["tree"].query(area))
              if o["id"] != w["id"] and not o["tunnel"]]
    ground = [o for o in others if not o["bridge"]]
    decks = []
    for o in others:
        if o["bridge"]:
            _, bxy, bz, _ = bridges.profile(o)
            dw = o["w"] + (1.0 if o["hw"].startswith("motorway") else 0.6)
            poly = shapely.buffer(shapely.LineString(bxy), dw / 2 + 0.1, cap_style="flat")
            shapely.prepare(poly)
            decks.append((poly, cKDTree(bxy), bz))
    if RAILCTX:                                      # bündige Straßenbahn-Decks zählen wie Fahrbahn
        import rail_bridge_fix
        for o in (RAILCTX["rails"][i] for i in RAILCTX["rail_tree"].query(area)):
            if o is w or not o["bridge"] or o["tunnel"] or o["line"].length <= 4:
                continue
            _, bxy, bz, _ = bridges.profile(o)
            if not rail_bridge_fix.FLUSH.get(o["id"]):
                continue
            poly = shapely.buffer(shapely.LineString(bxy), 2.3 + 0.1, cap_style="flat")
            shapely.prepare(poly)
            decks.append((poly, cKDTree(bxy), bz))
    gpoly = shapely.union_all([shapely.buffer(o["line"], o["w"] / 2 + 0.3) for o in ground]) if ground else None
    if gpoly is not None:
        shapely.prepare(gpoly)
    if gpoly is None and not decks:
        return None

    def f(xy, z):
        bad = np.zeros(len(xy), bool)
        if gpoly is not None:
            inside = shapely.contains_xy(gpoly, xy[:, 0], xy[:, 1])
            if inside.any():
                zo = np.asarray(zfun(xy[:, 0], xy[:, 1]), float)
                bad |= inside & (np.abs(zo - z) < 1.5)
        for poly, tree, bz in decks:
            inside = shapely.contains_xy(poly, xy[:, 0], xy[:, 1])
            if inside.any():
                bad |= inside & (np.abs(bz[tree.query(xy)[1]] - z) < 1.5)
        return bad
    return f


def add_bridge(k, w, deck_w, e0, n0, deck_mat, tag, deck_physics=True, zfun=None):
    g = bridges.geometry(w, deck_w, avoid=_pier_avoid(w),
                         par_block=_parapet_block(w, zfun) if zfun is not None else None)
    import alte_bruecke                    # Alte Brücke Heidelberg als Sandstein-Bogenbrücke
    is_alte = w.get("id") == alte_bruecke.WAY
    if is_alte:
        deck_mat = alte_bruecke.deck_material(k)
    V, T = g["deck"]
    uv = ((V[:, :2] - [e0, n0]) / ROAD_UV).astype(np.float32)
    blk = k.root_name
    k.add_mesh(f"br_{tag}", to_ac(V[:, 0], V[:, 1], V[:, 2]), T, deck_mat, uv=uv, cast_shadows=False,
               lod_out=BRIDGE_DECK_LOD_OUT, group=f"1ROAD_br_{blk}" if deck_physics else f"deck_br_{blk}")
    if deck_physics and len(V) >= 4:
        # Übergangsplatte 3 m über jedes Brückenende hinaus, 3 cm unter Deckhöhe. Schließt den Spalt
        # zwischen Zufahrt und Deck (Zufahrt endet seit roads.make_road_z-Kappe exakt am Brückenende; steile
        # Randdreiecke werden dort zu Stützwänden). Liegt unter der Zufahrt, trägt nur, wo deren Fläche fehlt.
        n = len(V) // 2
        Lp, Rp = V[:n], V[n:]
        EV, ET = [], []
        for (l0, l1, r0, flip) in ((Lp[0], Lp[1], Rp[0], False), (Lp[-1], Lp[-2], Rp[-1], True)):
            d = l0 - l1
            # A6 über L599: Die linke Radspur der nördlichen Zufahrt liegt noch
            # sieben Meter hinter dem OSM-Deckende über der unteren Fahrbahn.
            length = 12.0 if w["id"] in (45784665, 45784667, 24417816, 24417818) else 3.0
            import underpass_auto            # Plattenlänge aus data/underpass_auto.json
            length = underpass_auto.slab_length(w["id"], length)
            d = d / max(np.linalg.norm(d[:2]), 1e-9) * length
            d[2] = np.clip(d[2], -0.25, 0.25)
            # fällt die Zufahrt steiler ab als die Platte, ragte deren Ende als Stufe über die Fahrbahn
            # (Alte Brücke Süd 37 cm). Dann endet die Platte 12 cm unter dem Profil der Zufahrt (deren Rand liegt durch Quergefälle tiefer).
            zr = bridges.approach_z(w, not flip, length)
            if zr is not None and l0[2] + d[2] - zr > 0.08:
                d[2] = zr - 0.09 - l0[2]
            q = np.array([l0, r0, r0 + d, l0 + d]) - [0, 0, 0.03]
            o = len(EV)
            EV += list(q)
            ET += [(o, o + 2, o + 1), (o, o + 3, o + 2)] if not flip else [(o, o + 1, o + 2), (o, o + 2, o + 3)]
        EV, ET = np.array(EV), np.array(ET)
        fn = np.cross(EV[ET[:, 1]] - EV[ET[:, 0]], EV[ET[:, 2]] - EV[ET[:, 0]])
        ET[fn[:, 2] < 0] = ET[fn[:, 2] < 0][:, ::-1]                    # Oberseite nach oben
        uve = ((EV[:, :2] - [e0, n0]) / ROAD_UV).astype(np.float32)
        k.add_mesh(f"br_{tag}_platte", to_ac(EV[:, 0], EV[:, 1], EV[:, 2]), ET, deck_mat, uv=uve, cast_shadows=False,
                   lod_out=BRIDGE_DECK_LOD_OUT, group=f"1ROAD_br_{blk}")
    import theodor_heuss                   # Theodor-Heuss-Brücke – Brüstung, Überbau und Pfeiler
    if theodor_heuss.owns(w):              # kommen aus build/theodor_heuss.kn5 (python theodor_heuss.py)
        return
    import ernst_walz                      # Ernst-Walz-Brücke ebenso (build/ernst_walz.kn5)
    if ernst_walz.owns(w):
        return
    if is_alte:                            # Steinkörper, Brüstung, Denkmäler, Brückentor statt Betonüberbau
        alte_bruecke.build(k, w, deck_w, e0, n0, to_ac, _pier_avoid(w))
        return
    bridge_mat = facades.ensure_material(k, 'burgwall', 13) if str(tag) == '230769447' else 'concrete'
    for part, phys in (("parapet", True), ("structure", False), ("piers", True)):
        if g[part] is None:
            continue
        V, T = g[part]
        P = to_ac(V[:, 0], V[:, 1], V[:, 2])
        uv = (np.column_stack([(V[:, 0] - e0) + (V[:, 1] - n0), V[:, 2]]) / 3.0).astype(np.float32)
        k.add_mesh(f"bridge_{tag}", P, T, bridge_mat, uv=uv, lod_out=2000.0, group=f"bridge_{blk}")
        if phys:
            k.add_mesh(f"brwall_{tag}", P, T, "concrete", cast_shadows=False, visible=True,
                       renderable=False, group=f"1WALL_{blk}")


def _global_ground(r):
    xs, ys = r["xy"][:, 0], r["xy"][:, 1]
    return Field(xs.min() - 20, ys.min() - 20, xs.max() + 20, ys.max() + 20, smooth=1.5)


def bridge_sides(v, w):
    """Brüstung (0,9 m) links/rechts und 1,2 m tiefe Deckkante."""
    L, R = v[0::2], v[1::2]
    n = len(L)
    out_v, out_t = [], []

    def strip(a, b, flip):
        base = sum(len(x) for x in out_v)
        out_v.append(np.vstack([a, b]))
        for i in range(n - 1):
            p, q, r_, s = base + i, base + i + 1, base + n + i, base + n + i + 1
            out_t.extend([(p, q, s), (p, s, r_)] if not flip else [(p, s, q), (p, r_, s)])

    up = np.array([0, 0, 0.9])
    dn = np.array([0, 0, -1.2])
    strip(L, L + up, False)
    strip(L, L + up, True)
    strip(R, R + up, False)
    strip(R, R + up, True)
    strip(L + dn, L, False)
    strip(R + dn, R, True)
    # Unterseite
    strip(L + dn, R + dn, True)
    return np.vstack(out_v), np.array(out_t)


def common_materials(k):
    k.add_texture("concrete.dds", textures.concrete_dds())
    imp = BUILD.parent / "data" / "import_assets"
    if (imp / "asphalt.dds").exists() and (imp / "asphalt_nm.dds").exists():
        # Asphalt mit Normal-Map (aus der DrivEarth-Bibliothek)
        k.add_texture("asphalt.dds", (imp / "asphalt.dds").read_bytes())
        k.add_texture("asphalt_nm.dds", (imp / "asphalt_nm.dds").read_bytes())
        k.add_material("road", "ksPerPixelNM",
                       {"ksAmbient": 0.42, "ksDiffuse": 0.42, "ksSpecular": 0.10, "ksSpecularEXP": 25.0,
                        "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": "asphalt.dds", "txNormal": "asphalt_nm.dds"})
    else:
        k.add_texture("asphalt.dds", textures.asphalt_dds())
        k.add_material("road", "ksPerPixel",
                       {"ksAmbient": 0.42, "ksDiffuse": 0.42, "ksSpecular": 0.08, "ksSpecularEXP": 20.0,
                        "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": "asphalt.dds"})
    k.add_material("concrete", "ksPerPixel",
                   {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.0, "ksSpecularEXP": 1.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                   {"txDiffuse": "concrete.dds"})
    runde_style.add_materials(k, imp)                   # road_rk, kerb_rk
    k.add_texture("island.dds", textures.flat_dds((104, 106, 108)))
    k.add_material("island", "ksPerPixel",
                   {"ksAmbient": 0.42, "ksDiffuse": 0.42, "ksSpecular": 0.05, "ksSpecularEXP": 15.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "island.dds"})
    de2 = imp / "de2"
    if (de2 / "gravel_road.dds").exists():                  # Schotterweg (zweiter DrivEarth-Export)
        k.add_texture("gravel_road.dds", (de2 / "gravel_road.dds").read_bytes())
        k.add_texture("gravel_road_nm.dds", (de2 / "gravel_road_nm.dds").read_bytes())
        k.add_material("track_gravel", "ksPerPixelNM",
                       {"ksAmbient": 0.42, "ksDiffuse": 0.45, "ksSpecular": 0.03, "ksSpecularEXP": 10.0,
                        "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": "gravel_road.dds", "txNormal": "gravel_road_nm.dds"})
    else:
        k.add_texture("gravel_road.dds", textures.flat_dds((150, 140, 122)))
        k.add_material("track_gravel", "ksPerPixel",
                       {"ksAmbient": 0.42, "ksDiffuse": 0.45, "ksSpecular": 0.0, "ksSpecularEXP": 1.0,
                        "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "gravel_road.dds"})
    rails.materials(k)
    k.add_texture("water.dds", textures.flat_dds((52, 70, 74)))
    k.add_material("water", "ksPerPixel",
                   {"ksAmbient": 0.35, "ksDiffuse": 0.3, "ksSpecular": 0.6, "ksSpecularEXP": 60.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "water.dds"})
    k.add_texture("gutter.dds", textures.gutter_dds())                # Rinnstein, Granit-Bordstein
    k.add_material("gutter", "ksPerPixel",
                   {"ksAmbient": 0.42, "ksDiffuse": 0.42, "ksSpecular": 0.0, "ksSpecularEXP": 1.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "gutter.dds"}, blend=1, depth=1)
    k.add_texture("granite.dds", textures.granite_dds())
    k.add_material("curb", "ksPerPixel",
                   {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.05, "ksSpecularEXP": 15.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "granite.dds"})
    k.add_texture("sidewalk.dds", textures.sidewalk_dds())
    k.add_material("sidewalk", "ksPerPixel",
                   {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.02, "ksSpecularEXP": 5.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                   {"txDiffuse": "sidewalk.dds"})
    k.add_texture("paint.dds", textures.flat_dds((235, 235, 228)))
    # Mit glatter Normale (0,1,0) trifft das flache Scheinwerferlicht die Farbe fast streifend -> kaum
    # diffuses Licht, während die Normal-Map des Asphalts es einfängt. Die Markierung bekommt deshalb dieselbe
    # Normal-Map (Körnung der Fahrbahn), mehr Diffus- und einen breiten Glanzanteil (Ersatz für die Reflexperlen).
    if (imp / "asphalt_nm.dds").exists():
        k.add_material("paint", "ksPerPixelNM",
                       {"ksAmbient": 0.5, "ksDiffuse": 0.62, "ksSpecular": 0.22, "ksSpecularEXP": 12.0,
                        "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": "paint.dds", "txNormal": "asphalt_nm.dds"})
    else:
        k.add_material("paint", "ksPerPixel",
                       {"ksAmbient": 0.5, "ksDiffuse": 0.5, "ksSpecular": 0.1, "ksSpecularEXP": 15.0,
                        "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": "paint.dds"})


FAR_LOD_IN = 450.0      # Fernstufe ab 450 m zur Blockmitte (überlappt Detail, liegt 2 m tiefer)
FAR_DROP = 2.0


def build_far_only(ke, kn, outdir):
    """Nur-Fern-Datei eines Blocks für Layouts: grobes Gelände, befahrbar (GRASS), ohne Absenkung."""
    k = KN5(f"faronly_{ke}_{kn}")
    add_far_block(k, ke, kn, drop=0.0, name=f"1GRASS_far_{ke}_{kn}", lod_in=0.0)
    path = outdir / f"far_{ke}_{kn}.kn5"
    k.write(path)
    return path


def _far_canopy(ke, kn, x, y, road_zone):
    """In der Fernstufe Waldflächen um die Kronenhöhe anheben (nDOM),
    damit Hänge aus der Distanz bewaldet wirken. Nahe Straßen (road_zone) bleibt das Gelände unten."""
    import trees
    from rasterio import transform as rtf
    lift = np.zeros(len(x))
    for de in (0, 1):
        for dn in (0, 1):
            te, tn = ke + de, kn + dn
            sel = (x >= te * 1000) & (x <= te * 1000 + 1000) & (y >= tn * 1000) & (y <= tn * 1000 + 1000)
            if not sel.any():
                continue
            nd = geo._raw_tile(te, tn, "ndom")
            if nd is None:
                continue
            tf = rtf.from_origin(te * 1000, tn * 1000 + 1000, 1, 1)
            fm = trees._forest_mask(te, tn, tf)
            if not fm.any():
                continue
            can = ndimage.gaussian_filter(np.clip(np.nan_to_num(nd, nan=0.0), 0, 35) * fm, 6) * 0.85
            frac = ndimage.gaussian_filter(fm.astype(np.float32), 6)
            can = np.where(frac > 0.05, can / np.maximum(frac, 0.05), 0) * np.clip(frac * 2, 0, 1)
            cc = np.clip((x[sel] - te * 1000).astype(int), 0, 999)
            rr = np.clip((tn * 1000 + 1000 - y[sel]).astype(int), 0, 999)
            lift[sel] = np.maximum(lift[sel], can[rr, cc])
    if road_zone is not None:
        lift[road_zone] = 0.0
    return lift


def add_far_block(k, ke, kn, drop=None, name=None, lod_in=None):
    """Fernstufe eines 2x2-km-Blocks: ein Mesh, Luftbild-Atlas 1024 px (2 m/px)."""
    e0, n0 = ke * 1000, kn * 1000
    atlas = Image.new("RGB", (1024, 1024), (96, 110, 80))
    for de in (0, 1):
        for dn in (0, 1):
            im = dop_tile(ke + de, kn + dn, 512)
            if im is not None:
                atlas.paste(im, (de * 512, (1 - dn) * 512))
    tex = f"far_{ke}_{kn}.dds"
    k.add_texture(tex, dds_bc1(atlas))
    mat = f"far_{ke}_{kn}"
    k.add_material(mat, "ksPerPixel",
                   {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.0, "ksSpecularEXP": 1.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": tex})
    g = np.arange(0, 2001, FAR_GRID, dtype=np.float64)
    gx, gy = np.meshgrid(e0 + g, n0 + g)
    f = Field(e0 - 40, n0 - 40, e0 + 2040, n0 + 2040, smooth=1.0)
    gz = f(gx.ravel(), gy.ravel()) - (FAR_DROP if drop is None else drop)
    # In Hanglagen läge das 25-m-Raster sonst über der Fahrbahn (gemessen bis 7,5 m): nahe Straßen das
    # Minimum des Geländes im Umkreis einer Rasterzelle nehmen -> Fernstufe bleibt sicher darunter.
    roads_, tree_ = _W.get("roads"), _W.get("tree")
    m = None
    if roads_ is not None:
        near = [roads_[i] for i in tree_.query(box(e0, n0, e0 + 2000, n0 + 2000).buffer(60))
                if not roads_[i]["tunnel"]]
        if near:
            zone = shapely.union_all([shapely.buffer(r["line"], r["w"] / 2 + FAR_GRID * 1.5) for r in near])
            m = shapely.contains_xy(zone, gx.ravel(), gy.ravel())
            if m.any():
                lo = ndimage.minimum_filter(np.nan_to_num(f.a, nan=1e9), size=int(2 * FAR_GRID) + 1)
                cc = np.clip(np.rint(gx.ravel() - f.x0 - 0.5).astype(int), 0, lo.shape[1] - 1)
                rr = np.clip(np.rint(f.ytop - gy.ravel() - 0.5).astype(int), 0, lo.shape[0] - 1)
                zmin = lo[rr, cc] - 1.0
                gz = np.where(m & (zmin < gz), zmin, gz)
    # Die Kronen-Anhebung lag über 95 % der Feld-/Waldwege (bis 27 m, Messung
    # build/perf/far_wege.py). Asphaltierte Wege (grade1 / fester Belag, gebaut als 1ROAD_trk) bekommen dieselbe Schneise
    # wie Straßen; Schotterwege bleiben unter den Kronen (sonst wäre der Fernwald voller Schneisen).
    ttree, tlines, tasph = _tracks()
    if ttree is not None:
        ti = [i for i in ttree.query(box(e0, n0, e0 + 2000, n0 + 2000).buffer(60)) if tasph[i]]
        if ti:
            tzone = shapely.union_all([shapely.buffer(tlines[i], 1.5 + FAR_GRID * 1.5) for i in ti])
            wm = shapely.contains_xy(tzone, gx.ravel(), gy.ravel())
            if wm.any():
                lo = ndimage.minimum_filter(np.nan_to_num(f.a, nan=1e9), size=int(2 * FAR_GRID) + 1)
                cc = np.clip(np.rint(gx.ravel() - f.x0 - 0.5).astype(int), 0, lo.shape[1] - 1)
                rr = np.clip(np.rint(f.ytop - gy.ravel() - 0.5).astype(int), 0, lo.shape[0] - 1)
                zmin = lo[rr, cc] - 1.0
                gz = np.where(wm & (zmin < gz), zmin, gz)
                m = wm if m is None else (m | wm)
    # befestigte Zusatzflächen (Parkplätze, Wendeflächen – _paved_extra_for) lagen im Wald bis 22 m
    # unter der Kronen-Anhebung (Königstuhl/Klingenteich, Messung build/perf/far_wo.py) -> wie Straßen freistellen.
    pv = _paved_extra_for(box(e0, n0, e0 + 2000, n0 + 2000).buffer(60))
    if pv is not None and not pv.is_empty:
        pm = shapely.contains_xy(pv.buffer(FAR_GRID * 1.5), gx.ravel(), gy.ravel())
        if pm.any():
            lo = ndimage.minimum_filter(np.nan_to_num(f.a, nan=1e9), size=int(5 * FAR_GRID) + 1)   # weiter als bei Straßen: Flächen liegen eben im Hang
            cc = np.clip(np.rint(gx.ravel() - f.x0 - 0.5).astype(int), 0, lo.shape[1] - 1)
            rr = np.clip(np.rint(f.ytop - gy.ravel() - 0.5).astype(int), 0, lo.shape[0] - 1)
            zmin = lo[rr, cc] - 1.0
            gz = np.where(pm & (zmin < gz), zmin, gz)
            m = pm if m is None else (m | pm)
    import hhr_trasse                        # Schneise des alten Hockenheimrings (sonst Wald über der Bahn)
    hm, hcap = hhr_trasse.far_cap(gx.ravel(), gy.ravel(), FAR_GRID)
    if hm.any():
        gz = np.where(hm, np.minimum(gz, hcap - 1.0), gz)
        m = hm if m is None else (m | hm)
    import rallye                            # Schneise der Rallye-Strecke (sonst Wald-„Hügel“ über dem Weg)
    rm, rcap = rallye.far_cap(gx.ravel(), gy.ravel(), FAR_GRID)
    if rm.any():
        gz = np.where(rm, np.minimum(gz, rcap - 1.0), gz)
        m = rm if m is None else (m | rm)
    tm, tcap = tunnels.far_cap(gx.ravel(), gy.ravel(), FAR_GRID)   # Fernstufe unter die Tunnelröhren
    if tm.any():
        gz = np.where(tm, np.minimum(gz, tcap), gz)
        m = tm if m is None else (m | tm)
    import sichtachsen                       # Sichtschneisen (keine Kronenanhebung)
    sm = sichtachsen.maske(gx.ravel(), gy.ravel(), FAR_GRID)
    if sm.any():
        m = sm if m is None else (m | sm)
    gz = gz + _far_canopy(ke, kn, gx.ravel(), gy.ravel(), m)
    nn = len(g)
    ii = np.arange(nn - 1)
    a = (ii[:, None] * nn + ii[None, :]).ravel()
    far_t = np.concatenate([np.stack([a, a + 1, a + nn + 1], 1), np.stack([a, a + nn + 1, a + nn], 1)])
    uvf = np.stack([(gx.ravel() - e0) / 2000, (n0 + 2000 - gy.ravel()) / 2000], 1).astype(np.float32)
    two = name is None                      # Nur-Fern-Dateien der Layouts (befahrbar) bleiben einstufig
    k.add_mesh(name or f"far_{ke}_{kn}", to_ac(gx.ravel(), gy.ravel(), gz), far_t, mat, uv=uvf,
               lod_in=FAR_LOD_IN if lod_in is None else lod_in, lod_out=FAR2_IN if two else FAR_OUT, cast_shadows=False)
    if two:
        st = FAR2_STEP
        sel = np.arange(0, nn, st)
        Z = np.asarray(gz, np.float64).reshape(nn, nn)[np.ix_(sel, sel)]
        X, Y = gx[np.ix_(sel, sel)], gy[np.ix_(sel, sel)]
        m2 = len(sel)
        i2 = np.arange(m2 - 1)
        a2 = (i2[:, None] * m2 + i2[None, :]).ravel()
        T2 = [np.stack([a2, a2 + 1, a2 + m2 + 1], 1), np.stack([a2, a2 + m2 + 1, a2 + m2], 1)]
        # Schürze: Randpunkte doppelt, FAR2_SKIRT tiefer; beide Drehrichtungen (von innen wie außen sichtbar)
        ring = np.concatenate([np.arange(m2), np.arange(1, m2) * m2 + m2 - 1,
                               (m2 - 1) * m2 + np.arange(m2 - 2, -1, -1), np.arange(m2 - 2, 0, -1) * m2])
        nx = np.arange(len(ring)) + m2 * m2
        r0, r1 = ring, np.roll(ring, -1)
        s0, s1 = nx, np.roll(nx, -1)
        T2 += [np.stack([r0, r1, s1], 1), np.stack([r0, s1, s0], 1), np.stack([r0, s1, r1], 1), np.stack([r0, s0, s1], 1)]
        X2 = np.concatenate([X.ravel(), X.ravel()[ring]])
        Y2 = np.concatenate([Y.ravel(), Y.ravel()[ring]])
        Z2 = np.concatenate([Z.ravel(), Z.ravel()[ring] - FAR2_SKIRT])
        uv2 = np.stack([(X2 - e0) / 2000, (n0 + 2000 - Y2) / 2000], 1).astype(np.float32)
        k.add_mesh(f"far2_{ke}_{kn}", to_ac(X2, Y2, Z2), np.concatenate(T2), mat, uv=uv2,
                   lod_in=FAR2_IN, lod_out=FAR_OUT, cast_shadows=False)


def build_block(ke, kn, roads, tree, outdir):
    k = KN5(f"block_{ke}_{kn}")
    common_materials(k)
    tot = {}
    for de in (0, 1):
        for dn in (0, 1):
            if not tile_exists(ke + de, kn + dn):        # Rechteck oder Erweiterungsblock (config.EXTRA_BLOCKS)
                continue
            s = build_tile(ke + de, kn + dn, roads, tree, k)
            for a, b in s.items():
                tot[a] = tot.get(a, 0) + b
    add_far_block(k, ke, kn)
    path = outdir / f"block_{ke}_{kn}.kn5"
    k.write(path)
    return path, tot


_W = {}


def _init_worker():
    global ORT, JUNC
    roads = load_roads()
    _W["roads"] = roads
    _W["tree"] = STRtree([r["line"] for r in roads])
    p = BUILD.parent / "data" / "bdlm" / "ortslage.wkb"
    ORT = shapely.from_wkb(p.read_bytes()) if p.exists() else shapely.Polygon()
    shapely.prepare(ORT)
    JUNC = markings.junctions(roads)
    runde_style.init(roads, ORT, JUNC)
    bridges.init_ground_ends(roads)
    chains.build(roads)                    # Streckenzug-Profile (Cache, siehe main)
    from kopernikus import join_driveway
    join_driveway(roads)
    tunnels.init(roads)                    # Tunnel: Höhen im Berg + bedeckte Abschnitte
    global NODES, NODE_WAYS, SIG_KD, SIG_PTS
    for i, r in enumerate(roads):
        r["idx"] = i
        for nid in r["nodes"]:
            lst = NODE_WAYS.setdefault(nid, [])
            if not lst or lst[-1] != i:
                lst.append(i)
    import pickle
    rp = BUILD.parent / "data" / "osm" / "rail.pkl"
    if rp.exists():
        rd = pickle.load(open(rp, "rb"))
        NODES = rd["nodes"]
        rl = [r for r in rd["rails"] if len(r["xy"]) >= 2]
        for r in rl:
            r["line"] = shapely.LineString(r["xy"])
            r["w"] = 4.5
        bridges.init_ground_ends(rl)
        RAILCTX.update(rails=rl, rail_tree=STRtree([r["line"] for r in rl]), roads=roads,
                       road_tree=_W["tree"], nodes=NODES, to_ac=to_ac, add_bridge=add_bridge, node_ways=NODE_WAYS)
        import rail_bridge_fix                       # Gleisbrücken (Höhe, Straßenbahn bündig)
        rail_bridge_fix.init(rl, roads, _W["tree"])
    SIG_PTS = np.array([[n["x"], n["y"]] for n in NODES if n["kind"] == "signals"]).reshape(-1, 2)
    from scipy.spatial import cKDTree
    SIG_KD = cKDTree(SIG_PTS) if len(SIG_PTS) else None


def _job(blk, out=None):
    ke, kn = blk
    t0 = time.time()
    if out is None:
        out = BUILD / "kn5"
    try:
        p, s = build_block(ke, kn, _W["roads"], _W["tree"], out)
        return f"{p.name}: {s}  {p.stat().st_size/1e6:.1f} MB  {time.time()-t0:.1f}s"
    except Exception as ex:  # noqa: BLE001
        import traceback
        return f"FEHLER block_{ke}_{kn}: {ex}\n{traceback.format_exc()}"


def select_blocks(arg):
    """Wählt eindeutige Kacheln; Shards werden über alle Rechner identisch verteilt."""
    arg = arg or ["test"]
    if arg[0] == "test":
        blocks = [(475, 5472), (477, 5472), (475, 5474), (477, 5474)]
    elif arg[0] == "all":
        blocks = list(tiles_2km())
    elif arg[0] == "shard":
        if len(arg) not in (3, 4):
            raise ValueError("Aufruf: build.py shard INDEX ANZAHL [WORKER]; INDEX beginnt bei 0")
        index, count = int(arg[1]), int(arg[2])
        if count < 1 or not 0 <= index < count:
            raise ValueError("Shard-Index muss zwischen 0 und ANZAHL - 1 liegen")
        blocks = list(tiles_2km())[index::count]
    else:
        if len(arg) != 2:
            raise ValueError("Aufruf: build.py test | all [WORKER] | shard INDEX ANZAHL [WORKER] | OST NORD")
        blocks = [(int(arg[0]), int(arg[1]))]
    return blocks


def main():
    arg = sys.argv[1:] or ["test"]
    if arg == ["prepare"]:
        _r = load_roads()
        bridges.init_ground_ends(_r)
        chains.build(_r, use_cache=False)
        print(f"Straßenprofile vorbereitet: {chains.CACHE}", flush=True)
        return
    blocks = select_blocks(arg)
    from functools import partial
    import os
    import hd_build_paths as shared
    large = arg[0] in ("all", "shard")
    if large:
        shared.expected(blocks)
        out = shared.start(shared.run_name(os.getenv("HD_BUILD_RUN")), shared.PC if os.name == "nt" else shared.NAS)
    else:
        out = BUILD / "kn5"
        out.mkdir(parents=True, exist_ok=True)
    job = partial(_job, out=out)
    # Streckenzug-Profile einmal zentral berechnen (Bau-Prozesse laden den Cache)
    _r = load_roads()
    bridges.init_ground_ends(_r)
    if arg[0] == "shard" and not chains.CACHE.exists():
        raise SystemExit("Straßenprofile fehlen. Vor parallelem Start einmal 'python build.py prepare' ausführen.")
    # Bei gemeinsamem Speicher darf nur 'prepare' den Profil-Cache schreiben.
    chains.build(_r, use_cache=(arg[0] == "shard"))
    if arg[0] == "shard" and len(arg) == 4:
        workers = int(arg[3])
    elif arg[0] == "all" and len(arg) > 1:
        workers = int(arg[1])
    else:
        workers = 6 if len(blocks) > 4 else 1
    if workers < 1:
        raise ValueError("WORKER muss mindestens 1 sein")
    failures = []
    if workers == 1:
        _init_worker()
        for b in blocks:
            msg = job(b)
            print(msg, flush=True)
            if msg.startswith("FEHLER"):
                failures.append(msg)
    else:
        from multiprocessing import Pool
        with Pool(workers, initializer=_init_worker) as pool:
            for i, msg in enumerate(pool.imap_unordered(job, blocks), 1):
                print(f"[{i}/{len(blocks)}] {msg}", flush=True)
                if msg.startswith("FEHLER"):
                    failures.append(msg)
    if failures:
        raise SystemExit(f"{len(failures)} Blöcke fehlgeschlagen; Ausgabe prüfen.")
    if large:
        shared.finish(out, blocks)


if __name__ == "__main__":
    main()
