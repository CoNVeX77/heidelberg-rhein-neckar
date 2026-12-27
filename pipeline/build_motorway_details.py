"""Autobahn-Ausstattung: Leitpfosten, Leitplanken (kartiert + Mittelstreifen), Laternen -> build/motorway_details.kn5

Umfang:
  * Leitplanke in JEDEM Mittelstreifen (Mittellinie zwischen zwei gegenläufigen Richtungsfahrbahnen von Autobahn und
    Schnellstraße), sofern dort keine kartierte liegt – mit Kollision
  * Leitplanken als plastisches Profil mit Pfosten statt flachem Band
  * Laternen: Doppelausleger-Masten im Mittelstreifen alle LAMP_STEP m, Einzelmasten rechts an Rampen
    (motorway_link) und an Fahrbahnen ohne Mittelstreifen; dazu die in OSM kartierten
  * A-6-Korridor bis Bonfeld (osm_motorway_*.py lesen jetzt beide OSM-Extrakte)
  * Ausfahrten: Baken 300/200/100 m (Zeichen 450) am rechten Rand und blaues Pfeilschild „Ausfahrt“ in der
    Trenninsel – überall, wo ein motorway_link von einer Autobahn abzweigt (ohne Ortsnamen: `destination` fehlt
    in roads.pkl)
Die Fläche/Physik der Blöcke wird nicht geändert. Schalter LAMPS_EVERYWHERE = False: nur kartierte/als beleuchtet
markierte Abschnitte.

python osm_motorway_guardrails.py && python osm_motorway_lights.py && python build_motorway_details.py
"""
import json
from collections import defaultdict

import numpy as np
import shapely

import bridges
import chains
import textures
from build import BASE_H, to_ac
from config import BUILD, ORIGIN_E, ORIGIN_N, OSM_DIR
from geo import sample
from kn5 import KN5
from roads import load_roads, road_profile

SPACING = 50.0
RAIL_HW = {'motorway', 'motorway_link', 'trunk', 'trunk_link', 'primary', 'primary_link', 'secondary',
           'secondary_link', 'tertiary'}
ROAD_MARGIN = 1.25
LAMPS_EVERYWHERE = True     # Autobahn mit Straßenlaternen
LAMP_STEP = 56.0            # m zwischen Masten im Mittelstreifen
LAMP_STEP_SIDE = 44.0       # m zwischen Masten am rechten Rand (Rampen, Fahrbahn ohne Mittelstreifen)
MEDIAN_STEP = 4.0           # m Stützweite der Mittelstreifen-Leitplanke
MEDIAN_MIN, MEDIAN_MAX = 0.7, 14.0     # m zwischen den Fahrbahnrändern
PROFILE = [(0.50, 0.0), (0.585, 0.055), (0.745, 0.055), (0.83, 0.0)]   # Leitplanke: (Höhe, Ausladung je Seite)
# Randleitplanke am rechten Außenrand jeder Autobahn-Fahrbahn, wo keine kartierte liegt. Nicht auf Brücken/in Tunneln,
# nicht an Ein-/Ausfahrten (Rampe näher als w/2+EDGE_CLEAR_LINK oder Abzweigknoten näher als EDGE_JUNCTION) und nicht,
# wo eine andere Fahrbahn/Gasse in der Nähe liegt. Aus: EDGE_RAILS = False.
EDGE_RAILS = True
EDGE_OFF = 1.0              # m Abstand vom Fahrbahnrand
EDGE_STEP = 4.0             # m Stützweite
EDGE_MAPPED_NEAR = 6.0      # m: kartierte Leitplanke rechts innerhalb dieses Abstands -> keine zusätzliche
EDGE_JUNCTION = 60.0        # m um Knoten, an denen ein motorway_link/Zufahrt abzweigt
EDGE_MIN_RUN = 24.0         # m kürzeste Planke
# Mittelleitplanke auf dem Mittel beider Fahrbahnprofile statt auf der Höhe der zufällig nächsten
# (Sinsheim: Profile bis 0,9 m auseinander, Gelände im Mittelstreifen jetzt linear -> Planke sonst bis dz/2 daneben).
MEDIAN_RAIL_MEAN = True
# Kartierte OSM-Leitplanken, die bis 1,5 m in einer Fahrbahn liegen (OSM-Lage ungenau oder
# Fahrbahn durch median_width versetzt), werden quer bis MAPPED_CLEAR hinter den Rand geschoben statt bis 0,2 m im
# Asphalt stehen zu bleiben bzw. ganz zu fehlen. Kollisionskörper ist 0,5 m dick -> Außenkante 0,05 m vor dem Rand.
# Aus: MAPPED_PUSH = False.
MAPPED_PUSH = True
MAPPED_CLEAR = 0.3
MAPPED_PUSH_MAX = 1.5
# Bisher wurden nur Stützpunkte alle ~5 m
# gegen die Fahrbahnen geprüft; eine 5 m breite Rampe passte zwischen zwei Punkte. Jetzt gilt jedes Teilstück als Linie
# (split_runs). Aus: SEGMENT_CHECK = False.
SEGMENT_CHECK = True
SEGMENT_CLEAR = -.5         # m: so tief darf ein Teilstück als Sehne in eine Fahrbahn ragen (Innenkurven), sonst Trennung
SEGMENT_DZ = 2.0            # m: Nebenstraßen zählen nur, wenn sie an der Stelle so nah an der Höhe der Planke liegen
SEGMENT_SKIP = {'footway', 'path', 'cycleway', 'steps', 'pedestrian', 'track', None}
# Die beiden Planken gehören zur Überführung 162492677 (layer=1), die im Wegenetz der Karte fehlt -> ganz weglassen.
DROP_GUARDRAILS = {161955623, 161955625}
# Standardmäßig aus: Planken auf höherer OSM-Ebene stehen nirgends auf Straßen, die sie überqueren
# (level_filter). Nimmt 33 weitere Querstücke zwischen den Fahrbahnen weg; braucht GUARDRAIL_LAYERS in data/osm.
LEVEL_CHECK = False
GUARDRAIL_LAYERS = OSM_DIR / 'motorway_guardrail_layers.json'      # {OSM-ID: layer}, schreibt osm_motorway_guardrails.py


def add_box(parts, material, pos, size):
    x, y, z = pos
    sx, sy, sz = np.asarray(size) / 2
    vertices = np.array([[x-sx,y-sy,z-sz], [x+sx,y-sy,z-sz], [x+sx,y+sy,z-sz], [x-sx,y+sy,z-sz],
                         [x-sx,y-sy,z+sz], [x+sx,y-sy,z+sz], [x+sx,y+sy,z+sz], [x-sx,y+sy,z+sz]])
    tris = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7], [0,1,5],[0,5,4], [2,3,7],[2,7,6],
                     [1,2,6],[1,6,5],[3,0,4],[3,4,7]])
    parts[material].append((vertices, tris))


def cylinder(parts, material, start, end, radius=0.06, sides=6, radius_end=None):
    a, b = np.array(start, float), np.array(end, float)
    direction = b - a
    direction /= np.linalg.norm(direction)
    axis = np.array([0., 1., 0.]) if abs(direction[1]) < .9 else np.array([1., 0., 0.])
    u = np.cross(direction, axis)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)
    angles = np.arange(sides) * 2 * np.pi / sides
    ring = np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v
    vertices = np.vstack((a + ring * radius, b + ring * (radius if radius_end is None else radius_end)))
    t = []
    for i in range(sides):
        j = (i + 1) % sides
        t.extend([(i, j, sides+j), (i, sides+j, sides+i)])
    parts[material].append((vertices, np.array(t)))


def flush(k, parts):
    for material, objects in parts.items():
        vertices, triangles, offset = [], [], 0
        for v, t in objects:
            vertices.append(v)
            triangles.append(t + offset)
            offset += len(v)
        if vertices:
            k.add_mesh(f'hw_{material}', np.vstack(vertices), np.vstack(triangles), material,
                       lod_out=700, cast_shadows=False, group=f'hw_{material}')


def rail_strip(parts, pts):
    """Leitplanke entlang einer Leitlinie (n, 3) in AC-Bodenkoordinaten: beidseitiges Profil + Pfosten."""
    P = np.asarray(pts, float)
    n = len(P)
    if n < 2:
        return
    d = np.gradient(P[:, [0, 2]], axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-d[:, 1], np.zeros(n), d[:, 0]], 1)
    i = np.arange(n - 1)
    for side in (1, -1):
        V = np.vstack([P + nrm * (side * o) + [0, h, 0] for h, o in PROFILE])
        T = []
        for r in range(len(PROFILE) - 1):
            a, b, c, e = r * n + i, r * n + i + 1, (r + 1) * n + i + 1, (r + 1) * n + i
            tri = np.r_[np.c_[a, b, c], np.c_[a, c, e]]
            T.append(tri if side == 1 else tri[:, ::-1])
        parts['guardrail'].append((V, np.vstack(T)))
    for j in range(0, n, 2):
        add_box(parts, 'guardrail', (P[j, 0], P[j, 1] + .3, P[j, 2]), (.1, .62, .1))


def run_line(run):
    """Leitlinie (n, 3) in AC-Koordinaten -> (n, 2) in UTM."""
    return np.column_stack([np.asarray(run)[:, 0] + ORIGIN_E, ORIGIN_N - np.asarray(run)[:, 2]])


def split_runs(runs, roads, height=None):
    """Trennt Leitplanken dort, wo ein TEILSTÜCK (nicht nur ein Stützpunkt) durch eine Fahrbahn läuft.

    roads: Wege mit line, w, hw, bridge, tunnel. Brücken und Tunnel zählen nicht (andere Ebene). height(road, x, y):
    Fahrbahnhöhe für Nebenstraßen (nicht in RAIL_HW), None = zählt nicht. -> (Läufe, [(Weg-ID, x, y)] der Schnitte)"""
    level = [r for r in roads if not r['bridge'] and not r['tunnel'] and r['hw'] not in SEGMENT_SKIP]
    if not level:
        return list(runs), []
    surface = np.array([r['w'] / 2 + SEGMENT_CLEAR for r in level])
    tree = shapely.STRtree([r['line'] for r in level])
    out, cuts = [], []
    for run in runs:
        xy = run_line(run)
        seg = shapely.linestrings(np.stack([xy[:-1], xy[1:]], 1))
        bad = np.zeros(len(seg), bool)
        hit, idx = tree.query(seg, predicate='dwithin', distance=float(surface.max()))
        deep = shapely.distance(seg[hit], tree.geometries[idx]) < surface[idx]
        for s, i in zip(hit[deep], idx[deep]):
            r = level[i]
            x, y = xy[s:s + 2].mean(0)
            if r['hw'] not in RAIL_HW:                      # Gasse neben der Autobahn: nur echte Querung der Achse
                if not seg[s].intersects(r['line']):
                    continue
                z = height(r, x, y) if height else None
                if z is None or abs(z - BASE_H - np.asarray(run)[s:s + 2, 1].mean()) > SEGMENT_DZ:
                    continue
            if not bad[s]:
                cuts.append((r['id'], x, y))
            bad[s] = True
        ends = np.r_[-1, np.flatnonzero(bad), len(seg)]
        out.extend(run[a + 1:b + 1] for a, b in zip(ends[:-1], ends[1:]) if b - a >= 2)
    return out, cuts


def level_filter(line, layer, roads, tree):
    """Prüfung für Planken auf höherer Ebene: -> Funktion(x, y), True = Punkt gehört nicht auf den Boden.

    Eine Planke mit layer > Ebene der Straße, die sie quert, steht auf einer Überführung. Wo die nächste Straße (von der
    sonst die Höhe käme) auf tieferer Ebene quer zur Planke läuft (> 30°), wird keine Planke gesetzt. Abschnitte neben
    der eigenen Fahrbahn vor und hinter dem Bauwerk bleiben."""
    def level(r):
        return int(r.get('layer') or 0)
    crossed = any(True for i in tree.query(line, predicate='intersects')
               if not roads[i]['bridge'] and not roads[i]['tunnel'] and level(roads[i]) < layer)
    if layer <= 0 or not crossed:
        return lambda x, y: False

    def direction(g, p):
        s = g.project(p)
        a, b = g.interpolate(max(0., s - 2)), g.interpolate(min(g.length, s + 2))
        d = np.array([b.x - a.x, b.y - a.y])
        return d / max(np.linalg.norm(d), 1e-9)

    def off(x, y):
        p = shapely.Point(x, y)
        near = [roads[i] for i in tree.query(p, predicate='dwithin', distance=25)]
        if not near:
            return False
        r = min(near, key=lambda r: r['line'].distance(p) - r['w'] / 2)
        return level(r) < layer and abs(direction(r['line'], p) @ direction(line, p)) < .87
    return off


def lamp_mast(parts, base, arms, height, reach):
    """Mast mit Auslegern; arms: Liste waagerechter Einheitsvektoren (AC x, z)."""
    base = np.asarray(base, float)
    top = base + [0, height, 0]
    cylinder(parts, 'lamp_metal', base, top, .11, 8, .06)
    for ax, az in arms:
        arm = np.array([ax, 0, az])
        elbow = top + arm * .25 + [0, .35, 0]
        head = top + arm * reach + [0, .55, 0]
        cylinder(parts, 'lamp_metal', top - [0, .1, 0], elbow, .05)
        cylinder(parts, 'lamp_metal', elbow, head, .045)
        add_box(parts, 'lamp_metal', head + arm * .25 + [0, .04, 0], (.34 + .5 * abs(ax), .1, .34 + .5 * abs(az)))
        add_box(parts, 'lamp_glass', head + arm * .25 - [0, .04, 0], (.26 + .42 * abs(ax), .06, .26 + .42 * abs(az)))


def exit_atlas():
    """512 x 256: drei Baken (je 80 x 240 px, 3/2/1 Streifen) + Pfeilschild „Ausfahrt“ (256 x 128 px)."""
    from PIL import Image, ImageDraw, ImageFont
    from dds import dds_bc1
    img = Image.new("RGB", (512, 256), (120, 124, 126))
    d = ImageDraw.Draw(img)
    blue, white = (0, 84, 160), (244, 244, 240)
    for i, n in enumerate((3, 2, 1)):
        x0 = i * 80
        d.rectangle([x0, 0, x0 + 79, 239], fill=white, outline=(40, 40, 40))
        for j in range(n):
            yc = 120 + (j - (n - 1) / 2) * 62
            d.polygon([(x0 + 6, yc + 34), (x0 + 73, yc - 6), (x0 + 73, yc - 34), (x0 + 6, yc + 6)], fill=blue)
    x0 = 256
    d.rectangle([x0, 0, x0 + 255, 127], fill=white)
    d.rounded_rectangle([x0 + 4, 4, x0 + 251, 123], radius=10, fill=blue)
    try:
        font = ImageFont.truetype("arialbd.ttf", 44)
    except OSError:
        font = ImageFont.load_default()
    d.text((x0 + 16, 38), "Ausfahrt", fill=white, font=font)
    ax, ay = x0 + 216, 64                                    # Pfeil nach rechts oben
    d.line([(ax - 16, ay + 22), (ax + 16, ay - 22)], fill=white, width=9)
    d.polygon([(ax + 22, ay - 32), (ax - 4, ay - 24), (ax + 14, ay - 4)], fill=white)
    return dds_bc1(img)


def exit_signs(k, parts, roads, rail_point, tree):
    """Baken und Pfeilschilder an Autobahnausfahrten. -> (Ausfahrten, Baken, Schilder)"""
    mains = [r for r in roads if r['hw'] == 'motorway' and not r['tunnel']]
    by_node = defaultdict(list)
    for r in mains:
        for i, nid in enumerate(r['nodes']):
            by_node[nid].append((r, i))
    ends = {}                                                # Endknoten (in Fahrtrichtung) -> Weg
    for r in mains:
        ends[r['nodes'][0] if r['oneway'] == '-1' else r['nodes'][-1]] = r

    def station(r, i):
        xy = np.asarray(r['xy'])[:, :2]
        return float(np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))][i])

    def upstream(r, s, back, depth=0):
        """Punkt `back` Meter vor Station s gegen die Fahrtrichtung -> (Weg, Station) oder None"""
        fwd = r['oneway'] != '-1'
        t = s - back if fwd else s + back
        if 0 <= t <= r['line'].length:
            return r, t
        rest = back - (s if fwd else r['line'].length - s)
        prev = ends.get(r['nodes'][0] if fwd else r['nodes'][-1])
        if prev is None or prev is r or depth > 4:
            return None
        return upstream(prev, prev['line'].length if prev['oneway'] != '-1' else 0.0, rest, depth + 1)

    P, UV, T = [], [], []

    def board(center, d, width, height, z0, uv):
        """Tafel quer zur Fahrtrichtung d, Vorderseite zum ankommenden Verkehr; beidseitig sichtbar."""
        right = np.array([d[1], -d[0]])
        a, b = center - right * width / 2, center + right * width / 2
        pos = to_ac(np.array([a[0], b[0], b[0], a[0]]), np.array([a[1], b[1], b[1], a[1]]),
                    np.array([z0, z0, z0 + height, z0 + height]))
        o = len(P)
        P.extend(pos)
        u0, v0, u1, v1 = uv
        UV.extend([(u0, v1), (u1, v1), (u1, v0), (u0, v0)])
        T.extend([(o, o + 1, o + 2), (o, o + 2, o + 3), (o + 2, o + 1, o), (o + 3, o + 2, o)])

    n_exit = n_bake = n_sign = 0
    done = set()
    for link in roads:
        if link['hw'] != 'motorway_link' or link['tunnel']:
            continue
        fwd = link['oneway'] != '-1'
        start = link['nodes'][0] if fwd else link['nodes'][-1]
        if start in done:
            continue
        # Die Rampe beginnt an der Hauptfahrbahn = Abzweig. Hauptfahrbahn = der Weg, der am Knoten weiterläuft
        # (nicht dort endet); endet die Autobahn am Knoten, ist es keine Ausfahrt.
        cont = []
        for r, i in by_node.get(start, []):
            st, f = station(r, i), r['oneway'] != '-1'
            if not ((f and st >= r['line'].length - 1) or (not f and st <= 1)):
                cont.append((r, i))
        for main, i in cont[:1]:
            s0 = station(main, i)
            mfwd = main['oneway'] != '-1'
            done.add(start)
            n_exit += 1
            for back, cell in ((300, 0), (200, 1), (100, 2)):
                hit = upstream(main, s0, back)
                if hit is None:
                    continue
                r, s = hit
                if r['bridge'] or r['tunnel']:
                    continue
                d = heading(r, s)
                if d is None:
                    continue
                p = r['line'].interpolate(s)
                q = np.array([p.x, p.y]) + np.array([d[1], -d[0]]) * (r['w'] / 2 + 1.7)
                if distance_to_other_roads(shapely.Point(*q), r, tree, roads, margin=1.2):
                    continue
                base = rail_point(q[0], q[1], clear=1.0)
                if base is None:
                    continue
                z = base[1] + BASE_H
                board(q, d, .5, 1.5, z + .9, (cell * 80 / 512, 0, (cell * 80 + 80) / 512, 240 / 256))
                # P36: Metall vollständig hinter die bedruckte Fläche setzen.
                post = base + np.array([d[0], 0., -d[1]]) * .06
                cylinder(parts, 'lamp_metal', post, post + [0, 2.4, 0], .035)
                n_bake += 1
            # Pfeilschild in der Trenninsel: dort, wo Rampe und Hauptfahrbahn >= 3 m Rand-zu-Rand auseinander sind
            for t in np.arange(14.0, min(90.0, link['line'].length), 4.0):
                lp = link['line'].interpolate(t if fwd else link['line'].length - t)
                ms = s0 + t if mfwd else s0 - t
                if not (0 <= ms <= main['line'].length):
                    break
                mp = main['line'].interpolate(ms)
                gap = lp.distance(mp) - link['w'] / 2 - main['w'] / 2
                if gap >= 3.0:
                    d = heading(main, ms)
                    c = (np.array([lp.x, lp.y]) * (main['w'] / 2 + gap / 2) + np.array([mp.x, mp.y]) * (link['w'] / 2 + gap / 2)) \
                        / (main['w'] / 2 + link['w'] / 2 + gap)
                    base = rail_point(c[0], c[1], clear=.8)
                    if d is not None and base is not None and not main['bridge'] and not link['bridge']:
                        z = base[1] + BASE_H
                        board(c, d, 2.2, 1.1, z + 1.5, (256 / 512, 0, 1.0, 128 / 256))
                        right = np.array([d[1], -d[0]])
                        for side in (-.8, .8):
                            foot = to_ac(np.array([c[0] + right[0] * side]), np.array([c[1] + right[1] * side]), np.array([z]))[0]
                            foot = foot + np.array([d[0], 0., -d[1]]) * .06
                            cylinder(parts, 'lamp_metal', foot, foot + [0, 2.6, 0], .04)
                        n_sign += 1
                    break
            break
    if P:
        k.add_texture('hw_exit.dds', exit_atlas())
        k.add_material('hw_exit', 'ksPerPixel', {'ksAmbient': .5, 'ksDiffuse': .5, 'ksSpecular': .05, 'ksSpecularEXP': 12.,
                                                 'ksEmissive': (0., 0., 0.)}, {'txDiffuse': 'hw_exit.dds'})
        k.add_mesh('hw_exit_signs', np.array(P, np.float32), np.array(T), 'hw_exit', uv=np.array(UV, np.float32),
                   lod_out=700, cast_shadows=False, group='hw_exit_signs')
    return n_exit, n_bake, n_sign


def distance_to_other_roads(pt, own, road_tree, roads, margin=1.0):
    for i in road_tree.query(pt, predicate='dwithin', distance=12):
        r = roads[i]
        if r['id'] == own['id']:
            continue
        # Andere Fahrbahnen, Ein-/Ausfahrten und Parallelstraßen freihalten.
        if r['line'].distance(pt) < r['w'] / 2 + margin:
            return True
    return False


def heading(road, s):
    line = road['line']
    a, b = line.interpolate(max(0, s - 1)), line.interpolate(min(line.length, s + 1))
    d = np.array([b.x - a.x, b.y - a.y])
    n = np.linalg.norm(d)
    if n < 1e-5:
        return None
    d /= n
    return -d if road['oneway'] == '-1' else d


def edge_points(roads, tree, mapped_tree, mapped_lines):
    """Stützpunkte der Randleitplanke: Liste von Läufen [(x, y), ...] in UTM (ohne Höhe). Für Trockentests."""
    link_nodes = set()
    main_nodes = set()
    for r in roads:
        if r['hw'] == 'motorway' and not r['tunnel']:
            main_nodes.update(r['nodes'])
    for r in roads:                                   # Knoten, an denen etwas anderes als die Autobahn selbst hängt
        if r['hw'] != 'motorway':
            for nid in r['nodes']:
                if nid in main_nodes:
                    link_nodes.add(nid)
    junction_xy = []
    for r in roads:
        if r['hw'] == 'motorway':
            for nid, p in zip(r['nodes'], np.asarray(r['xy'])[:, :2]):
                if nid in link_nodes:
                    junction_xy.append(p)
    jtree = shapely.STRtree(shapely.points(np.array(junction_xy))) if junction_xy else None
    out = []
    for road in roads:
        if road['hw'] != 'motorway' or road['bridge'] or road['tunnel'] or road['len'] < EDGE_MIN_RUN:
            continue
        line = road['line']
        cur = []
        for s in np.arange(1.0, line.length - 1.0, EDGE_STEP):
            d = heading(road, s)
            q = None
            if d is not None:
                p = line.interpolate(s)
                right = np.array([d[1], -d[0]])
                q = np.array([p.x, p.y]) + right * (road['w'] / 2 + EDGE_OFF)
                qp = shapely.Point(*q)
                if jtree is not None and len(jtree.query(qp, predicate='dwithin', distance=EDGE_JUNCTION)):
                    q = None
                elif distance_to_other_roads(qp, road, tree, roads, margin=1.0):
                    q = None
                elif mapped_tree is not None:
                    for j in mapped_tree.query(qp, predicate='dwithin', distance=EDGE_MAPPED_NEAR):
                        m = mapped_lines[j].interpolate(mapped_lines[j].project(p))
                        if (np.array([m.x - p.x, m.y - p.y]) @ right) > road['w'] / 2 - 0.2:   # rechts außen (wie rail_point)
                            q = None
                            break
            if q is None:
                if len(cur) * EDGE_STEP >= EDGE_MIN_RUN:
                    out.append(cur)
                cur = []
            else:
                cur.append(q)
        if len(cur) * EDGE_STEP >= EDGE_MIN_RUN:
            out.append(cur)
    return out


def edge_rails(roads, tree, rail_point, mapped_tree, mapped_lines):
    """Randleitplanken als Leitlinien (n, 3) in AC-Koordinaten (wie die Mittelstreifen-Läufe)."""
    runs = []
    for pts in edge_points(roads, tree, mapped_tree, mapped_lines):
        cur = []
        for x, y in pts:
            point = rail_point(x, y, clear=.3)
            if point is not None and cur and (np.linalg.norm((point - cur[-1])[[0, 2]]) > EDGE_STEP * 1.8
                                              or abs(point[1] - cur[-1][1]) > 1.0):
                point = None
            if point is None:
                if len(cur) * EDGE_STEP >= EDGE_MIN_RUN:
                    runs.append(np.array(cur))
                cur = []
            else:
                cur.append(point)
        if len(cur) * EDGE_STEP >= EDGE_MIN_RUN:
            runs.append(np.array(cur))
    return runs


def main():
    roads = load_roads()
    motorways = [r for r in roads if r['hw'] in ('motorway', 'motorway_link')]
    tree = shapely.STRtree([r['line'] for r in roads])
    bridges.init_ground_ends(roads)
    if not chains.CACHE.exists():
        raise SystemExit("Straßenprofil-Cache fehlt; zuerst 'python build.py prepare' ausführen.")
    chains.build(roads, use_cache=True)
    by_id = {int(r['id']): r for r in motorways}
    k = KN5('motorway_details')
    for name, color in [('post_white', (225, 226, 220)), ('post_black', (35, 36, 35)),
                        ('lamp_metal', (115, 120, 122)), ('lamp_glass', (235, 222, 188)),
                        ('guardrail', (164, 171, 172))]:
        tex = f'{name}.dds'
        k.add_texture(tex, textures.flat_dds(color))
        spec = {'guardrail': (.35, 34.), 'lamp_metal': (.25, 30.)}.get(name, (.1, 20.))
        k.add_material(name, 'ksPerPixel', {'ksAmbient': .45, 'ksDiffuse': .45, 'ksSpecular': spec[0],
                                           'ksSpecularEXP': spec[1], 'ksEmissive': (0., 0., 0.)},
                       {'txDiffuse': tex})
    parts = defaultdict(list)
    post_points = []
    for road in motorways:
        # Brücken und Tunnel brauchen gesonderte Schutzsysteme und werden ausgespart.
        if road['bridge'] or road['tunnel'] or road['len'] < 25:
            continue
        line = road['line']
        profile_xy, rz = road_profile(road)
        profile_s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile_xy, axis=0), axis=1))]
        for s in np.arange(12.5, line.length - 10, SPACING):
            p = line.interpolate(s)
            d = heading(road, s)
            if d is None:
                continue
            right = np.array([d[1], -d[0]])
            q = np.array([p.x, p.y]) + right * (road['w'] / 2 + ROAD_MARGIN)
            if distance_to_other_roads(shapely.Point(*q), road, tree, roads):
                continue
            z = float(np.interp(s, profile_s, rz))
            post_points.append((q[0], q[1], z))
    # Doppelte Pfosten an kurzen, angrenzenden OSM-Segmenten vermeiden.
    unique = []
    seen = set()
    for x, y, z in post_points:
        key = (int(round(x / 6)), int(round(y / 6)))
        if key not in seen:
            seen.add(key)
            unique.append((x, y, z))
            pos = to_ac(np.array([x]), np.array([y]), np.array([z]))[0]
            add_box(parts, 'post_white', (pos[0],pos[1]+.47,pos[2]), (.12,.94,.10))
            add_box(parts, 'post_black', (pos[0],pos[1]+.70,pos[2]), (.125,.17,.105))

    # Höhe von der nächstgelegenen Straße (auch Rampen), nie auf einer Fahrbahn
    rail_roads = [r for r in roads if r['hw'] in RAIL_HW and not r['tunnel']]
    rail_tree = shapely.STRtree([r['line'] for r in rail_roads])
    profiles = {}

    def rail_point(x, y, clear=-.2):
        point = shapely.Point(x, y)
        indices = rail_tree.query(point, predicate='dwithin', distance=25)
        if not len(indices):
            return None
        near = [rail_roads[i] for i in indices]
        if any(r['line'].distance(point) < r['w'] / 2 + clear for r in near if not r['bridge']):
            return None
        road = min(near, key=lambda r: r['line'].distance(point) - r['w'] / 2)
        if road['bridge'] or road['tunnel']:
            return None
        if road['id'] not in profiles:
            profile_xy, z = road_profile(road)
            ps = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile_xy, axis=0), axis=1))]
            profiles[road['id']] = (ps, z)
        ps, z = profiles[road['id']]
        h = float(np.interp(road['line'].project(point), ps, z))
        return to_ac(np.array([x]), np.array([y]), np.array([h]))[0]

    def push_out(x, y):
        """Punkt einer kartierten Planke aus Fahrbahnrändern (bis MAPPED_PUSH_MAX tief) quer nach außen schieben."""
        q = np.array([x, y], float)
        pushed = False
        for _ in range(2):
            moved = False
            for i in rail_tree.query(shapely.Point(*q), predicate='dwithin', distance=25):
                r = rail_roads[i]
                if r['bridge']:
                    continue
                pt = shapely.Point(*q)
                d = r['line'].distance(pt)
                if r['w'] / 2 - MAPPED_PUSH_MAX < d < r['w'] / 2 + MAPPED_CLEAR:
                    f = r['line'].interpolate(r['line'].project(pt))
                    v = q - [f.x, f.y]
                    if np.linalg.norm(v) < 1e-6:
                        continue
                    q = np.array([f.x, f.y]) + v / np.linalg.norm(v) * (r['w'] / 2 + MAPPED_CLEAR)
                    moved = pushed = True
            if not moved:
                break
        return q[0], q[1], pushed

    def profile_height(road, x, y):
        """Höhe des Längsprofils eines Wegs am Lotfußpunkt (None bei Brücke/Tunnel)."""
        if road['bridge'] or road['tunnel']:
            return None
        if road['id'] not in profiles:
            profile_xy, z = road_profile(road)
            ps = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile_xy, axis=0), axis=1))]
            profiles[road['id']] = (ps, z)
        ps, z = profiles[road['id']]
        return float(np.interp(road['line'].project(shapely.Point(x, y)), ps, z))

    guardrail_path = OSM_DIR / 'motorway_guardrails.json'
    rail_sections = json.loads(guardrail_path.read_text(encoding='utf-8')) if guardrail_path.exists() else []
    mapped_lines = [shapely.LineString(item['xy']) for item in rail_sections]
    mapped_tree = shapely.STRtree(mapped_lines) if mapped_lines else None

    # ---- Mittelstreifen: Mittellinie zwischen zwei gegenläufigen Richtungsfahrbahnen ----
    carr = [r for r in roads if r['hw'] in ('motorway', 'trunk') and not r['tunnel']
            and (r['hw'] == 'motorway' or r['oneway'] in ('yes', '1', '-1'))]
    carr_tree = shapely.STRtree([r['line'] for r in carr])
    runs = []                      # Leitlinien (n, 3) in AC-Koordinaten
    median_lamps = []              # (x, y, Fahrtrichtung)
    median_m = 0.0
    for road in carr:
        if road['bridge'] or road['len'] < 6:
            continue
        line = road['line']
        cur, next_lamp = [], LAMP_STEP / 2
        for s in np.arange(1.0, line.length, MEDIAN_STEP):
            d = heading(road, s)
            mid = None
            if d is not None and (d[0] > 0 or (abs(d[0]) < 1e-9 and d[1] > 0)):   # nur eine der beiden Fahrbahnen erzeugt
                p = line.interpolate(s)
                left = np.array([-d[1], d[0]])
                best = None
                for j in carr_tree.query(p, predicate='dwithin', distance=road['w'] / 2 + MEDIAN_MAX + 12):
                    o = carr[j]
                    if o is road:
                        continue
                    so = o['line'].project(p)
                    q = o['line'].interpolate(so)
                    v = np.array([q.x - p.x, q.y - p.y])
                    dist = np.linalg.norm(v)
                    if dist < 1e-6 or (v / dist) @ left < .85:
                        continue
                    do = heading(o, so)
                    if do is None or do @ d > -.5:                      # nicht gegenläufig
                        continue
                    if best is None or dist < best[0]:
                        best = (dist, dist - road['w'] / 2 - o['w'] / 2, v / dist, o)
                if best is not None and MEDIAN_MIN <= best[1] <= MEDIAN_MAX and not best[3]['bridge']:
                    mid = np.array([p.x, p.y]) + best[2] * (road['w'] / 2 + best[1] / 2)
            point = None
            if mid is not None:
                point = rail_point(mid[0], mid[1], clear=.25)
                if point is not None and MEDIAN_RAIL_MEAN:
                    h1 = profile_height(road, mid[0], mid[1])
                    h2 = profile_height(best[3], mid[0], mid[1])
                    if h1 is not None and h2 is not None and abs(h1 - h2) < 2.0:
                        point = to_ac(np.array([mid[0]]), np.array([mid[1]]), np.array([0.5 * (h1 + h2)]))[0]
            if point is not None and s >= next_lamp:
                median_lamps.append((mid[0], mid[1], d, point))
                next_lamp = s + LAMP_STEP
            if point is not None and mapped_tree is not None and len(
                    mapped_tree.query(shapely.Point(*mid), predicate='dwithin', distance=2.2)):
                point = None                                            # dort liegt schon eine kartierte Leitplanke
            if point is not None and cur and (np.linalg.norm((point - cur[-1])[[0, 2]]) > MEDIAN_STEP * 1.8
                                              or abs(point[1] - cur[-1][1]) > 1.0):
                point = None
            if point is None:
                if len(cur) >= 3:
                    runs.append(np.array(cur))
                cur = []
            else:
                cur.append(point)
        if len(cur) >= 3:
            runs.append(np.array(cur))
    median_m = float(sum(np.linalg.norm(np.diff(r[:, [0, 2]], axis=0), axis=1).sum() for r in runs))
    n_median = len(runs)

    # ---- kartierte Leitplanken ----
    layers = json.loads(GUARDRAIL_LAYERS.read_text(encoding='utf-8')) if LEVEL_CHECK and GUARDRAIL_LAYERS.exists() else {}
    if LEVEL_CHECK and not layers:
        print(f'Achtung: {GUARDRAIL_LAYERS.name} fehlt, Leitplanken auf Überführungen werden nicht erkannt')
    for item in rail_sections:
        if item['id'] in DROP_GUARDRAILS:
            continue
        line = shapely.LineString(item['xy'])
        off_level = level_filter(line, int(layers.get(str(item['id']), 0)) if LEVEL_CHECK else 0, rail_roads, rail_tree)
        # Kurze Stücke verhindern, dass Kurven oder Lücken überspannt werden.
        n = max(2, int(np.ceil(line.length / 5)) + 1)
        cur = []
        for s in np.linspace(0, line.length, n):
            p = line.interpolate(s)
            if MAPPED_PUSH:
                px, py, pushed = push_out(p.x, p.y)
                current = rail_point(px, py, clear=.05 if pushed else -.2)
            else:
                current = rail_point(p.x, p.y)
            if current is not None and off_level(p.x, p.y):
                current = None
            if current is not None and cur and (np.linalg.norm((current - cur[-1])[[0, 2]]) >= 6
                                                or abs(current[1] - cur[-1][1]) >= 1):
                current = None
            if current is None:
                if len(cur) >= 2:
                    runs.append(np.array(cur))
                cur = []
            else:
                cur.append(current)
        if len(cur) >= 2:
            runs.append(np.array(cur))
    edge_m, n_edge = 0.0, 0
    if EDGE_RAILS:
        edge_runs = edge_rails(roads, tree, rail_point, mapped_tree, mapped_lines)
        edge_m = float(sum(np.linalg.norm(np.diff(r[:, [0, 2]], axis=0), axis=1).sum() for r in edge_runs))
        n_edge = len(edge_runs)
        runs.extend(edge_runs)
    if SEGMENT_CHECK:
        runs, cuts = split_runs(runs, roads, profile_height)
        print(f'{len(cuts)} Leitplankenstücke quer über Fahrbahnen getrennt:',
              [(i, round(x), round(y)) for i, x, y in cuts])
    rail_m = float(sum(np.linalg.norm(np.diff(r[:, [0, 2]], axis=0), axis=1).sum() for r in runs))
    for run in runs:
        rail_strip(parts, run)

    # ---- Laternen ----
    lamp_path = OSM_DIR / 'motorway_lamps.json'
    mapped = json.loads(lamp_path.read_text(encoding='utf-8')) if lamp_path.exists() else []
    lit_path = OSM_DIR / 'motorway_lit_ways.json'
    lit_ids = set(json.loads(lit_path.read_text(encoding='utf-8'))) if lit_path.exists() else set()
    placed = []                    # (x, y) aller gesetzten Masten

    def free(x, y, r):
        return not any((x - px) ** 2 + (y - py) ** 2 < r * r for px, py in placed[-4000:])

    grid = defaultdict(list)

    def far_enough(x, y, r):
        gx, gy = int(x // 64), int(y // 64)
        for ix in (gx - 1, gx, gx + 1):
            for iy in (gy - 1, gy, gy + 1):
                for px, py in grid[(ix, iy)]:
                    if (x - px) ** 2 + (y - py) ** 2 < r * r:
                        return False
        return True

    def remember(x, y):
        grid[(int(x // 64), int(y // 64))].append((x, y))

    n_mapped = n_median_lamps = n_side = 0
    for lamp in mapped:
        road = by_id.get(lamp['road_id'])
        if road is None or road['bridge'] or road['tunnel']:
            continue
        xy = np.array([lamp['x'], lamp['y']])
        base = rail_point(xy[0], xy[1], clear=.4)
        if base is None:
            continue
        nearest = road['line'].interpolate(road['line'].project(shapely.Point(*xy)))
        toward = np.array([nearest.x, nearest.y]) - xy
        toward /= max(np.linalg.norm(toward), 1e-6)
        lamp_mast(parts, base, [(toward[0], -toward[1])], 9.0, 1.6)
        remember(*xy)
        n_mapped += 1
    if LAMPS_EVERYWHERE:
        for x, y, d, base in median_lamps:
            if not far_enough(x, y, LAMP_STEP * .6):
                continue
            left = np.array([-d[1], d[0]])
            lamp_mast(parts, base, [(left[0], -left[1]), (-left[0], left[1])], 11.0, 2.2)
            remember(x, y)
            n_median_lamps += 1
    for road in motorways:
        link = road['hw'] == 'motorway_link'
        if road['bridge'] or road['tunnel'] or road['len'] < 25:
            continue
        if not (LAMPS_EVERYWHERE or road['id'] in lit_ids):
            continue
        line = road['line']
        for s in np.arange(LAMP_STEP_SIDE / 2, line.length - 5, LAMP_STEP_SIDE):
            d = heading(road, s)
            if d is None:
                continue
            p = line.interpolate(s)
            q = np.array([p.x, p.y]) + np.array([d[1], -d[0]]) * (road['w'] / 2 + 2.0)
            # Hauptfahrbahn mit Mittelstreifen-Masten braucht keine Randmasten
            if not far_enough(q[0], q[1], (LAMP_STEP_SIDE * .7) if link else 34.0):
                continue
            if distance_to_other_roads(shapely.Point(*q), road, tree, roads, margin=1.4):
                continue
            base = rail_point(q[0], q[1], clear=1.2)
            if base is None:
                continue
            lamp_mast(parts, base, [(-d[1], -d[0])], 9.0, 1.9)     # Ausleger nach links = zur Fahrbahn
            remember(q[0], q[1])
            n_side += 1
    n_exit, n_bake, n_sign = exit_signs(k, parts, roads, rail_point, tree)
    flush(k, parts)
    if runs:
        # Kollision je Leitplanke: geschlossene Wandkörper statt dünner doppelseitiger Flächen
        import collide
        collide.add_walls(k, '1WALL_hwrail', runs, 'guardrail')
    out = BUILD / 'motorway_details.kn5'
    k.write(out)
    print(f'{len(unique)} Leitpfosten; Leitplanke {rail_m/1000:.1f} km in {len(runs)} Stücken, davon Mittelstreifen '
          f'{median_m/1000:.1f} km in {n_median}, Randleitplanke (ohne OSM) {edge_m/1000:.1f} km in {n_edge}; Laternen {n_mapped + n_median_lamps + n_side}: {n_mapped} kartiert, '
          f'{n_median_lamps} Mittelstreifen (Doppelausleger), {n_side} am Rand/an Rampen; {n_exit} Ausfahrten mit '
          f'{n_bake} Baken und {n_sign} Pfeilschildern -> {out} '
          f'({out.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
