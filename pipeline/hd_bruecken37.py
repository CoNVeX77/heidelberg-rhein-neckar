"""P37. Sichtbare Brückenanschlüsse im vorhandenen Betonnetz, ohne neue Physik."""
import struct
import numpy as np
import hd_fahrbahn36 as road

MESH = {
    "B44": "bridge_block_459_5480_c0_0_m0",
    "B36": "bridge_block_463_5476_c0",
    "Roter": "bridge_block_471_5456_c0",
}
FILES = {road.filename(*road.SITES[k]): k for k in MESH}


class Concrete:
    """Lokale Meter in Straßenrichtung, nach links und über der Bezugshöhe."""

    def __init__(self, key):
        e, n, z, x, y, *_ = road.SITES[key]
        self.origin = np.array([e - 476000, z - 100, 5469000 - n])
        self.axes = np.array([[x, 0, -y], [-y, 0, -x], [0, 1, 0]])
        self.vertices = []
        self.faces = []

    def face(self, corners, outside):
        points = np.array(corners) @ self.axes + self.origin
        direction = np.array(outside) @ self.axes
        # Konsistente Vorderseite auch beim gespiegelten rechten Widerlager.
        edge = points[1] - points[0]
        normal = np.cross(edge, points[2] - points[0])
        if normal @ direction < 0:
            points = points[[1, 0, 3, 2]]
            normal = -normal
            edge = -edge
        if np.linalg.norm(normal) < 1e-5 or normal @ direction <= 0:
            raise ValueError("Degenerierte Schalungsfläche")
        normal /= np.linalg.norm(normal)
        tangent = edge / np.linalg.norm(edge)
        uv = points @ np.stack((tangent, np.cross(normal, tangent))).T / 2.5
        uv -= np.floor(uv[0])
        start = len(self.vertices)
        for p, coord in zip(points, uv):
            self.vertices.append([*p, *normal, *coord, *tangent])
        self.faces.extend([(start, start+1, start+2), (start, start+2, start+3)])

    def strip(self, rows, side, width, bevel=.036):
        # Profil mit abgeschrägtem Kopf. Unterkante sitzt im Erdreich bzw. auf Beton.
        def section(s, t, low, high, width=width):
            if high - low <= bevel or width <= 2 * bevel:
                raise ValueError("Ungültiger Querschnitt")
            return [(s, t + side*d, h) for d, h in (
                (0, low), (0, high-bevel), (bevel, high),
                (width-bevel, high), (width, high-bevel), (width, low))]

        profile = [section(*row) for row in rows]
        for a, b in zip(profile, profile[1:]):
            if b[0][0] <= a[0][0]:
                raise ValueError("Stationen nicht aufsteigend")
            for j, outward in enumerate(((0,-side,0), (0,-side,1), (0,0,1),
                                          (0,side,1), (0,side,0), (0,0,-1))):
                k = (j+1) % 6
                self.face([a[j], b[j], b[k], a[k]], outward)
        for p, end in ((profile[0], -1), (profile[-1], 1)):
            self.face([p[0], p[1], p[4], p[5]], (end,0,0))
            self.face([p[1], p[2], p[3], p[4]], (end,0,0))


def b44(g):
    # Auslauf ab den beiden versetzten Enden der Überführung über die Gleise.
    g.strip([(-9.63,-5.10,-1.37,1.03), (-8.1,-5.20,-1.35,.99),
             (-6.2,-5.14,-1.27,.89), (-3.4,-5.03,-1.04,.78),
             (.2,-4.75,-.91,.73), (3.4,-4.42,-.77,.57),
             (6.8,-4.76,-.60,.14), (8.4,-5.32,-.54,-.06)], -1, .34)
    g.strip([(-11.07,7.065,-1.34,1.08), (-9.11,6.99,-1.39,1.02), (-7.6,7.15,-.94,.97),
             (-4,7.49,-.65,.71), (-1,7.98,-.40,.33),
             (1.3,8.69,-.32,.04)], 1, .32)


def b36(g):
    # Schräger Brückenschluss. Unterhalb des Geländers bis in die Böschung ziehen.
    g.strip([(-4.28,-3.71,-1.41,1.08), (-2.4,-3.55,-1.38,1.13),
             (0,-3.40,-1.11,1.19), (2.6,-3.57,-.72,1.18),
             (5,-3.93,-.35,1.06), (7.5,-4.48,.18,.72)], -1, .32)
    g.strip([(-5.74,6.79,-1.45,1.05), (-3.1,7.17,-1.35,1.14),
             (.2,7.62,-1.12,1.38), (3.3,7.98,-.76,1.55),
             (5,8.24,.15,1.65), (7.2,8.57,.82,1.82)], 1, .35)
    # Gefaste Randkappe über dem zum Bahndamm abfallenden Gehwegrand.
    g.strip([(-4.27,-3.56,-.88,.085,.20), (-3.15,-3.16,-.87,.14,.53),
             (-1.84,-2.62,-.69,.195,.95), (-.93,-2.54,-.54,.27,.97),
             (1.43,-2.57,-.27,.34,1.00), (3.87,-2.78,-.13,.49,1.05),
             (5.82,-2.96,.14,.56)], -1, 1.13, .025)
    # Der Bestand der Lärmschutzwand ist gegenüber dem Brückenrand eingerückt.
    # Unterzug mit einzelnen geneigten Konsolen statt einer Wand auf der Fahrbahn.
    beam = [(-40.85,-.95,1.30), (-35.89,-.14,1.30), (-32.36,.42,1.30),
            (-27.38,1.23,1.40), (-24.16,1.82,1.40), (-17.27,3.01,1.49),
            (-10.72,4.35,1.52), (-5.77,5.10,1.55), (-.83,5.85,1.59),
            (1.92,6.27,1.60)]
    g.strip([(s,t,h-.18,h+.035) for s,t,h in beam], 1, .39, .022)
    for s,t,h in beam[1:-1]:
        outer = 6.79 + (s+5.74)*.139
        top = float(road.profile("B36")(s)) + 1
        if s > -5.74:
            outer, top = 7.46, 1.28
        # Geschlossene Kragkonsole, am Brückenkopf in der Kappe verankert.
        foot = [(outer-.04,top-.24), (outer+.19,top-.24),
                (t+.32,h-.14), (t+.065,h-.14)]
        a, b = [[(s+d,u,v) for u,v in foot] for d in (-.105,.105)]
        g.face(a,(-1,0,0))
        g.face(b,(1,0,0))
        for j, normal in enumerate(((0,0,-1),(0,1,0),(0,0,1),(0,-1,0))):
            k = (j+1) % 4
            g.face([a[j],b[j],b[k],a[k]],normal)


def roter(g):
    # Schräges A5-Portal. Oberer Anschluss unter der Schallschutzwand,
    # Unterkante durchgehend oberhalb der vorhandenen Brückenunterseite.
    g.strip([(-9.65,-14.53,4.35,5.83), (-2.87,-6.97,4.37,5.86),
             (-.64,-4.40,4.55,5.86), (3.70,.57,4.53,5.86),
             (6.97,4.35,4.54,5.82), (10.24,8.13,4.58,5.80)], -1, 2.25)
    # Vorderseiten zwischen Randstrich und der steil ansteigenden Böschung.
    # Mit schmalen, zurückliegenden Schalungsfugen die langen Flächen gliedern.
    def panels(rows, side, joints):
        sections = list(rows)
        s,t,b,h = np.asarray(rows).T
        for station in joints:
            for d, inset in ((-.045,0),(-.016,.025),(.016,.025),(.045,0)):
                pos = station + d
                sections.append((pos,np.interp(pos,s,t)+side*inset,
                                 np.interp(pos,s,b),np.interp(pos,s,h)))
        g.strip(sorted(sections), side,.44,.042)
    panels([(-6.3,-4.12,-.68,.22), (-3.3,-3.25,-.57,2.38),
            (-.35,-2.735,-.36,5.15), (1.65,-2.735,-.32,5.55),
            (3.18,-2.735,-.27,4.62), (15.8,-2.735,-.24,4.63),
            (28,-2.735,-.29,4.65), (35,-2.735,-.29,4.62),
            (37,-2.735,-.29,3.98), (41.7,-2.735,-.26,2.48),
            (45,-3.08,-.26,1.05), (47,-3.73,-.28,.25)],
           -1, (5,11,17,23,29,34,40))
    panels([(3.1,5.6,-1.12,.11), (6.45,4.25,-.97,2.6),
            (8.5,3.688,-.56,5.48), (10.35,3.688,-.31,4.66),
            (26.4,3.688,-.28,4.64), (37.9,3.688,-.25,4.62),
            (43.8,3.688,-.24,4.60), (46.65,3.688,-.25,2.42),
            (49.5,4.93,-.27,.24)], 1,(12,18,24,30,36,42))


def rebalance(mesh, neighbour):
    # Der erste B44-Puffer ist voll. Eine isolierte Gruppe vollständig in
    # der zweiten Sichtkugel verschieben, einschließlich der Rückseiten.
    for attr in ("mat", "lod_in", "lod_out", "visible", "renderable", "transparent", "cast_shadows"):
        if mesh[attr] != neighbour[attr]:
            raise ValueError("Unvereinbare Brückennetze")
    i = mesh["i"]
    selected = i[56104:56320]
    rest = np.concatenate((i[:56104], i[56320:]))
    if len(selected) != 216 or np.intersect1d(selected, rest).size:
        raise ValueError("B44: nicht isolierte Gruppe")
    ids, order = np.unique(selected.ravel(), return_inverse=True)
    part = mesh["v"][ids]
    if np.max(np.linalg.norm(part[:,:3]-neighbour["center"],axis=1)) >= neighbour["radius"]:
        raise ValueError("B44: Sichtkugel zu klein")
    extra = np.vstack((neighbour["v"], part)), np.vstack((
        neighbour["i"], order.reshape(-1,3)+len(neighbour["v"])))
    ids, order = np.unique(rest.ravel(), return_inverse=True)
    return (mesh["v"][ids], order.reshape(-1,3)), extra


def build(src, dst):
    """Erweitert nur den Grafikpuffer des vorhandenen Brückennetzes."""
    key = FILES[src.name]
    g = Concrete(key)
    {"Roter": roter, "B44": b44, "B36": b36}[key](g)
    _, mats, meshes, _ = road.k.read(src)
    m, = [mesh for mesh in meshes if mesh["name"] == MESH[key]]
    if not m["renderable"] or mats[m["mat"]]["name"] != "concrete":
        raise ValueError("Betonnetz fehlt")
    vertices = np.asarray(g.vertices, dtype="<f4")
    indices = np.asarray(g.faces, dtype=np.int64)
    tri = vertices[indices,:3].astype(float)
    cross = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    if not np.isfinite(vertices).all() or np.any((cross*vertices[indices[:,0],3:6]).sum(1) < 1e-5):
        raise ValueError("Entartete oder verdrehte Fläche")
    if np.max(np.linalg.norm(vertices[:,:3]-m["center"],axis=1)) > m["radius"]:
        raise ValueError("Außerhalb der bisherigen Sichtkugel")
    old_v, old_i = m["v"], m["i"]
    buffers = []
    if key == "B44":
        second, = [v for v in meshes if v["name"] == MESH[key][:-1]+"1"]
        (old_v, old_i), extra = rebalance(m, second)
        buffers.append((second, *extra))
    buffers.append((m, np.vstack((old_v,vertices)), np.vstack((old_i,indices+len(old_v)))))
    raw = bytearray(src.read_bytes())
    for mesh, v, i in sorted(buffers, key=lambda row: -row[0]["vertex_offset"]):
        if len(v) > 65000 or len(i) > 60000 or i.min() < 0 or i.max() >= len(v):
            raise ValueError("KN5-Puffergrenze")
        pos = mesh["vertex_offset"]
        end = pos + mesh["v"].nbytes + 4 + mesh["i"].nbytes
        raw[pos-4:end] = (struct.pack("<I",len(v)) + v.astype("<f4").tobytes()
                          + struct.pack("<I",i.size) + i.astype("<u2").tobytes())
    dst.write_bytes(raw)
    return len(indices)
