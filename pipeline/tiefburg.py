"""Gezielte 3D-Details der Tiefburg auf der amtlichen Mauergeometrie.

UTM32, Höhen in NHN. Die Zinnen sind eine vereinfachte Annäherung nach Fotos,
keine denkmalpflegerische Vermessung.
"""
import numpy as np

import facades
import textures


# Äußere lange Kanten der in LoD2 erfassten Ringmauer.
EDGES = [
    ((477231.26, 5475091.49), (477257.72, 5475093.77)),
    ((477225.94, 5475119.26), (477228.29, 5475106.78)),
    ((477229.05, 5475102.82), (477231.26, 5475091.49)),
    ((477228.11, 5475122.84), (477253.36, 5475128.21)),
    ((477256.74, 5475126.15), (477261.35, 5475110.61)),
]
TOP = 121.95


def add_gate(k, to_ac):
    """Stilisiertes Rundbogentor vor der südlichen Mauer; dekorativ, nicht begehbar."""
    # Äußere Südwand; die zweite, innere Wandlinie liegt rund zwei Meter dahinter.
    # Achse der in OSM erfassten Tiefburg-Brücke (Ende E 477254, N 5475093).
    origin = np.array([477254.2, 5475093.47])
    tangent = np.array([.9965, .083])
    outward = np.array([.083, -.9965])
    # Die Brücke steigt deutlich an; das Tor beginnt auf Höhe ihres Burg-Endes.
    ground, radius, spring = 117.77, 1.35, 2.2

    def points(xz, offset):
        xz = np.asarray(xz)
        xy = origin + xz[:, :1] * tangent + offset * outward
        return to_ac(xy[:, 0], xy[:, 1], ground + xz[:, 1])

    # Dunkle Torfläche mit halbrundem Abschluss auf der sichtbaren Mauerseite.
    arc = [(radius * np.cos(t), spring + radius * np.sin(t)) for t in np.linspace(0, np.pi, 13)]
    outline = [(-radius, 0), (radius, 0), (radius, spring)] + arc[1:]
    poly = np.asarray(outline)
    center = np.array([[0, 1.6]])
    vv = np.vstack([center, poly])
    tt = np.array([[0, i + 1, (i + 1) % len(poly) + 1] for i in range(len(poly))])
    k.add_texture('tiefburg_tor.dds', textures.flat_dds((55, 43, 38)))
    k.add_material('tiefburg_tor', 'ksPerPixel', {'ksAmbient': .35, 'ksDiffuse': .4, 'ksSpecular': 0.,
                   'ksSpecularEXP': 1., 'ksEmissive': (0., 0., 0.)}, {'txDiffuse': 'tiefburg_tor.dds'})
    k.add_mesh('tiefburg_tor', points(vv, .14), np.vstack([tt, tt[:, ::-1]]), 'tiefburg_tor', lod_out=900)

    # Gewände aus einzelnen Sandsteinsegmenten um das Portal.
    frame_v, frame_t = [], []
    def quad(a, b, c, d):
        start = len(frame_v)
        frame_v.extend([a, b, c, d])
        frame_t.extend([[start, start+1, start+2], [start, start+2, start+3],
                        [start+2, start+1, start], [start+3, start+2, start]])
    thick = .27
    quad((-radius-thick,0), (-radius,0), (-radius,spring), (-radius-thick,spring))
    quad((radius,0), (radius+thick,0), (radius+thick,spring), (radius,spring))
    ang = np.linspace(0, np.pi, 13)
    for a,b in zip(ang[:-1],ang[1:]):
        quad((radius*np.cos(a),spring+radius*np.sin(a)),
             ((radius+thick)*np.cos(a),spring+(radius+thick)*np.sin(a)),
             ((radius+thick)*np.cos(b),spring+(radius+thick)*np.sin(b)),
             (radius*np.cos(b),spring+radius*np.sin(b)))
    mat = facades.ensure_material(k, 'burgwall', 13)
    k.add_mesh('tiefburg_torbogen', points(frame_v, .16), np.asarray(frame_t), mat, lod_out=900)


def add_details(k, to_ac):
    verts, tris = [], []
    for aa, bb in EDGES:
        a, b = np.array(aa), np.array(bb)
        delta = b - a
        length = np.linalg.norm(delta)
        tangent = delta / length
        normal = np.array([-tangent[1], tangent[0]])
        # Gleichmäßig mit ruhigem Abstand; die Kanten selbst stammen aus LoD2.
        n = max(1, int(length / 2.1))
        for s in np.linspace(.8, length - .8, n):
            p = a + tangent * s
            corners = [p + tangent * x + normal * y for x, y in
                       ((-.48, -.38), (.48, -.38), (.48, .38), (-.48, .38))]
            v = np.array([[xy[0], xy[1], z] for z in (TOP, TOP + .72) for xy in corners])
            base = len(verts)
            verts.extend(v)
            tris.extend((np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                                   [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                                   [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]) + base).tolist())
    if not verts:
        return 0
    v, t = np.asarray(verts), np.asarray(tris)
    pos = to_ac(v[:, 0], v[:, 1], v[:, 2])
    uv = np.column_stack(((v[:, 0] - 477000 + v[:, 1] - 5475000) / 4,
                          (v[:, 2] - TOP) / 3)).astype(np.float32)
    mat = facades.ensure_material(k, 'burgwall', 13)
    k.add_mesh('tiefburg_zinnen', pos, t, mat, uv=uv, lod_out=900, cast_shadows=True)
    add_gate(k, to_ac)
    return len(verts) // 8
