"""Drift-Gelände am Hockenheimring.

Ort: Mitte des großen Event-Parkplatzes nördlich von Hockenheim (OSM 26857867, eben ±0,2 m).
- PAD: Asphaltfläche ~220 x 170 m -> data/osm/drift_paved.wkb (build._paved_extra_for baut sie als 1ROAD in Block 467_5464)
- COURSE: geschlossener Drift-Kurs (12 m breit) mit Randlinien, Start/Ziel, rot-weißen Curbs an den Kurven,
  Reifenstapeln (Kollision) außen an engen Kurven, Pylonen, Betonleitwand rund um das Gelände (Einfahrt im Westen)
  -> build/drift.kn5 (Höhen von der gebauten Fläche in build/kn5/block_467_5464.kn5)

python drift.py pad      (vor dem Blockbau)
python drift.py build    (nach dem Blockbau)
"""
import sys

import numpy as np
import shapely

from config import BUILD, DATA

CENTER = np.array([467650.0, 5464235.0])
PAD_HALF = (110.0, 85.0)
PAD_ROUND = 18.0
TRACK_W = 12.0
CTRL = [(-80, -58), (35, -62), (80, -42), (90, 5), (62, 44), (25, 28), (-8, 60), (-58, 64), (-88, 34), (-95, -22)]
ENTRY_W = 14.0           # Lücke in der Leitwand (Westseite)


def pad_polygon():
    b = shapely.box(CENTER[0] - PAD_HALF[0] + PAD_ROUND, CENTER[1] - PAD_HALF[1] + PAD_ROUND,
                    CENTER[0] + PAD_HALF[0] - PAD_ROUND, CENTER[1] + PAD_HALF[1] - PAD_ROUND)
    return b.buffer(PAD_ROUND, quad_segs=8)


def centerline(step=1.0):
    P = np.array(CTRL, float) + CENTER
    n = len(P)
    pts = []
    for i in range(n):
        p0, p1, p2, p3 = P[(i - 1) % n], P[i], P[(i + 1) % n], P[(i + 2) % n]
        L = np.linalg.norm(p2 - p1)
        for t in np.linspace(0, 1, max(2, int(L / step)), endpoint=False):
            t2, t3 = t * t, t * t * t
            pts.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(pts)


def frame(c):
    t = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nrm = np.column_stack([-t[:, 1], t[:, 0]])                 # links
    a = np.roll(t, -3, axis=0)
    b = np.roll(t, 3, axis=0)
    curv = (b[:, 0] * a[:, 1] - b[:, 1] * a[:, 0]) / 6.0          # >0 Linkskurve
    return t, nrm, curv


def write_pad():
    pad = pad_polygon()
    (DATA / "osm" / "drift_paved.wkb").write_bytes(shapely.to_wkb(pad))
    c = centerline()
    inside = shapely.contains_xy(pad.buffer(-(TRACK_W / 2 + 4)), c[:, 0], c[:, 1]).mean()
    print(f"Drift-Fläche {pad.area:.0f} m², Kurs {np.linalg.norm(np.diff(c, axis=0), axis=1).sum():.0f} m, "
          f"{inside * 100:.0f} % des Kurses mit Abstand zur Leitwand")


def build():
    import collide
    import teleports
    import textures
    from build import to_ac
    from kn5 import KN5
    k = KN5("drift")
    for name, col in (("drift_white", (238, 238, 232)), ("drift_red", (200, 30, 28)), ("drift_tyre", (24, 24, 26)),
                      ("drift_concrete", (168, 166, 160)), ("drift_cone", (240, 110, 20)), ("drift_metal", (120, 124, 128))):
        k.add_texture(f"{name}.dds", textures.flat_dds(col))
        k.add_material(name, "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.1, "ksSpecularEXP": 20.0,
                                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{name}.dds"})
    c = centerline()
    t, nrm, curv = frame(c)
    gz = np.array([teleports.surface_any(p, 103.0) or 103.0 for p in c])

    def z_at(p):
        z = teleports.surface_any(p, float(np.median(gz)))
        return z if z is not None else float(np.median(gz))

    def ribbon(off0, off1, mask, mat, name, lift=0.012):
        V, T = [], []
        idx = np.where(mask)[0]
        for i in idx:
            j = (i + 1) % len(c)
            if not mask[j]:
                continue
            q = [c[i] + nrm[i] * off0, c[i] + nrm[i] * off1, c[j] + nrm[j] * off1, c[j] + nrm[j] * off0]
            b = len(V)
            for p in q:
                V.append((p[0], p[1], z_at(p) + lift))
            T += [(b, b + 2, b + 1), (b, b + 3, b + 2)]
        if not V:
            return
        V, T = np.array(V), np.array(T)
        fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        T[fn[:, 2] < 0] = T[fn[:, 2] < 0][:, ::-1]
        k.add_mesh(name, to_ac(V[:, 0], V[:, 1], V[:, 2]), T, mat, cast_shadows=False, group=name)

    hw = TRACK_W / 2
    allm = np.ones(len(c), bool)
    ribbon(hw - 0.25, hw, allm, "drift_white", "drift_line_l")
    ribbon(-hw, -hw + 0.25, allm, "drift_white", "drift_line_r")
    tight = np.abs(curv) > 1 / 45.0
    for side, sgn in (("l", 1), ("r", -1)):
        inner = tight & (np.sign(curv) == sgn)                     # Curb an der Kurveninnenseite
        stripes = inner & ((np.arange(len(c)) // 2) % 2 == 0)
        a, b = (hw, hw + 1.2) if sgn > 0 else (-hw - 1.2, -hw)
        ribbon(a, b, stripes, "drift_red", f"drift_curb_red_{side}", 0.02)
        ribbon(a, b, inner & ~stripes, "drift_white", f"drift_curb_white_{side}", 0.02)
    sf = np.zeros(len(c), bool)
    sf[20:22] = True
    ribbon(-hw, hw, sf, "drift_white", "drift_startline")

    # Reifenstapel außen an engen Kurven (sichtbar + Kollision), 2,5 m neben der Randlinie
    runs, cur = [], []
    outer = tight
    for i in range(len(c)):
        if outer[i]:
            sgn = -np.sign(curv[i])
            p = c[i] + nrm[i] * sgn * (hw + 3.0)
            cur.append((p[0] - 476000, z_at(p) - 100, -(p[1] - 5469000)))
        elif cur:
            runs.append(np.array(cur)); cur = []
    if cur:
        runs.append(np.array(cur))
    for r in runs:
        if len(r) < 3:
            continue
        vt = collide.wall_prism(r, thick=0.75, lo=0.0, hi=0.8)
        if vt:
            k.add_mesh("drift_tyres", vt[0], vt[1], "drift_tyre", group="drift_tyres")
    collide.add_walls(k, "1WALL_drift_tyres", runs, "drift_tyre")
    # Leitwand ums Gelände mit Einfahrt im Westen
    pad = pad_polygon()
    ring = np.array(pad.exterior.coords)
    ring = ring[np.hypot(ring[:, 0] - (CENTER[0] - PAD_HALF[0]), ring[:, 1] - CENTER[1]) > ENTRY_W / 2 + 2]
    pts = shapely.LineString(np.array(pad.exterior.coords)).segmentize(2.0).coords
    pts = np.array(pts)
    keep = ~((np.abs(pts[:, 0] - (CENTER[0] - PAD_HALF[0])) < 1.0) & (np.abs(pts[:, 1] - CENTER[1]) < ENTRY_W / 2))
    seg, wall_runs = [], []
    for p, kp in zip(pts, keep):
        if kp:
            seg.append((p[0] - 476000, z_at(p) - 100, -(p[1] - 5469000)))
        elif seg:
            wall_runs.append(np.array(seg)); seg = []
    if seg:
        wall_runs.append(np.array(seg))
    for r in wall_runs:
        vt = collide.wall_prism(r, thick=0.6, lo=0.0, hi=0.9)
        if vt:
            k.add_mesh("drift_barrier", vt[0], vt[1], "drift_concrete", group="drift_barrier")
    collide.add_walls(k, "1WALL_drift_barrier", wall_runs, "drift_concrete")
    # Pylonen an den Scheitelpunkten (nur Optik)
    V, T = [], []
    for i in np.where(tight & (np.abs(curv) == np.maximum.reduce([np.roll(np.abs(curv), s) for s in range(-6, 7)])))[0]:
        sgn = np.sign(curv[i])
        p = c[i] + nrm[i] * sgn * (hw - 0.6)
        z = z_at(p)
        b = len(V)
        V += [(p[0] - 0.2, p[1] - 0.2, z), (p[0] + 0.2, p[1] - 0.2, z), (p[0] + 0.2, p[1] + 0.2, z), (p[0] - 0.2, p[1] + 0.2, z),
              (p[0], p[1], z + 0.55)]
        T += [(b, b + 1, b + 4), (b + 1, b + 2, b + 4), (b + 2, b + 3, b + 4), (b + 3, b, b + 4)]
    if V:
        V, T = np.array(V), np.array(T)
        k.add_mesh("drift_cones", to_ac(V[:, 0], V[:, 1], V[:, 2]), np.vstack([T, T[:, ::-1]]), "drift_cone", group="drift_cones")
    out = BUILD / "drift.kn5"
    k.write(out)
    L = np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
    print(f"Drift-Gelände: Kurs {L:.0f} m, {int(tight.sum())} m Kurven mit Curbs, {len(runs)} Reifenstapel, "
          f"{len(wall_runs)} Leitwand-Stücke -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


def teleport():
    """(Name, UTM-Punkt, Höhe, Kompasskurs) am Start/Ziel."""
    import teleports
    c = centerline()
    t, _, _ = frame(c)
    p = c[21]
    z = teleports.surface_any(p, 103.0) or 103.0
    return ("Drift-Gelände Hockenheim", p, z + 0.5, float(np.degrees(np.arctan2(t[21][0], t[21][1])) % 360))


if __name__ == "__main__":
    {"pad": write_pad, "build": build}[sys.argv[1]]()
