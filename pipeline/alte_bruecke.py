"""Alte Brücke Heidelberg (Karl-Theodor-Brücke) mit Brückentor – eigenständig gestaltet.

Vorher: Betonbalken auf sechs eckigen Stützen, das Tor ein flacher LoD2-Block quer über der Fahrbahn (mit Kollision -> Brücke von Süden nicht befahrbar).

Nachbau frei nach dem Vorbild (keine Fotos als Textur, Maße aus OSM/LoD2/DOM):
  - neun Bögen aus rotem Sandstein (Material „burgwall“ wie Schloss/Tiefburg), acht Pfeiler mit spitzen Vorlagen
    und Pyramidenabdeckung auf beiden Seiten, massive Brüstung, Kopfsteinpflaster
  - zwei Denkmalkanzeln auf der Westseite (2. Pfeiler von Süden und von Norden) mit Sockel und stilisierter Figur
  - Brückentor am Südende: zwei weiße Rundtürme mit Schieferhauben (welsche Haube mit Laterne), Torbau dazwischen,
    Durchfahrt 3 m breit
Lage und Höhe des Decks bleiben wie bisher (bridges.profile); die Bogenteilung weicht Straßen unter der Brücke aus.

Einbindung: build.add_bridge (Weg WAY) und build.add_buildings (lod2_mask entfernt den LoD2-Block des Tors).
"""
import numpy as np
import shapely

import bridges
import facades
import textures

WAY = 5209247
GATE_C = (478935.0, 5473444.9)      # Mitte des LoD2-Torblocks (14,0 x 5,9 m)
N_ARCH = 9
PIER_T = 4.0                        # Pfeilerdicke in Brückenrichtung
CROWN = 1.25                        # Stein über dem Bogenscheitel
PAR_H, PAR_T = 1.0, 0.45            # Brüstung
CUT = 3.2                           # Ausladung der Pfeilervorlagen
TOWER_R, TOWER_DX = 2.75, 4.25
MAT_PUTZ, MAT_SLATE, MAT_SETT = "ab_putz", "ab_schiefer", "ab_pflaster"


def lod2_mask(ke, kn, centers):
    """LoD2-Gebäude, die das Modell ersetzt (der Torblock)."""
    c = np.asarray(centers, float)
    if (ke, kn) != (478, 5473) or len(c) == 0:
        return np.zeros(len(c), bool)
    return np.hypot(c[:, 0] - GATE_C[0], c[:, 1] - GATE_C[1]) < 4.0


def _sett_dds():
    S, n = 512, 32
    rng = np.random.default_rng(77)
    img = np.full((S, S, 3), (112, 104, 97), float)
    img += textures._noise(S, [(1.0, 5), (7, 4), (40, 3)], 91)[..., None]
    c = S // n
    for row in range(n):
        y0 = row * c
        sh = (c // 2) if row % 2 else 0
        for col in range(n + 1):
            x0 = col * c - sh
            img[y0 + 1:y0 + c - 1, max(0, x0 + 1):max(0, min(S, x0 + c - 1))] += rng.uniform(-11, 11)
            if 0 <= x0 < S:
                img[y0:y0 + c, x0:x0 + 1] *= 0.6
        img[y0:y0 + 1] *= 0.6
    from PIL import Image
    return textures.dds_bc1(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)))


def deck_material(k):
    k.add_texture(f"{MAT_SETT}.dds", _sett_dds())
    k.add_material(MAT_SETT, "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.05,
                                            "ksSpecularEXP": 12.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                   {"txDiffuse": f"{MAT_SETT}.dds"})
    return MAT_SETT


class Soup:
    """Dreiecke je Material; jedes Dreieck wird so gedreht, dass seine Normale in Richtung „out“ zeigt."""

    def __init__(self):
        self.d = {}

    def add(self, mat, tris, out):
        tris = np.asarray(tris, float).reshape(-1, 3, 3)
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        ok = np.linalg.norm(n, axis=1) > 1e-9
        tris, n = tris[ok], n[ok]
        o = np.broadcast_to(np.asarray(out, float), n.shape) if not callable(out) else out(tris.mean(1))
        flip = (n * o).sum(1) < 0
        tris[flip] = tris[flip][:, ::-1]
        self.d.setdefault(mat, []).append(tris)

    def quad(self, mat, a, b, c, d, out):
        self.add(mat, [[a, b, c], [a, c, d]], out)

    def strip(self, mat, A, B, out):
        A, B = np.asarray(A, float), np.asarray(B, float)
        t = np.concatenate([np.stack([A[:-1], A[1:], B[1:]], 1), np.stack([A[:-1], B[1:], B[:-1]], 1)])
        self.add(mat, t, out)

    def box(self, mat, lo, hi, faces="xXyYzZ"):
        (x0, y0, z0), (x1, y1, z1) = lo, hi
        f = {"x": ([x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1], (-1, 0, 0)),
             "X": ([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], (1, 0, 0)),
             "y": ([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], (0, -1, 0)),
             "Y": ([x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1], (0, 1, 0)),
             "z": ([x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], (0, 0, -1)),
             "Z": ([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], (0, 0, 1))}
        for key in faces:
            a, b, c, d, o = f[key]
            self.quad(mat, a, b, c, d, o)

    def lathe(self, mat, cx, cy, prof, n=16):
        """Drehkörper um die senkrechte Achse; prof = [(Radius, Höhe), …] von unten nach oben."""
        ang = np.linspace(0, 2 * np.pi, n + 1)
        rings = [np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang), np.full(n + 1, z)]) for r, z in prof]

        def out(c):
            o = c - [cx, cy, 0]
            o[:, 2] = 0
            return o
        for (r0, z0), (r1, z1), A, B in zip(prof[:-1], prof[1:], rings[:-1], rings[1:]):
            if abs(z1 - z0) < 1e-6:                               # waagrechter Ring (Gesims-Ober-/Unterseite)
                self.strip(mat, A, B, (0, 0, 1.0 if r1 < r0 else -1.0))
            else:
                self.strip(mat, A, B, out)

    def emit(self, k, e0, n0, to_ac, name, lod_out=2500.0):
        for mat, parts in self.d.items():
            t = np.vstack(parts)
            nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
            flat = np.abs(nrm[:, 2]) > 0.7
            tx = np.column_stack([-nrm[:, 1], nrm[:, 0]])
            tx /= np.maximum(np.linalg.norm(tx, axis=1, keepdims=True), 1e-9)
            lx, ly, lz = t[:, :, 0] - e0, t[:, :, 1] - n0, t[:, :, 2]
            u = np.where(flat[:, None], lx / 4.0, (lx * tx[:, None, 0] + ly * tx[:, None, 1]) / 4.0)
            v = np.where(flat[:, None], ly / 3.0, -lz / 3.0)
            P = to_ac(t[:, :, 0].ravel(), t[:, :, 1].ravel(), t[:, :, 2].ravel())
            Pn = np.cross(P[1::3] - P[0::3], P[2::3] - P[0::3])
            Pn /= np.maximum(np.linalg.norm(Pn, axis=1, keepdims=True), 1e-9)
            k.add_mesh(f"{name}_{mat}", P, np.arange(len(P)).reshape(-1, 3), mat,
                       normals=np.repeat(Pn, 3, axis=0).astype(np.float32),
                       uv=np.column_stack([u.ravel(), v.ravel()]).astype(np.float32), lod_out=lod_out,
                       group=f"{name}_{mat}_{k.root_name}")


def _layout(L, blocked):
    """Bogenöffnungen [(a, b), …]: neun gleiche Bögen; die Widerlagerlängen werden so gewählt, dass kein Pfeiler
    auf einer Straße/einem Gleis unter der Brücke steht (blocked = Liste gesperrter s-Bereiche)."""
    best = None
    for dev in np.arange(0.0, 9.01, 0.5):
        for a_s, a_n in ((3.0 + dev, 3.0), (3.0, 3.0 + dev), (3.0 + dev, 3.0 + dev), (3.0 + dev, 3.0 + dev / 2)):
            span = (L - a_s - a_n - (N_ARCH - 1) * PIER_T) / N_ARCH
            arches = [(a_s + i * (span + PIER_T), a_s + i * (span + PIER_T) + span) for i in range(N_ARCH)]
            bad = sum(1 for lo, hi in blocked if not any(a + 0.4 <= lo and hi <= b - 0.4 for a, b in arches))
            if best is None or bad < best[0]:
                best = (bad, arches)
            if bad == 0:
                return arches
    return best[1]


def build(k, w, deck_w, e0, n0, to_ac, avoid=None):
    """Steinkörper, Brüstung, Denkmäler und Brückentor. Das Deck (Fahrbahn, Physik) baut build.add_bridge."""
    s, xy, z, zg = bridges.profile(w)
    L = float(s[-1])
    half = deck_w / 2
    tan = np.gradient(xy, axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    nrm = np.column_stack([-tan[:, 1], tan[:, 0]])            # +nrm = links in Fahrtrichtung S -> N = Westen
    stone = facades.ensure_material(k, "burgwall", 13)
    for name, col, spec in ((MAT_PUTZ, (233, 227, 214), 0.05), (MAT_SLATE, (50, 53, 60), 0.25)):
        k.add_texture(f"{name}.dds", textures.flat_dds(col))
        k.add_material(name, "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": spec,
                                            "ksSpecularEXP": 25.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": f"{name}.dds"})

    def at(sv, off, zz):
        sv = np.atleast_1d(np.asarray(sv, float))
        p = np.column_stack([np.interp(sv, s, xy[:, 0]), np.interp(sv, s, xy[:, 1])])
        nn = np.column_stack([np.interp(sv, s, nrm[:, 0]), np.interp(sv, s, nrm[:, 1])])
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
        q = p + nn * np.asarray(off, float).reshape(-1, 1)
        return np.column_stack([q, np.broadcast_to(np.asarray(zz, float), (len(sv),))])

    def zd(sv):
        return np.interp(sv, s, z)

    def zb(sv):
        return np.interp(sv, s, zg)

    def nvec(sv):
        return np.array([np.interp(sv, s, nrm[:, 0]), np.interp(sv, s, nrm[:, 1]), 0.0])

    def tvec(sv):
        return np.array([np.interp(sv, s, tan[:, 0]), np.interp(sv, s, tan[:, 1]), 0.0])

    blocked = []
    if avoid is not None and not avoid.is_empty:
        hit = shapely.LineString(xy).intersection(avoid)
        line = shapely.LineString(xy)
        for g in getattr(hit, "geoms", [hit]):
            if g.geom_type == "LineString" and g.length > 0.2:
                a, b = sorted((line.project(shapely.Point(g.coords[0])), line.project(shapely.Point(g.coords[-1]))))
                blocked.append((a, b))
    arches = _layout(L, blocked)
    S = Soup()
    springs = []
    for a, b in arches:
        span = b - a
        u = (1 - np.cos(np.linspace(0, np.pi, 19))) / 2
        sv = a + u * span
        zc = float(zd(np.linspace(a, b, 15)).min()) - CROWN
        base = float(min(zb(a), zb(b)))
        rise = max(1.5, min(0.38 * span, zc - (base + 1.0)))
        zs = zc - rise
        springs.append(zs)
        za = zs + rise * np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1))
        S.strip(stone, at(sv, half, za), at(sv, -half, za), (0, 0, -1))                  # Bogenlaibung
        for sg in (1, -1):                                                               # Stirnwände
            S.strip(stone, at(sv, sg * half, zd(sv)), at(sv, sg * half, za), nvec((a + b) / 2) * sg)
    solid = [(0.0, arches[0][0], None, springs[0])] + \
            [(arches[i][1], arches[i + 1][0], springs[i], springs[i + 1]) for i in range(N_ARCH - 1)] + \
            [(arches[-1][1], L, springs[-1], None)]
    piers = []
    for i, (p0, p1, zl, zr) in enumerate(solid):
        if p1 - p0 < 0.05:
            continue
        mid = (p0 + p1) / 2
        bot = float(min(zb(p0), zb(p1), zb(mid))) - 2.0
        sv = np.linspace(p0, p1, 3)
        for sg in (1, -1):
            S.strip(stone, at(sv, sg * half, zd(sv)), at(sv, sg * half, bot), nvec(mid) * sg)
        if zl is not None:                                                              # Fläche zum Bogen davor
            S.quad(stone, *at([p0, p0], [half, -half], bot), *at([p0, p0], [-half, half], zl), -tvec(p0))
        if zr is not None:
            S.quad(stone, *at([p1, p1], [half, -half], bot), *at([p1, p1], [-half, half], zr), tvec(p1))
        if zl is None or zr is None:
            continue
        zt = min(max(zl, zr) + 1.8, float(zd(mid)) - 2.9)
        piers.append((p0, p1, mid, zt))
        c0 = at([mid], [0.0], bot)[0]

        def away(c, c0=c0):
            o = c - c0
            o[:, 2] = np.maximum(o[:, 2] - (zt - bot), 0.0) * 4      # Seitenflächen waagrecht, Abdeckung nach oben
            return o
        for sg in (1, -1):                                                              # spitze Pfeilervorlagen
            e0p, e1p = at([p0], [sg * half], bot)[0], at([p1], [sg * half], bot)[0]
            ap = at([mid], [sg * (half + CUT)], bot)[0]
            up = np.array([0, 0, zt - bot])
            S.quad(stone, e0p, ap, ap + up, e0p + up, away)
            S.quad(stone, ap, e1p, e1p + up, ap + up, away)
            top = at([mid], [sg * half], zt + 2.4)[0]
            S.add(stone, [[e0p + up, ap + up, top], [ap + up, e1p + up, top]], away)

    # Brüstung (massiv, beidseitig) + Kollision an der Innenkante
    sv = s
    col = []
    for sg in (1, -1):
        o_out, o_in = sg * half, sg * (half - PAR_T)
        zt = zd(sv) + PAR_H
        nn = nvec(L / 2) * sg
        S.strip(stone, at(sv, o_out, zd(sv) - 0.05), at(sv, o_out, zt), nn)
        S.strip(stone, at(sv, o_in, zd(sv) - 0.05), at(sv, o_in, zt), -nn)
        S.strip(stone, at(sv, o_out, zt), at(sv, o_in, zt), (0, 0, 1))
        for se, tv in ((0.0, -tvec(0.0)), (L, tvec(L))):
            S.quad(stone, *at([se, se], [o_out, o_in], zd(se)), *at([se, se], [o_in, o_out], zd(se) + PAR_H), tv)
        A, B = at(sv, o_in, zd(sv) - 0.2), at(sv, o_in, zt + 0.3)
        col.append(np.concatenate([np.stack([A[:-1], A[1:], B[1:]], 1), np.stack([A[:-1], B[1:], B[:-1]], 1)]))

    # Denkmalkanzeln auf der Westseite: 2. Pfeiler von Süden (Kurfürst) und von Norden (Minerva)
    for pi in (1, len(piers) - 2):
        if not (0 <= pi < len(piers)):
            continue
        p0, p1, mid, zt = piers[pi]
        ztop = float(zd(mid))
        o0, o1 = half, half + 2.6
        a, b = p0 - 0.4, p1 + 0.4
        cs = [at([a], [o0], 0)[0], at([b], [o0], 0)[0], at([b], [o1], 0)[0], at([a], [o1], 0)[0]]
        cen = np.mean(cs, axis=0)

        def out_h(c, cen=cen):
            o = c - cen
            o[:, 2] = 0
            return o
        for q0, q1 in ((cs[1], cs[2]), (cs[2], cs[3]), (cs[3], cs[0])):
            lo, hi = np.array([0, 0, zt + 1.0]), np.array([0, 0, ztop + PAR_H])
            S.quad(stone, q0 + lo, q1 + lo, q1 + hi, q0 + hi, out_h)
        up = np.array([0, 0, ztop])
        S.quad(stone, cs[0] + up, cs[1] + up, cs[2] + up, cs[3] + up, (0, 0, 1))          # Kanzelboden
        S.quad(stone, *(q + [0, 0, zt + 1.0] for q in cs), (0, 0, -1))
        # Sockel, Gesims und stilisierte Figur
        c = at([mid], [half + 1.35], 0)[0]
        for hw, z0, z1 in ((1.05, 0.0, 0.45), (0.8, 0.45, 3.1), (0.95, 3.1, 3.4)):
            S.box(stone, (c[0] - hw, c[1] - hw, ztop + z0), (c[0] + hw, c[1] + hw, ztop + z1), "xXyYZ")
        S.lathe(stone, c[0], c[1], [(0.42, ztop + 3.4), (0.36, ztop + 4.6), (0.44, ztop + 5.3), (0.26, ztop + 5.75),
                                    (0.24, ztop + 5.9), (0.3, ztop + 6.15), (0.2, ztop + 6.4), (0.0, ztop + 6.5)], n=8)

    # Brückentor: zwei Rundtürme mit welscher Haube, Torbau dazwischen
    zr = float(z[0])
    eave = zr + 14.5
    cx, cy = GATE_C
    for sg in (-1, 1):
        tx = cx + sg * TOWER_DX
        S.lathe(stone, tx, cy, [(TOWER_R + 0.12, zr - 7.5), (TOWER_R + 0.12, zr + 1.2), (TOWER_R, zr + 1.2)])
        S.lathe(MAT_PUTZ, tx, cy, [(TOWER_R, zr + 1.2), (TOWER_R, eave - 0.35)])
        S.lathe(stone, tx, cy, [(TOWER_R, eave - 0.35), (TOWER_R + 0.3, eave - 0.35), (TOWER_R + 0.3, eave),
                                (TOWER_R - 0.1, eave)])
        hood = [(TOWER_R + 0.3, 0.0), (TOWER_R + 0.05, 0.55), (2.5, 1.4), (1.95, 2.5), (1.25, 3.3), (1.05, 3.7),
                (1.05, 4.9), (1.32, 5.0), (1.1, 5.5), (0.55, 6.3), (0.18, 7.0), (0.07, 8.4), (0.0, 8.8)]
        S.lathe(MAT_SLATE, tx, cy, [(r, eave + h) for r, h in hood])
        ang = np.linspace(0, 2 * np.pi, 9)
        A = np.column_stack([tx + TOWER_R * np.cos(ang), cy + TOWER_R * np.sin(ang), np.full(9, zr - 3.0)])
        B = A + [0, 0, 9.0]
        col.append(np.concatenate([np.stack([A[:-1], A[1:], B[1:]], 1), np.stack([A[:-1], B[1:], B[:-1]], 1)]))
    gx = TOWER_DX - TOWER_R + 0.25
    S.box(MAT_PUTZ, (cx - gx, cy - 1.3, zr + 4.4), (cx + gx, cy + 1.3, zr + 10.0), "yYz")
    S.box(stone, (cx - gx, cy - 1.42, zr + 9.75), (cx + gx, cy + 1.42, zr + 10.0), "yYz")
    r0, r1 = np.array([cx - gx, cy, zr + 11.9]), np.array([cx + gx, cy, zr + 11.9])
    for sy in (-1, 1):
        e0g, e1g = np.array([cx - gx, cy + sy * 1.6, zr + 10.0]), np.array([cx + gx, cy + sy * 1.6, zr + 10.0])
        S.quad(MAT_SLATE, e0g, e1g, r1, r0, (0, sy, 1))
    S.emit(k, e0, n0, to_ac, "altebruecke")
    # Kollision: Brüstungs-Innenkanten und Turmschäfte (beidseitig)
    t = np.vstack(col)
    t = np.vstack([t, t[:, ::-1]])
    P = to_ac(t[:, :, 0].ravel(), t[:, :, 1].ravel(), t[:, :, 2].ravel())
    k.add_mesh("brwall_altebruecke", P, np.arange(len(P)).reshape(-1, 3), "concrete", cast_shadows=False,
               visible=True, renderable=False, group=f"1WALL_{k.root_name}")
    return dict(arches=[(round(a, 1), round(b, 1)) for a, b in arches], blocked=[(round(a, 1), round(b, 1)) for a, b in blocked])
