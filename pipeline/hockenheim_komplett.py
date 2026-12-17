"""Alter Hockenheimring im Komplett-Layout.

Im Komplett-Layout liegen GP-Kurs, alte Waldschleife (1966, Geraden + Ostkurve) und die drei Schikanen (Jim Clark,
Ostkurve, Senna; 1970–2001) gleichzeitig. An den Gabelungen (Nordkurven-Ausfahrt, Einmündung der alten Rückgerade,
Schikanen) fährt man, wohin man will.

Dateien in build/hockenheim/komplett (make_track kopiert sie für das Komplett-Layout in den Streckenordner):
  hockenheim_course_komplett.kn5   GP-Kurs; auf der alten Trasse ohne Schultern/Kies/Curbs/Mauern/Tafeln
  hockenheim_altkurs.kn5           Waldschleife ohne Schikanen, nur wo sie vom GP abweicht
  hockenheim_altkurs_schik.kn5     nur die Schikanen-Bögen, wo sie von der geraden Waldschleife abweichen
Flache Dreiecke werden exakt an Polygonkanten geschnitten (keine Doppelflächen/Flimmern, keine Löcher), steile
(Leitplanken, Mauern, Tafeln) nach Schwerpunkt. Vorrang: GP > Schikanen > gerade Waldschleife, nur die Fahrbahn der
jeweils abzweigenden Strecke schneidet in die andere. Höhen: alte Fahrbahn an den Abzweigen auf GP-Höhe, Schikanen
auf Höhe der geraden Schleife, Übergang über 40 m.

    python hockenheim_komplett.py          # bauen -> build/hockenheim/komplett (schreibt nur build/)
"""
import json
import sys

import numpy as np
import shapely
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree

from config import BUILD, ORIGIN_E, ORIGIN_N

KOUT = BUILD / "hockenheim" / "komplett"
FILES = {"gp": "hockenheim_course_komplett.kn5", "hockenheim_alt": "hockenheim_altkurs.kn5",
         "hockenheim_alt_schik": "hockenheim_altkurs_schik.kn5"}
TAPER = 40.0
SEAM_W = 25.0         # m quer: Höhenausgleich an der Naht alte Fahrbahn / GP          # m Höhenangleichung nach dem Abzweig
OPEN = 1.5            # m: schmalere Streifen (Linien-Abweichungen auf gemeinsamen Abschnitten) zählen nicht als Abzweig
ZONE_W = 45.0         # m seitlich: Bereich, in dem Beiwerk der abzweigenden Strecke entstehen darf
KEIL = 10.0           # m: so nah an der GP-Fahrbahn stehen keine Planken/Mauern der alten Strecke (Keil der Gabelungen)
ZONE_L = 30.0         # m längs über den Abzweig hinaus
BIG = shapely.box(455000, 5450000, 485000, 5480000)
ROAD = ("1ROAD_hhr",)  # Fahrbahn: wird auf die Abzweigfläche geschnitten


# ---------------------------------------------------------------- Geometrie
def _open(g, r=OPEN):
    return g.buffer(-r).buffer(r * 1.1).intersection(g)


def _quads(lane, mask, extra):
    """Fläche aus den Abschnitten i..i+1 mit mask[i] & mask[i+1], seitlich half+extra."""
    L = lane.xy + lane.r * (lane.half + extra)[:, None]
    R = lane.xy - lane.r * (lane.half + extra)[:, None]
    n = len(lane.xy)
    i = np.flatnonzero(mask & np.roll(mask, -1))
    j = (i + 1) % n
    q = shapely.polygons(np.stack([L[i], L[j], R[j], R[i]], 1))
    return shapely.union_all(shapely.make_valid(q))


def _zone(lane, own, extra=ZONE_W, grow=ZONE_L):
    """Stationen, deren Mittellinie in own liegt, um grow m längs erweitert -> Fläche ±(half+extra)."""
    m = shapely.contains_xy(own, lane.xy[:, 0], lane.xy[:, 1])
    m = maximum_filter1d(m.astype(np.uint8), 2 * int(grow / lane.step) + 1, mode="wrap").astype(bool)
    return _quads(lane, m, extra)


def clip(pos, idx, keep_flat, keep_steep, uv=None, nrm=None):
    """Flache Dreiecke exakt auf keep_flat schneiden, steile nach Schwerpunkt in keep_steep behalten.
    pos in AC-Koordinaten. -> pos, idx, uv, nrm, flache behaltene Dreiecke als UTM-Polygone."""
    pos = np.asarray(pos, np.float64)
    idx = np.asarray(idx, np.int64).reshape(-1, 3)
    tri = pos[idx]
    c = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(c, axis=1)
    flat = (np.abs(c[:, 1]) > 0.5 * ln) & (np.abs(c[:, 1]) > 2e-6)
    E, N = tri[:, :, 0] + ORIGIN_E, ORIGIN_N - tri[:, :, 2]
    keep = np.zeros(len(idx), bool)
    st = ~flat
    # ganzer Grundriss statt Schwerpunkt – lange
    # Mauer-/Plankenstücke, deren Mitte außerhalb lag, standen quer über der abzweigenden Fahrbahn
    si = np.flatnonzero(st)
    if len(si):
        ring = np.stack([E[si], N[si]], 2)
        keep[si] = shapely.covers(keep_steep, shapely.linestrings(np.concatenate([ring, ring[:, :1]], 1)))
    fi = np.flatnonzero(flat)
    polys = shapely.polygons(np.stack([E[fi], N[fi]], 2))
    inside = shapely.within(polys, keep_flat)
    outside = shapely.disjoint(polys, keep_flat)
    keep[fi[inside]] = True
    kept_polys = [polys[inside]]
    b = fi[~inside & ~outside]
    P = np.zeros((0, 3, 3))
    UVn = None if uv is None else np.zeros((0, 3, 2))
    Nn = None if nrm is None else np.zeros((0, 3, 3))
    if len(b):
        pieces = shapely.intersection(polys[~inside & ~outside], keep_flat)
        parts, pi = shapely.get_parts(pieces, return_index=True)
        ok = (shapely.get_type_id(parts) == 3) & (shapely.area(parts) > 1e-5)
        parts, pi = parts[ok], pi[ok]
        tris, ti = shapely.get_parts(shapely.constrained_delaunay_triangles(parts), return_index=True)
        ok = shapely.area(tris) > 1e-6
        tris, ti = tris[ok], ti[ok]
        if len(tris):
            par = b[pi[ti]]
            q = shapely.get_coordinates(shapely.get_exterior_ring(tris)).reshape(-1, 4, 2)[:, :3]
            A0 = np.stack([E[par], N[par]], 2)
            # Windung wie das Ursprungsdreieck (Vorzeichen der Fläche in E/N)
            sa = lambda v: (v[:, 1, 0] - v[:, 0, 0]) * (v[:, 2, 1] - v[:, 0, 1]) - (v[:, 1, 1] - v[:, 0, 1]) * (v[:, 2, 0] - v[:, 0, 0])
            flip = np.sign(sa(q)) != np.sign(sa(A0))
            q[flip] = q[flip][:, ::-1]
            M = np.stack([A0[:, 1] - A0[:, 0], A0[:, 2] - A0[:, 0]], 2)            # Spalten
            lam = np.linalg.solve(np.repeat(M[:, None], 3, 1), (q - A0[:, None, 0])[..., None])[..., 0]
            w = np.concatenate([1 - lam.sum(-1, keepdims=True), lam], -1)            # (m,3,3)

            def interp(attr):
                return np.einsum("mkj,mjd->mkd", w, np.asarray(attr, np.float64)[idx[par]])
            P = interp(pos)
            P[..., 0] = q[..., 0] - ORIGIN_E
            P[..., 2] = ORIGIN_N - q[..., 1]
            if uv is not None:
                UVn = interp(uv)
            if nrm is not None:
                Nn = interp(nrm)
                Nn /= np.maximum(np.linalg.norm(Nn, axis=-1, keepdims=True), 1e-9)
            kept_polys.append(tris)
    n0 = len(pos)
    pos2 = np.vstack([pos, P.reshape(-1, 3)]).astype(np.float32)
    idx2 = np.vstack([idx[keep], n0 + np.arange(len(P) * 3).reshape(-1, 3)])
    uv2 = None if uv is None else np.vstack([np.asarray(uv, np.float64), UVn.reshape(-1, 2)]).astype(np.float32)
    n2 = None if nrm is None else np.vstack([np.asarray(nrm, np.float64), Nn.reshape(-1, 3)]).astype(np.float32)
    return pos2, idx2, uv2, n2, np.concatenate(kept_polys)


# ---------------------------------------------------------------- Bauablauf
class Komplett:
    def __init__(self):
        self.rules = {}           # lid -> (road_flat, other_flat, other_steep, record_region)
        self.special = {}         # lid -> {Namensanfang: (flat, steep)}
        self.foot = {}            # lid -> Liste UTM-Dreiecke (flach, behalten) in record_region
        self.stats = {}
        self.lanes = {}
        self.alt_z = None
        self.vadj = {}            # lid -> f(pos AC, road) -> pos (Höhen an der Naht nachführen)

    def out(self, lid):
        return KOUT / FILES[lid]

    def wrap(self, k, lid):
        road_flat, other_flat, other_steep, rec = self.rules[lid]
        special = self.special.get(lid, {})
        for g in (road_flat, other_flat, other_steep, rec, *[x for v in special.values() for x in v]):
            shapely.prepare(g)
        orig = k.add_mesh
        foot = self.foot.setdefault(lid, [])
        st = self.stats.setdefault(lid, [0, 0])

        def add(name, pos, idx, material, *a, **kw):
            if getattr(k, "_kx_flush", False):          # flush_groups ruft add_mesh erneut auf: nicht doppelt filtern
                return orig(name, pos, idx, material, *a, **kw)
            a = list(a)
            nrm = kw.pop("normals") if "normals" in kw else (a.pop(0) if a else None)
            uv = kw.pop("uv") if "uv" in kw else (a.pop(0) if a else None)
            if a or kw.pop("tangents", None) is not None:
                raise TypeError("hockenheim_komplett: tangents/weitere Positionsargumente nicht unterstützt")
            road = name in ROAD
            n_in = len(np.asarray(idx).reshape(-1, 3))
            fl, sp = (road_flat, road_flat) if road else (other_flat, other_steep)
            if not road and any(t in name for t in ("WALL", "wall", "rail", "fence", "tyre")):
                fl = sp      # Mauerkronen/Plankenoberseiten wie die Wände schneiden (sonst schwebende Deckel am Fahrbahnrand)
            for pre, (f_, s_) in special.items():
                if name.startswith(pre):
                    fl, sp = f_, s_
            pos2, idx2, uv2, n2, kept = clip(pos, idx, fl, sp, uv, nrm)
            if lid in self.vadj and len(idx2):
                pos2 = self.vadj[lid](pos2, road)
            st[0] += n_in
            st[1] += len(idx2)
            if len(kept) and not name.startswith("hhr_verge_vis"):
                foot.append(kept[shapely.intersects(kept, rec)])
            if len(idx2):
                return orig(name, pos2, idx2, material, normals=n2, uv=uv2, **kw)
        k.add_mesh = add
        flush = k.flush_groups

        def flush_groups(*a, **kw):
            k._kx_flush = True
            try:
                return flush(*a, **kw)
            finally:
                k._kx_flush = False
        k.flush_groups = flush_groups

    def footprint(self, lid):
        parts = [p for p in self.foot.get(lid, []) if len(p)]
        return shapely.union_all(np.concatenate(parts)).buffer(0.02) if parts else shapely.Polygon()

    def adjust(self, lid, lane):
        if lid == "hockenheim_alt":
            assert len(lane.z) == len(self.alt_z)
            lane.z[:] = self.alt_z
        elif lid == "hockenheim_alt_schik":
            lane.z[:] = self.schik_z

    def apexes(self, lid, lane):
        import hockenheim_alt as A
        if lid != "hockenheim_alt":
            return []
        ap = [(470700, 5465140)]                           # Ostkurve
        for (cx, cy), amp, L in A.CHICANES:                # Schikanen-Einfahrten (auf der gemeinsamen Geraden)
            i = int(np.argmin(np.linalg.norm(lane.xy - [cx, cy], axis=1)))
            ap.append(tuple(lane.xy[(i - int(L / 2 / lane.step)) % len(lane.xy)]))
        return ap


def _blend(lane, own, target):
    """lane.z an Stationen mit Mittellinie in own auf target, danach über TAPER m auslaufen."""
    inside = shapely.contains_xy(own, lane.xy[:, 0], lane.xy[:, 1])
    if not inside.any():
        return lane.z.copy(), 0
    from scipy.ndimage import distance_transform_edt
    n = len(lane.z)
    dist, ind = distance_transform_edt(np.tile(~inside, 3), return_indices=True)
    d, near = dist[n:2 * n] * lane.step, ind[0][n:2 * n] % n            # Ring: dreifach gekachelt
    w = np.clip(1 - d / TAPER, 0, 1)
    return lane.z + w * (target[near] - lane.z[near]), int(inside.sum())


def build():
    import hockenheim_alt as A
    import hockenheim_gp as G
    KOUT.mkdir(parents=True, exist_ok=True)
    kx = Komplett()
    w = json.loads((G.OUT / "ways.json").read_text(encoding="utf-8"))
    ways = [w[str(i)] for i in G.GP]
    gp_coords = sum([v["xy"][:-1] for v in ways], []) + ways[-1]["xy"][-1:]
    terrain = G.Terrain(False, bounds=(-7950, -4900, 3500, 5750), block_dir=BUILD / "kn5")   # wie build_layout
    lanes = {}
    for lid, var in A.VARIANTS.items():
        xy0 = np.asarray(json.loads((A.ALT / f"linie_{var['linie']}.json").read_text()), float)
        lanes[lid] = G.Lane(np.vstack([xy0, xy0[:1]]), True, terrain, half=A._half)
    a, s = lanes["hockenheim_alt"], lanes["hockenheim_alt_schik"]
    gl = G.Lane(gp_coords, True, terrain)
    G_ROAD, A_ROAD, S_ROAD = (A._corridor(x, 0.0) for x in (gl, a, s))
    ALT_ONLY = _open(A_ROAD.difference(G_ROAD))
    SCHIK_ONLY = _open(S_ROAD.difference(A_ROAD).difference(G_ROAD))
    Z_ALT = _zone(a, ALT_ONLY)
    Z_SCHIK = _zone(s, SCHIK_ONLY)
    print(f"Abzweig-Fahrbahn: alter Kurs {ALT_ONLY.area:.0f} m² ({len(shapely.get_parts(ALT_ONLY))} Teile), "
          f"Schikanen {SCHIK_ONLY.area:.0f} m² ({len(shapely.get_parts(SCHIK_ONLY))} Teile)")
    rec = shapely.union_all([Z_ALT, Z_SCHIK]).buffer(5)

    # 1) GP: überall, nur nicht auf den Abzweig-Fahrbahnen (steile Teile mit 2,5 m Abstand)
    off_all = shapely.union_all([ALT_ONLY, SCHIK_ONLY])
    kx.rules["gp"] = (BIG, BIG.difference(off_all), BIG.difference(off_all.buffer(2.5)), rec)
    # GP-Kies endet 3,8 m vor der alten Fahrbahn (dort deren Schulter): sonst Kante zur abgesenkten Abzweig-Fahrbahn
    kies = BIG.difference(off_all.buffer(3.8))
    kx.special["gp"] = {"1SAND": (kies, kies)}
    gp = G.build(False, kx=kx)
    GPFOOT = kx.footprint("gp")
    # Höhen: Waldschleife an den Abzweigen auf GP-Höhe, Schikanen auf Höhe der (angeglichenen) Waldschleife
    _, j = cKDTree(gp.xy).query(a.xy)
    kx.alt_z, na = _blend(a, G_ROAD, gp.z[j])
    _, j = cKDTree(a.xy).query(s.xy)
    kx.schik_z, ns = _blend(s, A_ROAD, kx.alt_z[j])
    print(f"Höhenangleichung: alter Kurs {na} Stationen auf GP, Schikanen-Variante {ns} Stationen auf gerader Schleife")

    # Naht zum GP: Höhenunterschied quer über 25 m ausgleichen (Fahrbahn neigt sich zur Gabelung hin), Beiwerk nur
    # bis 3,8 m neben der alten Fahrbahn mitnehmen, damit Schultern außen weiter aufs Gelände treffen
    g_loc = G_ROAD.intersection(rec.buffer(40))
    near = G_ROAD.buffer(SEAM_W).intersection(rec.buffer(10))
    for g_ in (g_loc, near, A_ROAD):
        shapely.prepare(g_)
    tg, ta = cKDTree(gp.xy), cKDTree(a.xy)

    def seam(pos, road):
        pos = pos.copy()
        E, N = pos[:, 0] + ORIGIN_E, ORIGIN_N - pos[:, 2]
        sel = np.flatnonzero(shapely.contains_xy(near, E, N))
        if not len(sel):
            return pos
        pts = shapely.points(E[sel], N[sel])
        w = np.clip(1 - shapely.distance(g_loc, pts) / SEAM_W, 0, 1)
        if not road:
            w *= np.clip(1 - shapely.distance(A_ROAD, pts) / 3.8, 0, 1)
        xy = np.column_stack([E[sel], N[sel]])
        dz = gp.z[tg.query(xy)[1]] - kx.alt_z[ta.query(xy)[1]]
        pos[sel, 1] += (w * dz).astype(pos.dtype)
        seam.max = max(seam.max, float(np.abs(w * dz).max()))
        return pos
    seam.max = 0.0
    kx.vadj["hockenheim_alt"] = seam

    # 2) Schikanen: Fahrbahn nur auf SCHIK_ONLY, Beiwerk in ihrer Zone, nicht auf GP oder der geraden Fahrbahn
    # reine Gras-Optik der Schikanen nicht auf Fahrbahn/Schultern der geraden Schleife (deren Schultern sind befahrbar)
    # nur die Bogenseite: auf der Gegenseite der Geraden bleibt deren eigenes Beiwerk (Planke, Gras)
    side = shapely.get_parts(Z_SCHIK.difference(A_ROAD))
    NEAR = shapely.union_all(side[shapely.intersects(side, SCHIK_ONLY.buffer(0.5))])
    vv = NEAR.difference(A._corridor(a, 3.9)).difference(GPFOOT)
    # Schikanen-Kies nur außen am Bogen (die Gerade ist der Notausgang), Enden rund statt an der Zonengrenze
    kz = shapely.get_parts(SCHIK_ONLY.buffer(17).difference(A._corridor(a, 3.9)))
    kz = shapely.union_all(kz[shapely.intersects(kz, SCHIK_ONLY.buffer(0.5))]).intersection(NEAR).difference(GPFOOT)
    kx.special["hockenheim_alt_schik"] = {"hhr_verge_vis": (vv, vv), "1SAND": (kz, kz)}
    GKEIL = G_ROAD.buffer(KEIL)      # Leitplanke im Keil der Einmündung (Replay: 290 -> 37 km/h)
    kx.rules["hockenheim_alt_schik"] = (SCHIK_ONLY, NEAR.difference(GPFOOT),
                                        NEAR.difference(A_ROAD.buffer(1.0)).difference(GPFOOT).difference(GKEIL), rec)
    A.build_layout("hockenheim_alt_schik", kx=kx)
    SFOOT = kx.footprint("hockenheim_alt_schik")
    # 3) gerade Waldschleife: Beiwerk nicht auf GP- und Schikanen-Flächen
    kx.rules["hockenheim_alt"] = (ALT_ONLY, Z_ALT.difference(GPFOOT).difference(SFOOT).difference(SCHIK_ONLY),
                                  Z_ALT.difference(GPFOOT).difference(SFOOT.buffer(0.5)).difference(SCHIK_ONLY.buffer(1.0)).difference(GKEIL),
                                  rec)
    A.build_layout("hockenheim_alt", kx=kx)
    print(f"Naht zum GP: Höhenausgleich bis {seam.max * 100:.0f} cm")
    for lid, (n_in, n_out) in kx.stats.items():
        f = kx.out(lid)
        print(f"  {f.name}: {n_out}/{n_in} Dreiecke, {f.stat().st_size / 1e6:.1f} MB")
    (KOUT / "flaechen.wkb").write_bytes(shapely.to_wkb(shapely.GeometryCollection(
        [ALT_ONLY, SCHIK_ONLY, Z_ALT, Z_SCHIK, GPFOOT, SFOOT])))
    print("fertig ->", KOUT)


def cap_schreiben():
    """Punktwolke (UTM, Höhe) von Fahrbahn + Schultern der alten Strecke und der Schikanen -> KOUT/cap.npz.
    hhr_trasse.cap drückt damit beim Blockbau Gelände und Wege unter die Fahrbahn."""
    import kn5_merge
    xy, z = [], []
    for lid in ("hockenheim_alt", "hockenheim_alt_schik"):
        for m in kn5_merge.parse((KOUT / FILES[lid]).read_bytes())[2]:
            if m["name"].startswith("1ROAD_hhr") or "shoulder" in m["name"]:
                v = m["v"][:, :3].astype(np.float64)
                xy.append(np.column_stack([v[:, 0] + ORIGIN_E, ORIGIN_N - v[:, 2]]))
                z.append(v[:, 1] + 100.0)
    xy, z = np.vstack(xy), np.concatenate(z)
    np.savez(KOUT / "cap.npz", xy=xy, z=z)
    print(f"cap.npz: {len(z)} Punkte, Höhe {z.min():.2f}–{z.max():.2f} m")


def main():
    if sys.argv[1:2] in ([], ["bau"]):
        build()
        cap_schreiben()
    elif sys.argv[1:2] == ["cap"]:
        cap_schreiben()


if __name__ == "__main__":
    main()
