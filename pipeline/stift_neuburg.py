"""Stift Neuburg (Abtei Neuburg, Heidelberg-Ziegelhausen).

Ausgangslage: Die Gebäude der Abtei standen schon (LoD2, Standardfassaden), aber kein Weg führte hin – der Stiftweg
fehlte im Netz (die Extraktion nimmt außerhalb des Stadtkerns keine Anliegerstraßen mit).

Teile:
  Anbindung   extra_wege.WAYS: Stiftweg von der L 534 (In der Neckarhelle) bis zum oberen Parkplatz, Hofzufahrt
              (Klosterhof), Zufahrt Gästeparkplatz, Tor zum Kirchenvorplatz.
  Flächen     Parkplätze und Wendeflächen als Zusatzbelag -> data/osm/stift_paved.wkb (build._paved_extra_for).
  Fassaden    Gebäude im Klosterbezirk bekommen den Typ „burghouse“ (heller Putz, Sandsteingewände), keine Laden-
              Erdgeschosse; Kirche (Sandstein) und Scheune bleiben (build.building_styles ruft styles()).
  Mauern      Klostermauern aus OSM (barrier=wall) als eigene Datei build/stift_neuburg.kn5, mit Kollision, an Wegen,
              Flächen und Gebäuden unterbrochen.

    python stift_neuburg.py scan     liest Flächen/Mauern/Gebäude aus dem OSM-Extrakt -> data/osm/stift_neuburg.pkl
    python stift_neuburg.py          -> stift_paved.wkb + build/stift_neuburg.kn5
Danach Blöcke 479_5474 und 481_5474 neu bauen. Daten © OpenStreetMap-Mitwirkende (ODbL).
"""
import pickle
import sys

import numpy as np
import shapely

from config import BUILD, OSM_DIR

FILE = OSM_DIR / "stift_neuburg.pkl"
PAVED = OSM_DIR / "stift_paved.wkb"
BEZIRK = 171811716                                   # amenity=monastery „Abtei Neuburg“
PARK = (171812008, 243502846, 171812007, 396606971)  # Parkplätze (öffentlich / Gäste)
MAUERN = (171812001, 171812009, 171812011, 171812013)
STRASSEN = (24653259, 1149117576, 1456095933, 308609215, 386621331, 171811999, 24767830)
# Wendeflächen (Ost, Nord, Radius m): oberes Ende des Stiftwegs, Klosterhof, Kirchenvorplatz
WENDEN = ((481128.0, 5474347.0, 6.5), (481162.0, 5474155.0, 7.0), (481109.0, 5474107.0, 5.0))
MAUER_H, MAUER_D = 2.3, 0.5
TELEPORT = ("Stift Neuburg", 481079, 5474116, None)


def scan():
    import osmium
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    box = (8.7385, 49.4170, 8.7450, 49.4215)
    want = {BEZIRK, *PARK, *MAUERN}
    out = dict(flaechen={}, mauern={}, gebaeude=[])

    class H(osmium.SimpleHandler):
        def way(self, w):
            t = w.tags
            if w.id not in want and "building" not in t:
                return
            try:
                ll = np.array([(n.lon, n.lat) for n in w.nodes])
            except Exception:
                return
            if len(ll) < 2:
                return
            if w.id not in want and not ((ll[:, 0] > box[0]) & (ll[:, 0] < box[2]) & (ll[:, 1] > box[1]) & (ll[:, 1] < box[3])).all():
                return
            x, y = tr.transform(ll[:, 0], ll[:, 1])
            xy = np.stack([x, y], 1)
            if w.id in MAUERN:
                out["mauern"][w.id] = xy
            elif w.id in want:
                out["flaechen"][w.id] = xy
            elif len(xy) > 3:
                out["gebaeude"].append(xy)

    H().apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True)
    miss = want - set(out["flaechen"]) - set(out["mauern"])
    if miss:
        raise SystemExit(f"nicht gefunden: {sorted(miss)}")
    with open(FILE, "wb") as f:
        pickle.dump(out, f)
    print(f"{len(out['flaechen'])} Flächen, {len(out['mauern'])} Mauern, {len(out['gebaeude'])} Gebäude -> {FILE}")


_D = None


def _daten():
    global _D
    if _D is None:
        _D = pickle.load(open(FILE, "rb")) if FILE.exists() else None
    return _D


def bezirk():
    """Klosterbezirk als Polygon (oder None, wenn nicht gescannt)."""
    d = _daten()
    return None if d is None else shapely.Polygon(d["flaechen"][BEZIRK])


def styles(ke, kn, c, cats, colors, gf):
    """Fassaden im Klosterbezirk (Aufruf aus build.building_styles, Block 481_5474)."""
    if (ke, kn) != (481, 5474):
        return
    bz = bezirk()
    if bz is None:
        return
    inn = shapely.contains_xy(bz.buffer(12.0), c[:, 0], c[:, 1])
    hof = inn & ~np.isin(cats, ["church", "barn", "hidden"])
    cats[hof], colors[hof] = "burghouse", 1
    gf[inn] = False


def _gebaeude():
    return shapely.union_all([shapely.Polygon(g) for g in _daten()["gebaeude"] if len(g) > 3]).buffer(0)


def paved():
    """Parkplätze + Wendeflächen, ohne Gebäude."""
    d = _daten()
    parts = [shapely.Polygon(d["flaechen"][i]).buffer(0.6) for i in PARK]
    parts += [shapely.Point(e, n).buffer(r) for e, n, r in WENDEN]
    g = shapely.union_all(parts).difference(_gebaeude().buffer(0.8))
    return shapely.MultiPolygon([q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > 1.0])


def _mauer_stuecke():
    """Mauerlinien, an Wegen, Zusatzflächen und Gebäuden unterbrochen -> [LineString]."""
    from roads import load_roads
    d = _daten()
    rs = [r for r in load_roads() if r["id"] in STRASSEN or r["line"].distance(bezirk()) < 30]
    frei = shapely.union_all([r["line"].buffer(r["w"] / 2 + 1.2) for r in rs] + [paved().buffer(0.8), _gebaeude().buffer(0.3)])
    out = []
    for i in MAUERN:
        g = shapely.LineString(d["mauern"][i]).difference(frei)
        out += [q for q in getattr(g, "geoms", [g]) if q.geom_type == "LineString" and q.length > 1.5]
    return out


def build():
    import facades
    from build import to_ac
    from geo import sample
    from kn5 import KN5
    pv = paved()
    PAVED.write_bytes(shapely.to_wkb(pv))
    print(f"Zusatzbelag: {len(pv.geoms)} Flächen, {pv.area:.0f} m² -> {PAVED}")
    k = KN5("stift_neuburg")
    mat = facades.ensure_material(k, "burgwall", 13)
    bw, fh = facades.CATS["burgwall"]
    P, UV, I, NR, n0, laenge = [], [], [], [], 0, 0.0
    for ln in _mauer_stuecke():
        s = np.linspace(0, ln.length, max(2, int(np.ceil(ln.length / 2.0)) + 1))
        xy = np.array([ln.interpolate(float(v)).coords[0] for v in s])
        t = np.gradient(xy, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        z0 = np.asarray(sample(xy[:, 0], xy[:, 1]), float)
        z0 = np.minimum(z0, np.asarray(sample(*(xy + nrm * MAUER_D).T), float)) - 0.4      # Fuß etwas im Boden
        z1 = np.asarray(sample(xy[:, 0], xy[:, 1]), float) + MAUER_H
        a, b = xy - nrm * MAUER_D / 2, xy + nrm * MAUER_D / 2
        m = len(s)
        # Querschnitt je Station: a unten, a oben, b oben, b unten
        ring = np.stack([np.column_stack([a, z0]), np.column_stack([a, z1]), np.column_stack([b, z1]), np.column_stack([b, z0])], 1)
        ac_n = lambda nx, ny, nz: np.stack([nx, nz, -ny], 1).astype(np.float32)   # Normale UTM -> AC
        nul = np.zeros(m)
        seiten = {(0, 1): ac_n(-nrm[:, 0], -nrm[:, 1], nul), (1, 2): ac_n(nul, nul, nul + 1), (2, 3): ac_n(nrm[:, 0], nrm[:, 1], nul)}
        for q0, q1, du in ((0, 1, 0.0), (1, 2, 0.0), (2, 3, 0.0)):       # Seite a, Krone, Seite b
            v = np.empty((m, 2, 3)); v[:, 0], v[:, 1] = ring[:, q0], ring[:, q1]
            uv = np.empty((m, 2, 2))
            uv[:, :, 0] = (s / bw)[:, None]
            h0 = v[:, 0, 2] - z1; h1 = v[:, 1, 2] - z1
            if (q0, q1) == (1, 2):
                uv[:, 0, 1], uv[:, 1, 1] = 0.0, -MAUER_D / fh
            else:
                uv[:, 0, 1], uv[:, 1, 1] = -h0 / fh, -h1 / fh
            idx = []
            for j in range(m - 1):
                p0, p1, p2, p3 = 2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2
                idx += [(p0, p1, p2), (p0, p2, p3)] if (q0, q1) != (2, 3) else [(p0, p1, p2), (p0, p2, p3)]
            P.append(to_ac(v[:, :, 0].ravel(), v[:, :, 1].ravel(), v[:, :, 2].ravel()))
            UV.append(uv.reshape(-1, 2))
            NR.append(np.repeat(seiten[(q0, q1)], 2, 0))
            I.append(np.array(idx) + n0)
            n0 += 2 * m
        for e in (0, m - 1):                                              # Stirnflächen
            v = ring[e]
            P.append(to_ac(v[:, 0], v[:, 1], v[:, 2]))
            UV.append(np.array([[0, -(v[0, 2] - z1[e]) / fh], [0, 0], [MAUER_D / bw, 0], [MAUER_D / bw, -(v[3, 2] - z1[e]) / fh]]))
            sg = -1.0 if e == 0 else 1.0
            NR.append(np.tile(ac_n(np.array([sg * t[e, 0]]), np.array([sg * t[e, 1]]), np.zeros(1)), (4, 1)))
            I.append(np.array([(0, 1, 2), (0, 2, 3)]) + n0)
            n0 += 4
        laenge += ln.length
    if P:
        P, UV, I, NR = np.vstack(P), np.vstack(UV).astype(np.float32), np.vstack(I), np.vstack(NR)
        I2 = np.vstack([I, I[:, ::-1]])                                   # beidseitig sichtbar (Windung egal)
        k.add_mesh("1WALL_stift_mauer", P, I2, mat, normals=NR, uv=UV, cast_shadows=True, lod_out=900.0)
    out = BUILD / "stift_neuburg.kn5"
    k.write(out)
    print(f"Mauern: {laenge:.0f} m -> {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    scan() if sys.argv[1:] == ["scan"] else build()
