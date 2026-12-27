"""Eben befestigte Flächen mit fester Höhe.

Skatepark: Unter dem Nordfeld der Brücke liegt im Geländemodell
eine Böschung bis 113 m (DGM unter dem Überbau interpoliert); real sind dort der überdachte Skatepark
(OSM 138561326, Beton) und daneben ein Basketballplatz (OSM 1136460172) – eben auf Uferhöhe.

Jede Fläche wird
  - als befestigte Zusatzfläche eingebaut (build._paved_extra_for -> Asphalt, Fahrbahnphysik) und
  - in build.build_tile auf ihre Höhe gelegt (Gelände und Fahrbahnhöhe innen, außen auf BLEND m übergeblendet).
"""
import numpy as np
import shapely

BLEND = 2.0
AREAS = [
    # Ernst-Walz-Brücke: Grundriss des Nordfelds (Wandscheibe s = 186,6 bis Widerlager s = 223,7, q = ±13,9 aus
    # ernst_walz.to_utm) + Skatepark + Basketballplatz; Höhe = umgebende Uferwiese
    dict(name="skatepark_ewb", z=106.45, polys=[
        [(476562.2, 5473234.5), (476534.4, 5473233.8), (476533.6, 5473270.9), (476561.4, 5473271.6)],
        [(476530.9, 5473246.6), (476530.6, 5473265.3), (476559.7, 5473265.9), (476559.9, 5473258.5), (476560.1, 5473247.1)],
        [(476506.0, 5473247.2), (476506.0, 5473248.5), (476509.3, 5473252.4), (476522.9, 5473257.7), (476529.5, 5473258.1),
         (476529.7, 5473244.1), (476525.5, 5473242.4), (476505.7, 5473235.7), (476505.7, 5473240.7), (476505.7, 5473242.0)],
    ]),
    # Messplatz Kirchheim: OSM 26709317 place=square, surface=asphalt, 16.910 m²; lag außerhalb der Zusatzflächen (Gras-Physik). DGM 106,3–108,1 m, als geneigte
    # Ebene (0,8 %, Rest p95 0,26 m) statt fester Höhe: z = z0 + gx·(E − e0) + gy·(N − n0)
    dict(name="messplatz_kirchheim", road_blend=False, plane=(476519.1, 5471008.3, 107.166, -0.001985, 0.007983), polys=[
        [(476493.9, 5471109.0), (476503.6, 5471106.9), (476504.8, 5471106.6), (476537.2, 5471100.7), (476576.8, 5471092.0), (476566.4, 5471010.7), (476553.3, 5470911.7), (476509.8, 5470919.7), (476474.9, 5470927.1), (476460.8, 5470929.5), (476448.5, 5470935.0), (476452.6, 5470955.8), (476465.9, 5470952.7), (476466.2, 5470954.0), (476471.2, 5470977.0), (476471.5, 5470978.2), (476472.1, 5470980.7), (476466.8, 5470990.0), (476475.3, 5471028.9), (476493.9, 5471109.0)],
    ]),
]
_G = None
_UNPAVED = []                                  # nur Gelände, keine Befestigung (steinsberg.py)


def _geoms():
    global _G
    if _G is None:
        _G = []
        import feldparkplatz                  # Parkplatz im Handschuhsheimer Feld (feldparkplatz.py)
        fa = feldparkplatz.flat_area()
        for a in AREAS + ([fa] if fa else []):
            g = shapely.union_all([shapely.Polygon(p).buffer(0) for p in a["polys"]])
            shapely.prepare(g)
            if "plane" in a:                      # geneigte Ebene (Messplatz Kirchheim)
                e0, n0, z0, kx, ky = a["plane"]
                _G.append((g, lambda x, y, e0=e0, n0=n0, z0=z0, kx=kx, ky=ky: z0 + kx * (x - e0) + ky * (y - n0),
                           a.get("road_blend", True)))
            else:
                _G.append((g, lambda x, y, zc=float(a["z"]): np.full(len(x), zc), a.get("road_blend", True)))
        if fa:                                    # Rampe Feldseite (nach der Platte -> überschreibt sie)
            g = feldparkplatz.rampe()
            shapely.prepare(g)
            _G.append((g, feldparkplatz.rampe_z, True))
        try:                                      # Terrasse + Böschung Steinsbergschule (nur Gelände)
            import steinsberg
            g, zf = steinsberg.gelaende()
            shapely.prepare(g)
            _G.append((g, zf, False))
            _UNPAVED.append(g)
        except Exception as ex:                   # noqa: BLE001
            print("Steinsberg-Gelände nicht gesetzt:", ex, flush=True)
    return _G


def paved():
    """Alle Flächen als eine Geometrie (für build._paved_extra_for)."""
    return shapely.union_all([g for g, *_ in _geoms() if not any(g is u for u in _UNPAVED)])


def apply(xy, z, zr):
    """Höhen innen auf die Flächenhöhe, außen über BLEND m übergeblendet -> (z, zr)."""
    z, zr = np.asarray(z, float).copy(), np.asarray(zr, float).copy()
    x, y = xy[:, 0], xy[:, 1]
    for g, zt_f, rb in _geoms():
        lo, hi = np.array(g.bounds[:2]) - BLEND, np.array(g.bounds[2:]) + BLEND
        m = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
        if not m.any():
            continue
        idx = np.nonzero(m)[0]
        zt = zt_f(x[idx], y[idx])
        d = shapely.distance(g, shapely.points(x[idx], y[idx]))
        w = np.clip(1.0 - d / BLEND, 0.0, 1.0)
        w = w * w * (3 - 2 * w)
        z[idx] = z[idx] + (zt - z[idx]) * w
        # road_blend=False – Fahrbahnhöhen nur INNEN auf die Fläche (Messplatz: Hardtstraße läuft 0,9 m
        # neben der Kante 0,4 m höher; die Zufahrten enden per roads._NODE_FIX genau auf Ebenenhöhe)
        zr[idx] = zr[idx] + (zt - zr[idx]) * (w if rb else (d <= 0.0))
    return z, zr
