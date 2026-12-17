"""Neckar-Schleusen ohne LoD2-Ringmauer.
Muster: schleuse_guttenbach.py (Guttenbach bleibt dort, unverändert).

Vorher: Das amtliche LoD2 führt jede dieser Schleusenanlagen als einen Körper 52003_1020 (Umriss Vorhafen bis Leitwerk, Wände
5 bzw. 15 m + Flachdach) -> build.add_buildings baute daraus eine geschlossene Mauer rund um die Anlage (bis 15 m über Wasser).
In den Kammern lag Gelände/Wasser nach DGM und DLM-Perzentil (Kammern beim Befliegen voll, leer oder interpoliert).
Jetzt je Schleuse (Koordinaten aus OSM fest eingetragen, keine Datendatei):
  - LoD2-Körper 52003_1020 entfallen (lod2_mask, je Körper Kachel + Schwerpunkt, Radius 3 m),
  - Kammern (OSM natural=water water=lock; Hafenschleuse Mannheim: water=canal 108403002) als Bruchkanten im Gelände,
    Gelände in den Kammern auf SOHLE = PEGEL - TIEFE (kanten, sohle),
  - Kammermauern als Betonkörper auf den Längsseiten (Kammerrand ohne Torlinien; Innenfläche EINZUG m in der Kammer, Krone
    KRONE, Dicke WAND_D je Schleuse – bei Doppelkammern so, dass sich die Mauern in der Mitte treffen), Stemmtore auf den
    OSM-lock_gate-Linien (Neckargemünd Obertore fehlen in OSM -> Kammerende) (netze),
  - Wasser in den Kammern als eigene Fläche auf PEGEL (= gebautes Unterwasser am Untertor); DLM-Wasserflächen, die in eine Kammer
    reichen, verlieren den Kammerteil (wasser_teilen, wasser_kammern),
  - im Umriss der entfernten Körper (zone): kleine DLM-Reststücke ohne Mauerband und Streifen < 3 m, Spiegel vom großen Nachbarn
    (angleichen); verbleibende Spiegelstufen > 0,3 m bzw. DGM-Grate bekommen eine Mole (Trennmolen der Vorhäfen; offene
    Vorhafeneinfahrten je Schleuse in "ohne_mole"),
  - Neckar-Überlagerung: neckar_water_schleusen.py (Kammerteile auf PEGEL + UEBER).
AKTIV = False -> wie vorher (Blöcke bytegleich). Einzelne Schleuse: Eintrag "aktiv": False."""
import numpy as np
import shapely

AKTIV = True
LOD2_FUNC = "52003_1020"
EINZUG = 0.4         # Mauerinnenfläche so weit in der Kammer; die Geländestufe liegt dahinter
TOR_D = 0.6
FUSS = 0.5           # Wandfuß unter der Sohle
TIEFE = 3.5          # Sohle unter dem Kammerpegel (Guttenbach: 127,86 -> 124,4)

# pegel: gebautes Unterwasser am Untertor (Block, installierter Stand 17.12.); krone: DGM neben der Kammer bzw. Oberwasser + ~1 m
SCHLEUSEN = [
    dict(name="Hafenschleuse Mannheim (Inselhafen)", pegel=87.5, krone=94.7, wand_d=1.6,
         lod2=[(459, 5483, (460000.2, 5483981.3))],
         kammern=[[(459902.99, 5483988.03), (459901.66, 5483981.33), (459904.24, 5483974.73), (459905.55, 5483974.9),
                   (460048.99, 5483989.96), (460057.61, 5483990.86), (460054.7, 5483997.43), (460056.08, 5484004.12),
                   (460047.78, 5484003.25)]],                                                     # OSM 108403002
         tore=[[(459902.99, 5483988.03), (459901.66, 5483981.33), (459904.24, 5483974.73)],       # OSM 108403003
               [(460056.08, 5484004.12), (460054.7, 5483997.43), (460057.61, 5483990.86)]]),      # OSM 162782368
    dict(name="Schleuse Feudenheim", pegel=88.47, krone=97.9, wand_d=3.3,
         lod2=[(464, 5481, (464571.4, 5481430.1))],
         kammern=[[(464497.8, 5481476.63), (464684.69, 5481391.56), (464689.3, 5481396.22), (464689.4, 5481402.55),
                   (464502.8, 5481488.11), (464502.51, 5481480.93)],                              # OSM 156465709
                  [(464616.3, 5481379.26), (464619.36, 5481384.51), (464621.28, 5481389.98), (464517.6, 5481437.0),
                   (464512.84, 5481426.85)],                                                      # OSM 156465711
                  [(464519.84, 5481442.74), (464623.1, 5481395.54), (464625.73, 5481401.28), (464628.0, 5481406.26),
                   (464524.54, 5481452.87)]],                                                     # OSM 156465712
         tore=[[(464684.69, 5481391.56), (464689.3, 5481396.22), (464689.4, 5481402.55)],         # OSM 1046404167
               [(464497.8, 5481476.63), (464502.51, 5481480.93), (464502.8, 5481488.11)],         # OSM 1046404168
               [(464519.84, 5481442.74), (464522.19, 5481447.81), (464524.54, 5481452.87)],       # OSM 1046404169
               [(464512.84, 5481426.85), (464515.22, 5481431.92), (464517.6, 5481437.0)],         # OSM 1046404170
               [(464623.1, 5481395.54), (464625.73, 5481401.28), (464628.0, 5481406.26)],         # OSM 1046404171
               [(464616.3, 5481379.26), (464619.36, 5481384.51), (464621.28, 5481389.98)]]),      # OSM 1046404172
    dict(name="Schleuse Schwabenheim", pegel=96.86, krone=106.0, wand_d=1.6,
         lod2=[(473, 5476, (473495.8, 5476820.2))],
         kammern=[[(473418.88, 5476823.21), (473418.9, 5476817.49), (473419.21, 5476809.22), (473534.86, 5476812.53),
                   (473536.58, 5476819.32), (473534.72, 5476823.98)],                             # OSM 166337494
                  [(473415.15, 5476848.83), (473417.94, 5476841.55), (473414.81, 5476834.08), (473422.38, 5476833.91),
                   (473423.88, 5476835.51), (473533.95, 5476838.19), (473536.29, 5476844.06), (473533.88, 5476850.28),
                   (473423.51, 5476847.59), (473422.0, 5476849.02)]],                             # OSM 166337495
         tore=[[(473414.81, 5476834.08), (473417.94, 5476841.55), (473415.15, 5476848.83)],       # OSM 1046404438
               [(473419.21, 5476809.22), (473418.9, 5476817.49), (473418.88, 5476823.21)],        # OSM 1046404439
               [(473534.86, 5476812.53), (473536.58, 5476819.32), (473534.72, 5476823.98)],       # OSM 1046404440
               [(473533.95, 5476838.19), (473536.29, 5476844.06), (473533.88, 5476850.28)]]),     # OSM 1046404441
    dict(name="Schleuse Heidelberg", pegel=105.65, krone=109.0, wand_d=1.8,
         ohne_mole=[(479812, 5473750)],      # Einfahrt oberer Vorhafen offen (DOP; Überlagerung beidseits 108,17)
         lod2=[(479, 5473, (479564.1, 5473624.1))],
         kammern=[[(479542.27, 5473622.45), (479541.6, 5473622.97), (479548.66, 5473625.99), (479548.97, 5473625.32),
                   (479652.37, 5473670.63), (479657.64, 5473666.46), (479657.31, 5473659.7), (479553.92, 5473614.64),
                   (479553.89, 5473613.64), (479546.5, 5473610.92), (479546.59, 5473611.6),
                   (479547.53, 5473618.44)],                                                      # OSM 155223002
                  [(479535.93, 5473636.99), (479535.22, 5473637.66), (479542.41, 5473640.66), (479542.56, 5473640.1),
                   (479646.17, 5473685.17), (479651.64, 5473681.04), (479650.73, 5473674.27), (479547.27, 5473629.13),
                   (479547.52, 5473628.66), (479540.4, 5473625.51), (479540.39, 5473626.05),
                   (479540.39, 5473632.86)]],                                                     # OSM 155223003
         tore=[[(479541.6, 5473622.97), (479542.27, 5473622.45), (479547.53, 5473618.44), (479546.59, 5473611.6),
                (479546.5, 5473610.92)],                                                          # OSM 254126531
               [(479651.96, 5473670.95), (479652.37, 5473670.63), (479657.64, 5473666.46), (479657.31, 5473659.7),
                (479657.27, 5473658.83)],                                                         # OSM 254126532
               [(479535.22, 5473637.66), (479535.93, 5473636.99), (479540.39, 5473632.86), (479540.39, 5473626.05),
                (479540.4, 5473625.51)],                                                          # OSM 254126533
               [(479645.56, 5473685.63), (479646.17, 5473685.17), (479651.64, 5473681.04), (479650.73, 5473674.27),
                (479650.63, 5473673.58)]]),                                                       # OSM 254126534
    dict(name="Schleuse Neckargemünd", pegel=108.07, krone=112.7, wand_d=2.38,
         lod2=[(483, 5472, (483763.0, 5472991.9))],
         kammern=[[(483748.3, 5473048.57), (483798.85, 5472939.11), (483805.14, 5472939.3), (483808.99, 5472943.77),
                   (483758.45, 5473053.23), (483754.63, 5473048.62)],                             # OSM 166344772
                  [(483732.05, 5473041.37), (483783.59, 5472932.47), (483790.49, 5472932.35), (483795.07, 5472937.86),
                   (483743.52, 5473046.78), (483738.9, 5473042.09)]],                             # OSM 166344773
         tore=[[(483748.3, 5473048.57), (483754.63, 5473048.62), (483758.45, 5473053.23)],        # OSM 1041610177
               [(483732.05, 5473041.37), (483738.9, 5473042.09), (483743.52, 5473046.78)],        # OSM 1041610178
               [(483798.85, 5472939.11), (483805.14, 5472939.3), (483808.99, 5472943.77)],        # Obertor (Kammerende)
               [(483783.59, 5472932.47), (483790.49, 5472932.35), (483795.07, 5472937.86)]]),     # Obertor (Kammerende)
    # unterer Vorhafen (DLM-Fläche) lag nach DGM 3 m über dem Fluss (125,05 statt 121,9), an der Einfahrt stand
    # dafür eine Quermole -> Vorhafen als "becken" auf Flusspegel, Kammern ebenso; Trennmole zum Fluss als "mauern"
    dict(name="Schleuse Rockenau", pegel=121.93, krone=129.3, wand_d=3.35,
         becken=[[(500319.1, 5475533.1), (500302.7, 5475536.7), (500298.4, 5475516.9), (500296.4, 5475517.5),
                  (500297.4, 5475522.1), (500290.9, 5475520.2), (500285.0, 5475524.4), (500284.3, 5475521.0),
                  (500283.9, 5475521.1), (500288.0, 5475539.8), (500293.1, 5475600.5), (500304.6, 5475660.3),
                  # nördlich der Molenspitze: DGM fällt dort erst auf 40 m von 125 auf 121,8 (interpoliert) -> mit abgesenkt
                  (500313.0, 5475698.4), (500320.8, 5475737.5), (500327.0, 5475750.0), (500350.0, 5475748.0),
                  (500358.0, 5475712.0), (500352.6, 5475689.7)]],
         mauern=[([(500319.1, 5475533.1), (500352.6, 5475689.7)], 125.55)],
         ohne_mole=[(500228, 5475219)],      # Einfahrt oberer Vorhafen offen (DOP; Überlagerung beidseits 128,63)
         lod2=[(500, 5474, (500233.9, 5475385.4)), (500, 5475, (500309.0, 5475693.1)), (500, 5475, (500271.5, 5475433.7))],
         kammern=[[(500288.7, 5475399.36), (500314.84, 5475518.21), (500308.15, 5475516.01), (500303.4, 5475520.47),
                   (500277.04, 5475401.35), (500282.87, 5475400.35)],                             # OSM 144531507
                  [(500285.03, 5475524.42), (500259.87, 5475406.62), (500266.01, 5475405.12), (500271.52, 5475403.75),
                   (500297.38, 5475522.12), (500290.88, 5475520.17)]],                            # OSM 144531508
         tore=[[(500277.04, 5475401.35), (500282.87, 5475400.35), (500288.7, 5475399.36)],        # OSM 1041609388
               [(500259.87, 5475406.62), (500266.01, 5475405.12), (500271.52, 5475403.75)],       # OSM 1041609389
               [(500303.4, 5475520.47), (500308.15, 5475516.01), (500314.84, 5475518.21)],        # OSM 1041609390
               [(500285.03, 5475524.42), (500290.88, 5475520.17), (500297.38, 5475522.12)]]),     # OSM 1041609391
]
_C = {}


def _aktiv():
    return [s for s in SCHLEUSEN if s.get("aktiv", True)] if AKTIV else []


def _kammern():
    """-> Liste (Polygon, Schleuse)."""
    if "k" not in _C:
        _C["k"] = [(shapely.Polygon(k), s) for s in _aktiv() for k in s["kammern"]]
        for s in _aktiv():                       # Becken ohne Kammermauern (Vorhäfen), ohne die Kammerflächen
            for q in s.get("becken", []):
                p = shapely.Polygon(q).difference(shapely.union_all([k for k, t in _C["k"] if t is s]).buffer(0.02))
                _C["k"] += [(g, dict(s, nur_wasser=True)) for g in shapely.get_parts(p) if g.geom_type == "Polygon" and g.area > 5]
    return _C["k"]


def flaeche():
    k = _kammern()
    return shapely.union_all([p for p, _ in k]) if k else shapely.Polygon()


def lod2_mask(ke, kn, b):
    """Aufruf aus build.add_buildings: die LoD2-Schleusenkörper (52003_1020) dieser Kachel."""
    c = np.asarray(b["centers"])
    m = np.zeros(len(c), bool)
    if len(c) == 0:
        return m
    f = None
    for s in _aktiv():
        for lk, ln, (cx, cy) in s["lod2"]:
            if (lk, ln) != (ke, kn):
                continue
            if f is None:
                f = np.asarray(b["func"]).astype(str)
            m |= (f == LOD2_FUNC) & (np.hypot(c[:, 0] - cx, c[:, 1] - cy) < 3.0)
    return m


def kanten(tb):
    """Bruchkanten (Kammerumriss + Innenring EINZUG) in der Kachel -> Liste Linien (für build.pslg)."""
    out = []
    for k, _ in _kammern():
        if not k.intersects(tb):
            continue
        for g in (k, k.buffer(-EINZUG, join_style="mitre")):
            if g.intersects(tb):
                out.append(shapely.set_precision(g.intersection(tb), 0.01).boundary)
    return out


def sohle(x, y, z):
    """Geländepunkte in den Kammern (ohne Umrisspunkte) -> PEGEL - TIEFE der Schleuse. -> (z, Anzahl)."""
    z = np.asarray(z, float)
    if not len(z) or not _kammern():
        return z, 0
    x, y = np.asarray(x, float), np.asarray(y, float)
    bb = shapely.box(x.min(), y.min(), x.max(), y.max())
    out, n = z, 0
    for k, s in _kammern():
        if not bb.intersects(k):
            continue
        m = shapely.contains_xy(k.buffer(-0.05), x, y)
        if m.any():
            if n == 0:
                out = z.copy()
            out[m] = s["pegel"] - TIEFE
            n += int(m.sum())
    return out, n


def wasser_teilen(stuecke, hoehe):
    """build.add_water: [(Polygon, zfix)] -> Kammerflächen herausgeschnitten. Teile ohne festen Pegel, die eine Kammer
    berühren, behalten die Höhe der ganzen Fläche (hoehe(poly)); alle anderen bleiben unverändert (gleiche Objekte)."""
    ka = _kammern()
    if not ka:
        return stuecke
    kf = flaeche()
    out = []
    for poly, zfix in stuecke:
        if not poly.intersects(kf) or poly.intersection(kf).area < 0.5:
            out.append((poly, zfix))
            continue
        z0 = zfix if zfix is not None else hoehe(poly)
        for t in shapely.get_parts(shapely.make_valid(poly.difference(kf))):
            if t.geom_type == "Polygon" and t.area > 1.0:
                out.append((t, z0))
    return out


KLEIN = 3000.0       # m²: kleinere DLM-Wasserstücke im Anlagenumriss bekommen den Pegel des Nachbarn (angleichen)
OFFEN = 1.5          # m: schmalere Streifen (Mittelmauern, Kammerränder) entfallen
MOLE_D = 1.5         # Dicke der Molen/Leitwerke
MOLE_DZ = 0.3        # Spiegelstufe, ab der zwischen zwei Wasserflächen eine Mole entsteht
GRAT_W, GRAT_S = 0.5, 0.6   # ... oder DGM-Grat auf der Kante: Median > Spiegel + GRAT_W und > beide Seiten (±6 m) + GRAT_S


def zone():
    """Umriss der entfernten LoD2-Körper (konvexe Hülle je Körper, +5 m) – nur dort wird angeglichen und gemolt."""
    if "zone" not in _C:
        import lod2
        hs = []
        for s in _aktiv():
            for lk, ln, (cx, cy) in s["lod2"]:
                b = lod2.parse(lk, ln)
                c = np.asarray(b["centers"])
                f = np.asarray(b["func"]).astype(str)
                for i in np.nonzero((f == LOD2_FUNC) & (np.hypot(c[:, 0] - cx, c[:, 1] - cy) < 3.0))[0]:
                    w = np.asarray(b["walls"])[np.asarray(b["wall_bid"]) == i]
                    if len(w):
                        hs.append(shapely.MultiPoint(w[..., :2].reshape(-1, 2)).convex_hull.buffer(5.0))
        _C["zone"] = shapely.union_all(hs) if hs else shapely.Polygon()
    return _C["zone"]


def angleichen(tb, jobs, hoehe):
    """build.add_water, nach wasser_teilen: [(Polygon, zfix, h_amtl)] -> neue Liste. Im Anlagenumriss (zone) lagen unter den
    LoD2-Körpern kleine DLM-Wasserstücke mit Perzentil-Spiegeln (Kammerreste, Häupter, Vorhafenecken; Stufen bis 9 m).
    Kleine Stücke (< KLEIN, ohne amtliche Höhe, mehrheitlich in der Zone): Streifen schmaler 2*OFFEN entfallen, der Rest
    bekommt den Spiegel des großen Nachbarn mit der längsten gemeinsamen Kante (sonst den der angrenzenden Kammer).
    Danach: Kanten in der Zone zwischen verschiedenen Spiegeln (> MOLE_DZ) oder mit DGM-Grat (GRAT_W/GRAT_S) -> Molen
    (netze; Krone DGM-p90 auf der Linie, begrenzt auf höheren Spiegel + 0,5..2,5 m).
    hoehe(poly, h_amtl) -> Spiegel wie in add_water. Ohne Zone in der Kachel: unverändert (gleiche Liste)."""
    z0 = zone()
    key = tuple(np.round(tb.bounds, 1))
    _C.setdefault("molen", {})[key] = []
    if z0.is_empty or not z0.intersects(tb):
        return jobs
    zn = z0.intersection(tb)
    lvl = lambda j: j[1] if j[1] is not None else hoehe(j[0], j[2])      # noqa: E731
    klein = [((j[0].area < KLEIN) and (j[2] != j[2]) and j[0].intersection(zn).area > 0.5 * j[0].area) for j in jobs]
    if not any(klein) and not any(j[0].intersects(zn) for j in jobs):
        return jobs
    gross = [j for j, kl in zip(jobs, klein) if not kl]
    gross_z = [lvl(j) for j in gross]
    ka = [(k, s) for k, s in _kammern() if k.intersects(tb)]
    out = list(gross)
    neu_z = list(gross_z)
    band = shapely.union_all([k.buffer(s["wand_d"] + 0.5, join_style="mitre") for k, s in ka]) if ka else None
    for j, kl in zip(jobs, klein):
        if not kl:
            continue
        p0 = j[0].difference(band) if band is not None else j[0]
        kern = p0.buffer(-OFFEN, join_style="mitre").buffer(OFFEN, join_style="mitre").intersection(p0)
        for t in shapely.get_parts(shapely.make_valid(kern)):
            if t.geom_type != "Polygon" or t.area < 20.0:
                continue
            tb1 = t.buffer(1.0)
            best, bz = 1.0, None
            for g, gz in zip(gross, gross_z):
                a = tb1.intersection(g[0]).area if tb1.intersects(g[0]) else 0.0
                if a > best:
                    best, bz = a, gz
            if bz is None:
                best = 1.0
                for k, s in ka:
                    a = tb1.intersection(k).area if tb1.intersects(k) else 0.0
                    if a > best:
                        best, bz = a, s["pegel"]
            if bz is None:
                bz = lvl(j)
            out.append((t, bz, j[2]))
            neu_z.append(bz)
    _molen_merken(key, zn, out, neu_z)
    return out


def _knicke(g, grad=60.0):
    """Linie an Knicken > grad teilen (jede gerade Kante wird für sich als Mole geprüft)."""
    c = np.asarray(g.coords)
    if len(c) < 3:
        return [g]
    d = np.diff(c, axis=0)
    w = np.degrees(np.abs(np.arctan2(d[1:, 0] * d[:-1, 1] - d[1:, 1] * d[:-1, 0], (d[1:] * d[:-1]).sum(1))))
    cut = [0] + [i + 1 for i in np.nonzero(w > grad)[0]] + [len(c) - 1]
    return [shapely.LineString(c[a:b + 1]) for a, b in zip(cut[:-1], cut[1:]) if b > a]


def _molen_merken(key, zn, jobs, zs):
    from geo import sample
    kf = flaeche().buffer(4.0)
    frei = [shapely.Point(p) for s in _aktiv() for p in s.get("ohne_mole", [])]
    zz = [(j[0], z) for j, z in zip(jobs, zs) if j[0].intersects(zn)]
    res = []
    for i in range(len(zz)):
        for k in range(i + 1, len(zz)):
            a, za = zz[i]
            b, zb = zz[k]
            if not a.buffer(0.3).intersects(b):
                continue
            ln = a.boundary.intersection(b.buffer(0.3)).intersection(zn).difference(kf)
            ln = shapely.line_merge(shapely.union_all([g for g in shapely.get_parts(ln) if g.geom_type == "LineString"]))
            for g in (t for g0 in shapely.get_parts(ln) if g0.geom_type == "LineString" for t in _knicke(g0.simplify(0.3))):
                if g.length < 5.0 or any(g.centroid.distance(p) < 15.0 for p in frei):
                    continue
                q = np.asarray(shapely.segmentize(g, 2.0).coords)
                dgm = sample(q[:, 0], q[:, 1])
                hi, lo = max(za, zb), min(za, zb)
                if hi - lo < MOLE_DZ:
                    # gleiche Spiegel: Mole nur, wo das DGM auf der Kante einen Grat zeigt (Trennmole Neckargemünd)
                    mg = np.nanmedian(dgm)
                    seiten = []
                    for d in (-6.0, 6.0):
                        o = g.offset_curve(d)
                        if not o.is_empty:
                            qq = np.asarray(shapely.segmentize(o, 2.0).coords)
                            seiten.append(np.nanmedian(sample(qq[:, 0], qq[:, 1])))
                    if not (len(seiten) == 2 and mg > hi + GRAT_W and mg > max(seiten) + GRAT_S):
                        continue
                krone = float(np.clip(np.nanpercentile(dgm, 90), hi + 0.5, hi + 2.5))
                res.append((np.asarray(g.coords), lo - 2.0, krone))
    _C["molen"][key] = res


def wasser_kammern(tb):
    """Kammerwasser in der Kachel -> [(Polygon, Pegel)]."""
    out = []
    for k, s in _kammern():
        if k.intersects(tb):
            for t in shapely.get_parts(shapely.make_valid(k.intersection(tb))):
                if t.geom_type == "Polygon" and t.area > 1.0:
                    out.append((t, s["pegel"]))
    return out


def pegel_an(x, y):
    """Kammerpegel je Punkt (NaN außerhalb der Kammern)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = np.full(len(x), np.nan)
    for k, s in _kammern():
        m = shapely.contains_xy(k, x, y)
        z[m] = s["pegel"]
    return z


def _quad(P, F, a, b, c, d):
    i = len(P)
    P += [a, b, c, d]
    F += [(i, i + 1, i + 2), (i, i + 2, i + 3)]


def _koerper(line, innen_pt, d0, d1, z0, z1, kappen=True):
    """Quader längs `line` zwischen den Versätzen d0 < d1 (positiv = weg von innen_pt), z0..z1 (wie schleuse_guttenbach)."""
    L = shapely.LineString(line)
    side = 1.0
    if L.offset_curve(1.0).distance(shapely.Point(innen_pt)) < L.offset_curve(-1.0).distance(shapely.Point(innen_pt)):
        side = -1.0
    a = np.asarray(L.offset_curve(side * d0, join_style="mitre").coords)
    b = np.asarray(L.offset_curve(side * d1, join_style="mitre").coords)
    if len(a) != len(b):
        a = np.asarray([L.offset_curve(side * d0, join_style="mitre").interpolate(t, normalized=True).coords[0]
                        for t in np.linspace(0, 1, len(b))])
    P, F = [], []
    lo = lambda p: (p[0], p[1], z0)                  # noqa: E731
    hi = lambda p: (p[0], p[1], z1)                  # noqa: E731
    for i in range(len(a) - 1):
        _quad(P, F, lo(a[i]), lo(a[i + 1]), hi(a[i + 1]), hi(a[i]))
        _quad(P, F, lo(b[i + 1]), lo(b[i]), hi(b[i]), hi(b[i + 1]))
        _quad(P, F, hi(a[i]), hi(a[i + 1]), hi(b[i + 1]), hi(b[i]))
    if kappen:
        _quad(P, F, lo(a[0]), hi(a[0]), hi(b[0]), lo(b[0]))
        _quad(P, F, lo(b[-1]), hi(b[-1]), hi(a[-1]), lo(a[-1]))
    P, F = np.array(P, float), np.array(F, int)
    mid = np.r_[np.vstack([a, b]).mean(0), (z0 + z1) / 2]
    tri = P[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (nrm * (tri.mean(1) - mid)).sum(1) < 0
    F[flip] = F[flip][:, ::-1]
    return P, F


def laengsseiten(k, s):
    """Kammerrand ohne Torlinien (der Schleuse) -> Liste Polylinien (Länge > 5 m)."""
    tore = [shapely.LineString(t) for t in s["tore"]]
    tore = [t for t in tore if t.distance(k.exterior) < 1.0]
    rest = k.exterior.difference(shapely.union_all([t.buffer(0.05) for t in tore])) if tore else k.exterior
    rest = shapely.line_merge(shapely.union_all(list(shapely.get_parts(rest))))
    return [np.asarray(g.coords) for g in shapely.get_parts(rest) if g.length > 5.0]


def netze(tb):
    """Mauern (Längsseiten) und Tore, nur Teile mit Schwerpunkt in der Kachel tb.
    -> [(Name, Punkte UTM+z, Dreiecke, Material)]"""
    ka = _kammern()
    if not ka or not (any(k.buffer(10).intersects(tb) for k, _ in ka) or _C.get("molen", {}).get(tuple(np.round(tb.bounds, 1)))):
        return []
    teile_m, teile_t = [], []
    for k, s in ka:
        if s.get("nur_wasser"):
            continue
        ip = k.representative_point()
        sohle_z = s["pegel"] - TIEFE
        for ln in laengsseiten(k, s):
            teile_m.append(_koerper(ln, (ip.x, ip.y), -EINZUG, s["wand_d"] - EINZUG, sohle_z - FUSS, s["krone"]))
        for t in s["tore"]:
            if shapely.LineString(t).distance(k.exterior) < 1.0:
                teile_t.append(_koerper(t, (ip.x, ip.y), -TOR_D / 2, TOR_D / 2, sohle_z - FUSS, s["krone"] - 0.3))
    teile_o = []
    for s in _aktiv():
        for ln, z1 in s.get("mauern", []):
            teile_o.append(_koerper(ln, tuple(np.asarray(ln).mean(0) + 100.0), -MOLE_D / 2, MOLE_D / 2, s["pegel"] - 2.0, z1))
    for ln, z0, z1 in _C.get("molen", {}).get(tuple(np.round(tb.bounds, 1)), []):
        ip = np.asarray(ln).mean(0) + 100.0
        teile_o.append(_koerper(ln, (ip[0], ip[1]), -MOLE_D / 2, MOLE_D / 2, z0, z1))
    out = []
    for name, teile in (("mauer", teile_m), ("tor", teile_t), ("mole", teile_o)):
        Ps, Fs = [], []
        n0 = 0
        for P, F in teile:
            c = P[F].mean(1)
            keep = shapely.contains_xy(tb, c[:, 0], c[:, 1])
            if not keep.any():
                continue
            F = F[keep]
            u, inv = np.unique(F.ravel(), return_inverse=True)
            Ps.append(P[u])
            Fs.append(inv.reshape(-1, 3) + n0)
            n0 += len(u)
        if Ps:
            out.append((name, np.vstack(Ps), np.vstack(Fs), "concrete"))
    return out
