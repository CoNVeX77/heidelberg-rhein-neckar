"""Feste Neckar-Pegel je Stauhaltung im Blockwasser um das Wehr Guttenbach
. Vorher bekam jede Wasserfläche (vegwater, ohne amtliche Höhe) ihr eigenes
Gelände-Perzentil -> am Wehr lagen Teilflächen auf 131,4 / 132,9 / 133,2 m, und die Neckar-Überlagerung sprang an der
Blocknaht N 5470.
Jetzt: Wasserflächen im Neckar-Korridor (Achse ± KORRIDOR m) im Rahmen E 501–509 / N 5460–5472 werden an der Wehrlinie
(Querschnitt durch WEHR_P, ± SCHNITT m) geteilt; jedes Teilstück bekommt OBEN bzw. UNTEN (= Blockwasser-Höhe), je
nachdem ob es näher an der Achse OBERHALB oder UNTERHALB des Wehrs liegt (Achse = OSM-Neckar, data/water/
neckar_axis_ost2.wkb; Teile: 3 = Neckar oberhalb bis E 509,4, 1/2 = Wehrarm und Schleusenkanal, 0 = unterhalb).
Pegel aus dem DGM im Wasser (build/ost2/neckar_pegel_dgm.log): oberhalb Median 133,18 (90 % 133,35);
unterhalb 505_5470 Median 128,01, 503_5470 127,76; Bestand 503_5470/503_5472 an der Naht N 5472: 127,86/127,87.
OBEN 133,33 (wie die Stufe-1-Blockwasser oberhalb), UNTEN 128,10 (zuerst 127,95; dabei lag mehr Gelände über dem
Wasser als vorher -> 128,10, build/ost2/tor6_unten_wahl2.log; Blockwasser-Naht zu 503_5472 (127,86) 0,24 m, die
Überlagerung ist an der Naht durchgehend).
Nachtrag 15.12. ~16:45 (Messung build/ost2/neckar_oberwasser_flaeche.log): Die Zuordnung nach Achsenabstand gab eine
17.581-m²-Fläche westlich der Schleuse (E505480 N5470086, DGM-Median 133,13) dem Unterwasser -> 5 m Gelände über dem
Wasser. Jetzt: Teilung am Wehr-Querschnitt UND am unteren Schleusentor (Schleusenkanal s≈215 m, E505507 N5470022),
Zuordnung je Teilstück nach dem DGM-Median im Stück (über/unter der Mitte beider Pegel). Die Überlagerung
(neckar_water_gesamt2.py) nimmt über pegel_an() denselben Pegel wie das Teilstück darunter/daneben.
Aus: AKTIV = False (dann wie vorher)."""
from pathlib import Path

import numpy as np
import shapely
from shapely.ops import linemerge, split, substring

AKTIV = True
RAHMEN = shapely.box(501000.0, 5460000.0, 509000.0, 5472000.0)
KORRIDOR = 250.0
OBEN, UNTEN = 133.33, 127.86   # UNTEN 15.12. ~16:50 von 127,95 auf 128,10: Gelände über Wasser wie vorher (tor6_unten_wahl2.log)
# UNTEN 128,10 -> 127,86 = Blockwasser 503_5472 an der Naht N 5472 (vorher 0,24-m-Stufe im
# Wasser). Das Flussbett, das dann (wie vorher schon bei 128,10) über dem Spiegel lag, senkt bett_absenken() in build.py ab.
WEHR_P = shapely.Point(505465.0, 5469970.0)    # zwischen Krone E505424 N5469941 und Kolk E505505 N5469999
SCHNITT = 300.0
SCHLEUSE_P = (505507.0, 5470022.0)             # unteres Schleusentor (DGM-Profil Kanal: 132,4 -> 127,8 m bei s 200–220)
SCHLEUSE_L = 40.0
MITTE = (OBEN + UNTEN) / 2.0
_C = {}


def _achse():
    if "up" not in _C:
        p = Path(__file__).resolve().parents[1] / "data" / "water" / "neckar_axis_ost2.wkb"
        if not p.exists():
            # nicht mehr stumm ohne feste Pegel weiterbauen (Datei fehlte einmal: 8 Neckar-
            # Blöcke bekamen wieder Perzentil-Pegel). Mit AKTIV muss die Achse da sein.
            if AKTIV:
                raise FileNotFoundError(f"neckar_pegel: {p} fehlt (AKTIV=True)")
            _C.update(up=None, dn=None, k=shapely.Polygon(), cut=None)
            return _C
        ax = linemerge(shapely.from_wkb(p.read_bytes()))
        P = list(shapely.get_parts(ax))
        # Teile anhand der Lage bestimmen (nicht der Reihenfolge): zwei ~500-m-Arme am Wehr, oberhalb/unterhalb
        arme = sorted([q for q in P if q.distance(WEHR_P) < 50.0 and q.length < 1000.0], key=lambda q: q.distance(WEHR_P))
        assert len(arme) == 2, f"Wehrarme nicht gefunden: {[round(q.length) for q in P]}"
        start = shapely.Point(arme[0].coords[0])
        rest = [q for q in P if q not in arme]
        # oberhalb = Teil, der am Armanfang (Südost, oberstrom) anschließt, plus alles weiter oberstrom (östlich/südlich)
        ob = [q for q in rest if q.distance(start) < 1.0 or min(q.coords[0][1], q.coords[-1][1]) < 5469500.0]
        un = [q for q in rest if q not in ob]
        s = [a.project(WEHR_P) for a in arme]
        up = shapely.MultiLineString(ob + [substring(a, 0, si) for a, si in zip(arme, s)])
        dn = shapely.MultiLineString(un + [substring(a, si, a.length) for a, si in zip(arme, s)])
        # Querschnitt am Wehr: senkrecht zur Achse des Wehrarms
        a0, s0 = arme[0], s[0]
        p0, p1 = a0.interpolate(max(s0 - 5, 0)), a0.interpolate(min(s0 + 5, a0.length))
        d = np.array([p1.x - p0.x, p1.y - p0.y])
        d /= np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        c = np.array([WEHR_P.x, WEHR_P.y])
        # unteres Schleusentor: Querschnitt über den Schleusenkanal (zweiter Arm)
        a1 = arme[1]
        s1 = a1.project(shapely.Point(SCHLEUSE_P))
        q0, q1 = a1.interpolate(max(s1 - 5, 0)), a1.interpolate(min(s1 + 5, a1.length))
        d1 = np.array([q1.x - q0.x, q1.y - q0.y])
        d1 /= np.linalg.norm(d1)
        n1 = np.array([-d1[1], d1[0]])
        c1 = np.array(SCHLEUSE_P)
        _C.update(up=up, dn=dn, k=ax.buffer(KORRIDOR).intersection(RAHMEN),
                  cut=shapely.MultiLineString([[c - n * SCHNITT, c + n * SCHNITT],
                                               [c1 - n1 * SCHLEUSE_L, c1 + n1 * SCHLEUSE_L]]))
    return _C


def oben(x, y):
    """bool je Punkt: näher an der Achse oberhalb des Wehrs als unterhalb."""
    c = _achse()
    pts = shapely.points(np.asarray(x, float), np.asarray(y, float))
    return shapely.distance(c["up"], pts) < shapely.distance(c["dn"], pts)


def _pegel_stueck(st):
    """OBEN/UNTEN nach dem DGM-Median im Teilstück (Raster 5 m, sonst Randpunkte); ohne DGM nach Achsenabstand."""
    from geo import sample
    import schleuse_guttenbach as SG
    # Schleusenkammern Guttenbach (OSM water=lock) immer Unterwasser – die Nordkammer bekam
    # nach DGM-Median (beim Befliegen voll, 132,4) oberhalb des Schnitts den Oberwasser-Pegel, das Gelände ragte heraus.
    if SG.AKTIV and st.representative_point().within(SG.flaeche().buffer(0.5)):
        return UNTEN
    x0, y0, x1, y1 = st.bounds
    xs, ys = np.meshgrid(np.arange(x0 + 2.5, x1, 5.0), np.arange(y0 + 2.5, y1, 5.0))
    xs, ys = xs.ravel(), ys.ravel()
    s = shapely.contains_xy(st, xs, ys)
    if s.sum() < 3:
        xy = np.asarray(st.exterior.coords)
        xs, ys = xy[:, 0], xy[:, 1]
    else:
        xs, ys = xs[s], ys[s]
    z = sample(xs, ys, nan=True)
    if np.isfinite(z).any():
        return OBEN if float(np.nanmedian(z)) > MITTE else UNTEN
    r = st.representative_point()
    return OBEN if bool(oben([r.x], [r.y])[0]) else UNTEN


def stuecke_rahmen():
    """Alle festen Teilstücke im Rahmen (aus build._waters) -> Liste (Polygon, Pegel); zwischengespeichert."""
    if "st" not in _C:
        import build
        tree, geoms, hs = build._waters()
        out = []
        if tree is not None:
            for i in tree.query(RAHMEN):
                g = geoms[i].intersection(RAHMEN)
                for p0 in shapely.get_parts(shapely.make_valid(g)):
                    if p0.geom_type == "Polygon" and p0.area >= 20:
                        out += [(q, z) for q, z in zerlegen(p0) if z is not None]
        _C["st"] = out
    return _C["st"]


def pegel_an(x, y, maxd=60.0):
    """Fester Pegel je Punkt (Teilstück darunter, sonst nächstes bis maxd m), sonst NaN."""
    st = stuecke_rahmen()
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = np.full(len(x), np.nan)
    if not st:
        return z
    polys = [q for q, _ in st]
    lv = np.array([v for _, v in st])
    tree = shapely.STRtree(polys)
    pts = shapely.points(x, y)
    i_pt, i_q = tree.query(pts, predicate="intersects")
    z[i_pt] = lv[i_q]
    rest = np.where(np.isnan(z))[0]
    if len(rest):
        j, d = tree.query_nearest(pts[rest], max_distance=maxd, return_distance=True, all_matches=False)
        z[rest[j[0]]] = lv[j[1]]
    return z


def zerlegen(poly):
    """-> Liste (Teilfläche, feste Höhe oder None)."""
    if not AKTIV:
        return [(poly, None)]
    c = _achse()
    k = c["k"]
    if c["up"] is None or k.is_empty or not poly.intersects(k):
        return [(poly, None)]
    innen = shapely.make_valid(poly.intersection(k))
    rest = shapely.make_valid(poly.difference(k))
    out = []
    for q in shapely.get_parts(innen):
        if q.geom_type != "Polygon" or q.area <= 1.0:
            continue
        stuecke = [q]
        for ln in shapely.get_parts(c["cut"]):
            stuecke = [t for st in stuecke for t in (shapely.get_parts(split(st, ln)) if st.intersects(ln) else [st])]
        for st in stuecke:
            if st.geom_type == "Polygon" and st.area > 1.0:
                lv = _pegel_stueck(st)
                if lv == OBEN:                 # Oberwasser-Flächen (Vorhafen) ragen bis 5 m in die
                    import schleuse_guttenbach as SG   # Kammern -> dort Unterwasser (Kammer hinter dem Obertor)
                    if SG.AKTIV and st.intersects(SG.flaeche()):
                        for g, v in ((st.difference(SG.flaeche()), OBEN), (st.intersection(SG.flaeche()), UNTEN)):
                            for t in shapely.get_parts(shapely.make_valid(g)):
                                if t.geom_type == "Polygon" and t.area > 1.0:
                                    out.append((t, v))
                        continue
                out.append((st, lv))
    for q in shapely.get_parts(rest):
        if q.geom_type == "Polygon" and q.area > 1.0:
            out.append((q, None))
    return out


# Flussbett unter den festen Pegel. Im DGM ist der Neckar die
# gemessene Wasseroberfläche (unterhalb des Wehrs p10–p90 127,9–128,1, oberhalb 133,1–133,2) plus flache Bänke an der
# Schleusenausfahrt; bei festem Pegel ragte das als Gelände durch (505_5470 16.600 m², 503_5470 2.400 m² > 10 cm).
# Luftbild-Prüfung (build/maengel_ost/dop_*.png): außer Wehr, Schleuse und Brückenpfeilern alles Wasserfläche (Ufersäume
# unter überhängenden Bäumen, Bänke unterhalb der Schleuse), keine Insel. Reine Geländepunkte in den festen Teilstücken
# kommen auf Pegel - BETT_TIEFE; zum Rand der Teilstücke (Ufer, Wehr-/Schleusenschnitt, Rahmenrand N 5472 usw.) und zur
# Sperrfläche (Wehr + Schleuse, Brücken) über BETT_RAND m ausgeblendet; höher als BETT_MAX über dem Pegel bleibt (Bauwerk).
# Hängt nur von (x, y, z) ab -> Nähte stimmen. BETT_AKTIV = False -> wie vorher.
BETT_AKTIV = True
BETT_TIEFE = 0.5
BETT_RAND = 4.0
BETT_MAX = 4.0
BETT_BRUECKE = 8.0     # m neben der Fahrbahnkante einer Brücke über dem Teilstück: Pfeiler, nicht absenken
# Wehr nur noch die Krone (OSM waterway=weir 144146225, 374803823, 374803824) ± WEHR_B m;
# vorher ± 9 m um eine Ersatzlinie -> unterhalb der Krone blieb ein 12 m breiter Grashang (132,7 -> 128,0) aus dem DGM
# (fallendes Wasser), rund 5 m über dem Unterwasser. Pfeiler/Antriebshäuser liegen höher als BETT_MAX und bleiben ohnehin.
# Zur Sperrfläche jetzt nur BETT_RAND_SPERRE m Übergang, und „Rand“ ist nur noch das echte Ufer (Rand der Vereinigung aller
# Teilstücke), nicht die Naht zwischen Ober- und Unterwasser (Wehr, Schleusenschnitt) – dort entsteht die Stufe am Bauwerk.
WEHR_B = 2.5
BETT_RAND_SPERRE = 1.5
UFER_NUR_R = 450.0     # m um WEHR_P: nur dort gilt das „echte Ufer“; anderswo bleibt der Rand je Teilstück (keine Änderung
                       # an den übrigen Nähten zwischen DLM-Wasserflächen, die Blöcke dort bleiben unverändert)
SPERRE = shapely.union_all([
    shapely.LineString([(505511, 5470168), (505530, 5470145), (505533, 5470141), (505552, 5470118), (505554, 5470115),
                        (505574, 5470091)]).buffer(WEHR_B),                                  # Wehrkrone mit Pfeilern
    shapely.Polygon([(505445, 5470150), (505470, 5470225), (505535, 5470230), (505530, 5470190), (505480, 5470140)]),
    shapely.LineString([(505462, 5469975), (505600, 5470075)]).buffer(18.0)])               # Schleuse: Kammer, Mauern, Insel
# (Wehr Guttenbach mit Nordwiderlager, Schleuse; aus dem Luftbild build/maengel_ost/dop_wehr.png. Das Tosbecken unterhalb
# des Wehrs ist Wasser und wird abgesenkt.)


def bett_absenken(x, y, z, bruecken=()):
    """x, y, z: reine Geländepunkte; bruecken: Linien+Breite [(LineString, w)] -> (neues z, Anzahl abgesenkt)."""
    z = np.asarray(z, float)
    if not (AKTIV and BETT_AKTIV) or not len(z):
        return z, 0
    x, y = np.asarray(x, float), np.asarray(y, float)
    bb = shapely.box(x.min(), y.min(), x.max(), y.max())
    if not bb.intersects(RAHMEN):
        return z, 0
    if "bett" not in _C:                       # Teilstücke gleichen Pegels vereinigt (keine Kanten an DLM-Flächengrenzen)
        lv_all = sorted({v for _, v in stuecke_rahmen()})
        _C["bett"] = [(shapely.make_valid(shapely.union_all([q for q, v in stuecke_rahmen() if v == lv]).buffer(0.01)), lv)
                      for lv in lv_all]
    st = [(q, v) for q, v in _C["bett"] if q.intersects(bb)]
    if not st:
        return z, 0
    if "ufer" not in _C:                       # echtes Ufer = Rand aller Teilstücke zusammen
        _C["ufer"] = shapely.make_valid(shapely.union_all([q for q, _ in _C["bett"]]).buffer(0.01)).boundary
    sperr = [SPERRE] + [shapely.buffer(l, w / 2 + BETT_BRUECKE) for l, w in bruecken]
    sperr = shapely.union_all([g for g in sperr if g.intersects(bb.buffer(BETT_RAND + 50))] or [shapely.Polygon()])
    # kurzer Übergang (BETT_RAND_SPERRE) nur an der Wehr-/Schleusensperre; an Brücken wie bisher BETT_RAND
    sp_g = SPERRE if SPERRE.intersects(bb.buffer(BETT_RAND + 50)) else shapely.Polygon()
    sp_b = shapely.union_all([g for g in (shapely.buffer(l, w / 2 + BETT_BRUECKE) for l, w in bruecken)
                              if g.intersects(bb.buffer(BETT_RAND + 50))] or [shapely.Polygon()])
    out = z.copy()
    n = 0
    for q, lv in st:
        m = shapely.contains_xy(q, x, y)
        m &= z < lv + BETT_MAX
        m &= z > lv - BETT_TIEFE
        if not m.any():
            continue
        idx = np.nonzero(m)[0]
        pts = shapely.points(x[idx], y[idx])
        _nah = np.hypot(x[idx] - WEHR_P.x, y[idx] - WEHR_P.y) < UFER_NUR_R
        w = np.clip(np.where(_nah, shapely.distance(_C["ufer"], pts), shapely.distance(q.boundary, pts)) / BETT_RAND, 0.0, 1.0)
        if not sperr.is_empty:
            if not sp_g.is_empty:
                w = np.minimum(w, np.clip(shapely.distance(sp_g, pts) / BETT_RAND_SPERRE, 0.0, 1.0))
            if not sp_b.is_empty:
                w = np.minimum(w, np.clip(shapely.distance(sp_b, pts) / BETT_RAND, 0.0, 1.0))
            w = np.where(shapely.contains_xy(sperr, x[idx], y[idx]), 0.0, w)
        w = w * w * (3.0 - 2.0 * w)
        ziel = lv - BETT_TIEFE
        neu = z[idx] - w * (z[idx] - ziel)
        out[idx] = neu
        n += int((w > 0).sum())
    return out, n
