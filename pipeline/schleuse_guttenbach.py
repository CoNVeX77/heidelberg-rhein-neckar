"""Schleuse Guttenbach.

Vorher: Das amtliche LoD2 (Kachel 505_5469) führt die ganze Schleusenanlage als einen Körper 52003_1020 (Umriss von
Vorhafen bis Leitwerk, 427 x 329 m, Wände 127,9–142,9 m + Flachdach) -> build.add_buildings baute daraus eine geschlossene
15-m-Mauer rund um die Schleuse. In den Kammern lag Gelände aus dem DGM: Nordkammer beim Befliegen voll (132,4 m) bzw.
über die schmale Nordmauer hinweg interpoliert (bis 133,7 m), Südkammer leer (Sohle 124,4 m); die Nordmauer selbst fehlt
im DGM (Hang vom Fluss in die Kammer).
Jetzt (nur diese Schleuse; Koordinaten aus OSM fest eingetragen, keine Datendatei):
  - LoD2-Körper 52003_1020 der Schleuse entfällt (lod2_mask),
  - Kammern (OSM 144146226 / 144146227, natural=water water=lock) als Bruchkanten im Gelände; Gelände in den Kammern
    auf SOHLE (kanten, sohle),
  - Kammermauern als Betonkörper nur an den Längsseiten (Innenfläche EINZUG m in der Kammer, Krone KRONE, Dicke WAND_D),
    vier Stemmtore auf den OSM-lock_gate-Linien (1305382000–003) (netze),
  - Wasser in beiden Kammern auf dem Unterwasser (neckar_pegel.KAMMERN).
Andere Schleusen (LoD2 52003_1020 in 459_5483, 464_5481, 473_5476, 479_5473, 483_5472, 500_5474, 500_5475) unverändert.
AKTIV = False -> wie vorher."""
import numpy as np
import shapely

AKTIV = True
KAMMERN = [   # OSM 144146226 (Nord), 144146227 (Süd); Ecken = Torlinien + Längsseiten
    [(505483.38, 5469995.03), (505579.12, 5470072.81), (505580.53, 5470073.96), (505576.39, 5470079.12),
     (505572.74, 5470083.62), (505475.82, 5470005.32), (505477.41, 5469998.57)],
    [(505493.79, 5469982.28), (505591.24, 5470062.48), (505588.42, 5470065.9), (505584.64, 5470070.46),
     (505583.27, 5470069.36), (505486.64, 5469991.39), (505488.61, 5469985.63)]]
LAENGS = [   # Längsseiten je Kammer (Ecken in Umlaufrichtung), ohne Torlinien
    [[(505483.38, 5469995.03), (505579.12, 5470072.81), (505580.53, 5470073.96)],
     [(505572.74, 5470083.62), (505475.82, 5470005.32)]],
    [[(505493.79, 5469982.28), (505591.24, 5470062.48)],
     [(505583.27, 5470069.36), (505486.64, 5469991.39)]]]
TORE = [[(505483.38, 5469995.03), (505477.41, 5469998.57), (505475.82, 5470005.32)],    # OSM 1305382000 Ober, Nord
        [(505493.79, 5469982.28), (505488.61, 5469985.63), (505486.64, 5469991.39)],    # 1305382001 Ober, Süd
        [(505580.53, 5470073.96), (505576.39, 5470079.12), (505572.74, 5470083.62)],    # 1305382002 Unter, Nord
        [(505591.24, 5470062.48), (505588.42, 5470065.9), (505584.64, 5470070.46)]]     # 1305382003 Unter, Süd
LOD2_FUNC = "52003_1020"
LOD2_MITTE = (505615.3, 5470072.4)       # Schwerpunkt des Körpers (lod2.parse 505_5469, Körper 3)
SOHLE = 124.4        # DGM-Sohle der Südkammer (beim Befliegen leer)
KRONE = 134.0        # DGM Mittel- und Südmauer
EINZUG = 0.4         # Mauerinnenfläche so weit in der Kammer; die Geländestufe liegt dahinter
WAND_D = 1.6         # Mauerdicke ab Innenfläche
TOR_D = 0.6
TOR_OBEN = KRONE - 0.3
FUSS = 0.5           # Wandfuß unter SOHLE


def _kammern():
    return [shapely.Polygon(k) for k in KAMMERN]


def flaeche():
    return shapely.union_all(_kammern()) if AKTIV else shapely.Polygon()


def lod2_mask(ke, kn, b):
    """Aufruf aus build.add_buildings: der LoD2-Schleusenkörper (52003_1020) dieser Schleuse."""
    c = np.asarray(b["centers"])
    m = np.zeros(len(c), bool)
    if not AKTIV or len(c) == 0:
        return m
    f = np.asarray(b["func"]).astype(str)
    return (f == LOD2_FUNC) & (np.hypot(c[:, 0] - LOD2_MITTE[0], c[:, 1] - LOD2_MITTE[1]) < 60.0)


def kanten(tb):
    """Bruchkanten (Kammerumriss + Innenring EINZUG) in der Kachel -> Liste Linien (für build.pslg)."""
    if not AKTIV:
        return []
    out = []
    for k in _kammern():
        for g in (k, k.buffer(-EINZUG, join_style="mitre")):
            if g.intersects(tb):
                out.append(shapely.set_precision(g.intersection(tb), 0.01).boundary)
    return out


def sohle(x, y, z):
    """Geländepunkte in den Kammern (ohne Umrisspunkte) -> SOHLE. -> (z, Anzahl)."""
    z = np.asarray(z, float)
    if not AKTIV or not len(z):
        return z, 0
    k = flaeche().buffer(-0.05)
    x, y = np.asarray(x, float), np.asarray(y, float)
    bb = shapely.box(x.min(), y.min(), x.max(), y.max())
    if not bb.intersects(k):
        return z, 0
    m = shapely.contains_xy(k, x, y)
    out = z.copy()
    out[m] = SOHLE
    return out, int(m.sum())


def _quad(P, F, a, b, c, d):
    i = len(P)
    P += [a, b, c, d]
    F += [(i, i + 1, i + 2), (i, i + 2, i + 3)]


def _koerper(line, innen_pt, d0, d1, z0, z1, kappen=True):
    """Quader längs `line` (2D-Polylinie) zwischen den Versätzen d0 < d1 (positiv = weg von innen_pt), z0..z1.
    -> (Punkte (n,3) UTM+z, Dreiecke), Flächen nach außen gerichtet, eigene Eckpunkte je Fläche."""
    L = shapely.LineString(line)
    side = 1.0
    if L.offset_curve(1.0).distance(shapely.Point(innen_pt)) < L.offset_curve(-1.0).distance(shapely.Point(innen_pt)):
        side = -1.0                                   # +1 m links liegt innen -> „außen“ ist rechts
    a = np.asarray(L.offset_curve(side * d0, join_style="mitre").coords)
    b = np.asarray(L.offset_curve(side * d1, join_style="mitre").coords)
    if len(a) != len(b):
        a = np.asarray([L.offset_curve(side * d0, join_style="mitre").interpolate(t, normalized=True).coords[0]
                        for t in np.linspace(0, 1, len(b))])
    P, F = [], []
    lo = lambda p: (p[0], p[1], z0)                  # noqa: E731
    hi = lambda p: (p[0], p[1], z1)                  # noqa: E731
    for i in range(len(a) - 1):
        _quad(P, F, lo(a[i]), lo(a[i + 1]), hi(a[i + 1]), hi(a[i]))        # Fläche bei d0
        _quad(P, F, lo(b[i + 1]), lo(b[i]), hi(b[i]), hi(b[i + 1]))        # Fläche bei d1
        _quad(P, F, hi(a[i]), hi(a[i + 1]), hi(b[i + 1]), hi(b[i]))        # Krone
    if kappen:
        _quad(P, F, lo(a[0]), hi(a[0]), hi(b[0]), lo(b[0]))
        _quad(P, F, lo(b[-1]), hi(b[-1]), hi(a[-1]), lo(a[-1]))
    P, F = np.array(P, float), np.array(F, int)
    # Ausrichtung je Dreieck nach außen (weg vom Körpermittel je Fläche) – robust gegen Umlaufsinn der Linie
    mid = np.r_[np.vstack([a, b]).mean(0), (z0 + z1) / 2]
    tri = P[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (nrm * (tri.mean(1) - mid)).sum(1) < 0
    F[flip] = F[flip][:, ::-1]
    return P, F


def netze(tb):
    """Mauern (Längsseiten) und Tore, nur Teile mit Schwerpunkt in der Kachel tb.
    -> [(Name, Punkte UTM+z, Dreiecke, Material)]"""
    if not AKTIV:
        return []
    out = []
    for name, teile in (("mauer", [(ln, k) for k, lns in zip(_kammern(), LAENGS) for ln in lns]),
                        ("tor", [(t, k) for t, k in zip(TORE, [_kammern()[0], _kammern()[1]] * 2)])):
        Ps, Fs = [], []
        n0 = 0
        for ln, k in teile:
            ip = k.representative_point()
            if name == "mauer":
                P, F = _koerper(ln, (ip.x, ip.y), -EINZUG, WAND_D - EINZUG, SOHLE - FUSS, KRONE)
            else:
                P, F = _koerper(ln, (ip.x, ip.y), -TOR_D / 2, TOR_D / 2, SOHLE - FUSS, TOR_OBEN, kappen=True)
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
