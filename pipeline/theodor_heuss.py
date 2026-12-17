"""Theodor-Heuss-Brücke Heidelberg als eigenes Modell.

Vorlage sind seine Fotos in
referenz/2026-12-01_neuenheim (04–06) und das Luftbild (build/thb/luftbild.py). Keine Fotos als Textur.

Vorher: zwei Betonkästen auf 14 dünnen Einzelstützen, geschlossene Brüstung mitten auf dem Radweg.
Jetzt (Maße aus Luftbild/Oberflächenmodell, Achse s von Süd nach Nord, q quer, +q = Westen):
  - ein Überbau 30,4 m breit: Fahrbahnen und Gleise bleiben die Decks aus build.add_bridge; außen je ein erhöhter
    Streifen (Bord 12 cm, Maststreifen, roter Radweg, Gehweg), befahrbar
  - Gesims, auskragende Gehwegplatte, Hauptträger, Trägerrost von unten
  - fünf Felder zu 38,5 m über Neckarstaden, Neckar und Neckarwiese, ein Feld über die Uferstraße
  - vier Wandpfeiler über die ganze Breite mit dunklen Granit-Eckquadern, ausladendem Kopf, Schieferabdeckung der
    Pfeilerenden und dreieckigen Betonkanzeln darüber; Wandscheibe am Nordufer, Widerlager
  - grünes Gittergeländer, grüne Lichtmasten (mit Licht), Fahnenmasten, Oberleitung mit Querdrähten
  - Treppen am Nordufer auf beiden Seiten zur Neckarwiese (sichtbar als Stufen, befahrbar als Rampe)

    python theodor_heuss.py            -> build/theodor_heuss.kn5
    python theodor_heuss.py pruefen    -> Maße und Höhenabgleich mit den Decks

Einbindung: build.add_bridge lässt für WAYS/RAILS Brüstung, Überbau und Stützen weg (owns); lamps.bridge_placements
stellt dort keine Laternen; make_track kopiert die Datei und hängt ext_config() an.
"""
import sys

import numpy as np

from alte_bruecke import Soup

WAYS = {39035878, 534193127, 79509567, 522802487, 254010816}      # Richtungsfahrbahnen (Ost: die ersten zwei)
RAILS = {39035880, 188890285}                                     # Straßenbahn
EAST = (39035878, 534193127)
WEST = (254010816, 522802487, 79509567)

_A0, _B0 = np.array([477714.0, 5473250.0]), np.array([477680.0, 5473469.0])
_T0 = (_B0 - _A0) / np.linalg.norm(_B0 - _A0)
_N0 = np.array([-_T0[1], _T0[0]])
A = _A0 - 0.76 * _N0                                  # Brückenmitte am Südende (aus den Rändern im Luftbild)
_B = _A0 + 192.0 * _T0 + 1.22 * _N0
T = (_B - A) / np.linalg.norm(_B - A)
N = np.array([-T[1], T[0]])

S0, S1 = -1.0, 222.0                                  # Widerlager Süd / Nord
PIERS = (37.75, 76.25, 114.8, 153.2)                  # Wandpfeiler (der vierte steht am Nordufer auf der Wiese)
WALL_N = (189.8, 191.0)                               # Wandscheibe am Nordufer vor der Uferstraße
# Treppenanlagen am Nordufer (Luftbild, Oberflächenmodell DOM1, Foto): Mitteltreppe von der Brücke zur
# Wiese, Nordrampe hinab zur Kanzel über dem Treppenfuß (auf einer Rundstütze), Südrampe zurück zur Brücke und ein kurzer
# Lauf nach Süden auf die Wiese. Maße für die Westseite; die Ostseite liegt um STAIR_DS versetzt.
STAIR_DS = {1: 0.0, -1: -2.0}
F0, F1, NB = 191.8, 196.3, 198.8                      # Mitteltreppe mit Wangen (s), Nordkante der Anlage
QT, QL, QP0, QW, QF, QP1 = 16.5, 18.6, 31.6, 34.3, 35.4, 36.0   # q: Treppenkopf, Podest Süd, Kanzel ab, Wangenende, Fuß, Kanzel bis
ZP, ZS, PAR, CHEEK, LAND, SLABP = 111.75, 109.4, 1.1, 0.35, 1.4, 0.35
PICKET_FROM = 78.85                                   # nördlich davon Stabgeländer (Fotos 14/15), südlich Streckmetall (Foto 6)
HALF = 15.2
RAISE = 0.12                                          # Bord
KERB = {1: 9.9, -1: 10.3}                             # Bordlinie West / Ost (Betrag)
GIRD, DEPTH, SLAB = 12.9, 2.25, 0.5                   # Hauptträger außen, Bauhöhe, Plattendicke
RIBS = ((12.4, 1.0), (8.8, 0.6), (5.3, 0.6), (1.75, 0.6))
WATER = 105.45
RAIL_Q = (1.31, -2.02)
MAST_Q = {1: 10.3, -1: 10.7}
LOD_FAR, LOD_NEAR = 2500.0, 900.0

M_CONC, M_PUTZ, M_GRAN, M_SLATE, M_UNDER = "thb_beton", "thb_putz", "thb_granit", "thb_schiefer", "thb_unten"
M_WALK, M_BIKE, M_CURB = "thb_gehweg", "thb_radweg", "thb_bord"
M_GREEN, M_MESH, M_POLE, M_WIRE, M_HEAD, M_LIGHT = "thb_gruen", "thb_gitter", "thb_mast", "thb_draht", "thb_kopf", "thb_light"
M_LGREEN, M_PICK, M_STEP, M_PILZ = "thb_hellgruen", "thb_staebe", "thb_stufe", "thb_pilz"
M_FLAG_R, M_FLAG_W = "thb_fahne_rot", "thb_fahne_weiss"


def stair_cut(sg):
    """Öffnung im Brückengeländer für Treppenkopf und Nordrampe (s von, bis)."""
    return F0 + STAIR_DS[sg], NB + STAIR_DS[sg]


def SB(q):
    """Südkante der Treppenanlage (läuft im Luftbild leicht schräg)."""
    return 186.9 + (q - 16.8) * 0.151


def owns(w):
    """Brückenwege, deren Brüstung/Überbau/Stützen dieses Modell ersetzt."""
    return w.get("id") in WAYS or w.get("id") in RAILS


def to_local(e, n):
    d = np.column_stack([np.asarray(e, float) - A[0], np.asarray(n, float) - A[1]])
    return d @ T, d @ N


def to_utm(s, q):
    s, q = np.asarray(s, float), np.asarray(q, float)
    return A[0] + s * T[0] + q * N[0], A[1] + s * T[1] + q * N[1]


_ROAD_NEAR = None


def _on_road(s, q, margin=0.5):
    """Liegt der Punkt (s, q) in der Fahrbahn einer Anschlussstraße (nicht der Brücke selbst)?"""
    global _ROAD_NEAR
    import shapely
    if _ROAD_NEAR is None:
        from roads import load_roads
        e0, n0 = to_utm(110.0, 0.0)
        c = shapely.Point(float(e0), float(n0))
        gs = [r["line"].buffer(r["w"] / 2 + margin) for r in load_roads()
              if not owns(r) and not r.get("tunnel") and r["line"].distance(c) < 260]
        _ROAD_NEAR = shapely.union_all(gs) if gs else shapely.Polygon()
        shapely.prepare(_ROAD_NEAR)
    e, n = to_utm(s, q)
    return bool(shapely.contains_xy(_ROAD_NEAR, float(e), float(n)))


class Parts:
    """Dreieckssammlungen je Mesh-Name (lokale Koordinaten s, q, z)."""

    def __init__(self):
        self.d = {}

    def __getitem__(self, name):
        return self.d.setdefault(name, Soup())


def _both(soup, mat, tris):
    """beidseitig sichtbar"""
    t = np.asarray(tris, float).reshape(-1, 3, 3)
    soup.d.setdefault(mat, []).append(t)
    soup.d[mat].append(t[:, ::-1].copy())


def _bar(soup, mat, p0, p1, w, h):
    """vierseitiger Stab von p0 nach p1 (Breite w quer, Höhe h)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    d /= max(np.linalg.norm(d), 1e-9)
    up = np.array([0.0, 0.0, 1.0])
    if abs(d[2]) > 0.9:
        up = np.array([1.0, 0.0, 0.0])
    lat = np.cross(up, d)
    lat /= np.linalg.norm(lat)
    up2 = np.cross(d, lat)
    c = [lat * w / 2 + up2 * h / 2, -lat * w / 2 + up2 * h / 2, -lat * w / 2 - up2 * h / 2, lat * w / 2 - up2 * h / 2]
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        soup.quad(mat, p0 + a, p0 + b, p1 + b, p1 + a, (a + b) / 2)


def _profiles():
    """Deckhöhe West / Ost / Mitte als Funktionen von s (aus bridges.profile der Fahrbahnen)."""
    import bridges
    import build as B
    if not B._W:
        B._init_worker()
    by = {r["id"]: r for r in B._W["roads"] if r["id"] in WAYS}
    out = {}
    for key, ids in (("w", WEST), ("e", EAST)):
        ss, zz = [], []
        for i in ids:
            _, xy, z, _ = bridges.profile(by[i])
            s, _ = to_local(xy[:, 0], xy[:, 1])
            ss.append(s)
            zz.append(z)
        ss, zz = np.concatenate(ss), np.concatenate(zz)
        o = np.argsort(ss)
        sg = np.arange(S0 - 6.0, S1 + 6.01, 1.0)
        out[key] = (sg, np.interp(sg, ss[o], zz[o]))
    return out


def _stair(P, sg, zdeck):
    """Treppenanlage einer Seite (sg = 1 West, −1 Ost). Wände sichtbar und fest (1WALL_thb_treppenhaus), Rampen und
    Podeste befahrbar (1ROAD_thb_rampe), Stufen sichtbar (thb_treppe) über einer unsichtbaren Rampe (1ROAD_thb_treppe)."""
    from geo import sample
    d = STAIR_DS[sg]
    W, R, ST, HID, G = P["1WALL_thb_treppenhaus"], P["1ROAD_thb_rampe"], P["thb_treppe"], P["1ROAD_thb_treppe"], P["thb_gelaender"]

    def pt(s, q, z):
        return (s + d, sg * q, float(z))

    def o(os_, oq, oz):
        return (os_, sg * oq, oz)

    def ground(s0, s1, q0, q1):
        ss, qq = np.meshgrid(np.linspace(s0, s1, 4) + d, sg * np.linspace(q0, q1, 4))
        e, n = to_utm(ss.ravel(), qq.ravel())
        return float(np.median(sample(e, n)))

    ztop = float(zdeck((F0 + NB) / 2 + d)) + RAISE
    zg = ground(F0, F1, QF, QF + 2.0)
    zb = zg - 0.6

    def wall(pts, t, zt_, zb_=None, side=1, bottom=False, mat=M_PUTZ):
        """Wand entlang pts [(s, q), …]: eine Fläche auf der Linie, Dicke t nach links (side=1) oder rechts (−1) der
        Laufrichtung; zt_/zb_ = Ober-/Unterkante je Punkt (Unterkante sonst im Boden)."""
        pts = np.asarray(pts, float)
        zt_ = np.broadcast_to(np.asarray(zt_, float), (len(pts),))
        zl_ = np.broadcast_to(np.asarray(zb if zb_ is None else zb_, float), (len(pts),))
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            dv = p1 - p0
            ln = np.linalg.norm(dv)
            if ln < 1e-6:
                continue
            n = side * np.array([-dv[1], dv[0]]) / ln
            tv = dv / ln
            a0, a1, b0, b1 = pt(*p0, zl_[i]), pt(*p0, zt_[i]), pt(*p1, zl_[i + 1]), pt(*p1, zt_[i + 1])
            c0, c1, d0, d1 = pt(*(p0 + n * t), zl_[i]), pt(*(p0 + n * t), zt_[i]), pt(*(p1 + n * t), zl_[i + 1]), pt(*(p1 + n * t), zt_[i + 1])
            W.quad(mat, a0, b0, b1, a1, o(-n[0], -n[1], 0))
            W.quad(mat, c0, d0, d1, c1, o(n[0], n[1], 0))
            W.quad(mat, a1, b1, d1, c1, (0, 0, 1))
            if bottom:
                W.quad(mat, a0, b0, d0, c0, (0, 0, -1))
            if i == 0:
                W.quad(mat, a0, c0, c1, a1, o(-tv[0], -tv[1], 0))
            if i == len(pts) - 2:
                W.quad(mat, b0, d0, d1, b1, o(tv[0], tv[1], 0))

    # ---- Mitteltreppe: Granitstufen, ein Zwischenpodest, Fuß vor dem Wangenende ----
    nst = int(np.ceil((ztop - zg) / 0.16))
    r = (ztop - zg) / nst
    go = (QF - QT - LAND) / nst
    kl = int(round((24.0 - QT) / go))
    qs = QT + np.arange(nst + 1) * go + np.where(np.arange(nst + 1) >= kl, LAND, 0.0)        # Stufenvorderkanten, qs[nst] = QF
    RQ, RZ = [QT, QT + kl * go, QT + kl * go + LAND, QF], [ztop, ztop - kl * r, ztop - kl * r, zg]
    fz = lambda q: np.interp(q, RQ, RZ)                                                       # noqa: E731
    ramp_n = lambda q: ztop + (ZP - ztop) * np.clip((np.asarray(q, float) - QT) / (QP0 - QT), 0, 1)    # noqa: E731
    ramp_s = lambda q: ZS + (ZP - ZS) * np.clip((np.asarray(q, float) - QL) / (QP0 - QL), 0, 1)        # noqa: E731
    a, b = F0 + CHEEK, F1 - CHEEK
    for i in range(nst):
        z0, z1 = ztop - i * r, ztop - (i + 1) * r
        ST.quad(M_STEP, pt(a, qs[i], z0), pt(b, qs[i], z0), pt(b, qs[i], z1), pt(a, qs[i], z1), o(0, 1, 0))
        if i < nst - 1:
            ST.quad(M_STEP, pt(a, qs[i], z1), pt(b, qs[i], z1), pt(b, qs[i + 1], z1), pt(a, qs[i + 1], z1), (0, 0, 1))
        if qs[i + 1] > QW:                                       # Stufen vor dem Wangenende: Seiten schließen
            qa = max(qs[i], QW)
            for s_, os_ in ((a, -1), (b, 1)):
                ST.quad(M_STEP, pt(s_, qa, zb), pt(s_, qs[i + 1], zb), pt(s_, qs[i + 1], z1), pt(s_, qa, z1), o(os_, 0, 0))
    rq, rz = RQ + [QF + 0.6], RZ + [zg - 0.05]
    HID.strip(M_CONC, [pt(a, q, z) for q, z in zip(rq, rz)], [pt(b, q, z) for q, z in zip(rq, rz)], (0, 0, 1))
    for s_ in (a + 0.07, b - 0.07):                              # Handläufe an den Wangen
        for (q0, z0), (q1, z1) in zip(zip(RQ[:-1], RZ[:-1]), zip(RQ[1:], RZ[1:])):
            q1 = min(q1, QW)
            if q1 > q0:
                _bar(G, M_LGREEN, pt(s_, q0, z0 + 0.9), pt(s_, q1, fz(q1) + 0.9), 0.05, 0.05)

    # ---- Treppenkopf, Nordrampe hinab zur Kanzel ----
    R.quad(M_WALK, pt(a, HALF, ztop), pt(NB - 0.25, HALF, ztop), pt(NB - 0.25, QT, ztop), pt(a, QT, ztop), (0, 0, 1))
    qn = np.array([QT, QP0])
    R.strip(M_WALK, [pt(F1, q, ramp_n(q)) for q in qn], [pt(NB - 0.25, q, ramp_n(q)) for q in qn], (0, 0, 1))
    qv = np.unique(np.r_[np.arange(QT, QP0, 1.0), QP0, RQ[1], RQ[2], QL])
    wall([(F1, q) for q in qv], CHEEK, ramp_n(qv) + PAR, side=1)                              # Wange Nord trägt die Rampe
    wall([(F1, QP0), (F1, QW)], CHEEK, ZP - SLABP, side=1)
    qo = np.r_[HALF, qv]
    wall([(NB, q) for q in qo], 0.25, ramp_n(qo) + PAR, side=1)                               # Außenwand Nord
    W.quad(M_PUTZ, pt(F1, QP0, zb), pt(NB, QP0, zb), pt(NB, QP0, ZP - SLABP), pt(F1, QP0, ZP - SLABP), o(0, 1, 0))

    # ---- Wange Süd: unter dem Handlauf Treppenwange, darüber die Wand der Südrampe (der Keil in Foto 15) ----
    wall([(F0, q) for q in qo], CHEEK, np.maximum(fz(qo) + 1.0, ramp_s(qo) + PAR), side=-1)
    wall([(F0, QP0), (F0, QW)], CHEEK, ZP - SLABP, side=-1)

    # ---- Kanzel über dem Treppenfuß: Platte mit Brüstung, Ecken abgeschrägt, Rundstütze ----
    PL = [(SB(QP0), QP0), (SB(QP1 - 1.0), QP1 - 1.0), (SB(QP1) + 1.0, QP1), (NB - 1.0, QP1), (NB, QP1 - 1.0), (NB, QP0)]
    for i in range(1, len(PL) - 1):
        R.add(M_WALK, [[pt(*PL[0], ZP), pt(*PL[i], ZP), pt(*PL[i + 1], ZP)]], (0, 0, 1))
        ST.add(M_CONC, [[pt(*PL[0], ZP - SLABP), pt(*PL[i], ZP - SLABP), pt(*PL[i + 1], ZP - SLABP)]], (0, 0, -1))
    wall(PL, 0.25, ZP + PAR, zb_=ZP - SLABP, side=-1, bottom=True)
    wall([(F0, QP0), (F1, QP0)], 0.25, ZP + PAR, zb_=ZP - SLABP, side=1, bottom=True)         # Brüstung über dem Treppenlauf
    cs_, cq_ = F0 + 0.15 + d, sg * (QW + 0.38)                  # Rundstütze vor dem Ende der Südwange (Foto 15)
    zc = ZP - SLABP
    W.lathe(M_PUTZ, cs_, cq_, [(0.40, zg - 0.2), (0.40, zg + 0.55), (0.22, zg + 0.55), (0.22, zc - 0.12), (0.30, zc - 0.12), (0.30, zc)], n=12)

    # ---- Südrampe von der Kanzel zurück zur Brücke, Podest, kurzer Lauf nach Süden auf die Wiese ----
    qr_ = np.array([QL, QP0])
    R.strip(M_WALK, [pt(SB(q) + 0.25, q, ramp_s(q)) for q in qr_], [pt(F0, q, ramp_s(q)) for q in qr_], (0, 0, 1))
    wall([(SB(q), q) for q in qr_], 0.25, ramp_s(qr_) + PAR, side=-1)
    W.quad(M_PUTZ, pt(SB(QP0), QP0, zb), pt(F0, QP0, zb), pt(F0, QP0, ZP - SLABP), pt(SB(QP0), QP0, ZP - SLABP), o(0, 1, 0))
    SL = 187.0
    zg2 = ground(SL - 6.0, SL - 4.0, QT, QL)
    n2 = int(np.ceil((ZS - zg2) / 0.17))
    r2, go2 = (ZS - zg2) / n2, 0.32
    SE = SL - n2 * go2
    R.quad(M_WALK, pt(SL, QT + 0.25, ZS), pt(F0, QT + 0.25, ZS), pt(F0, QL, ZS), pt(SL, QL, ZS), (0, 0, 1))
    for i in range(n2):
        s0, s1 = SL - i * go2, SL - (i + 1) * go2
        z0, z1 = ZS - i * r2, ZS - (i + 1) * r2
        ST.quad(M_STEP, pt(s0, QT + 0.25, z0), pt(s0, QL, z0), pt(s0, QL, z1), pt(s0, QT + 0.25, z1), o(-1, 0, 0))
        if i < n2 - 1:
            ST.quad(M_STEP, pt(s0, QT + 0.25, z1), pt(s0, QL, z1), pt(s1, QL, z1), pt(s1, QT + 0.25, z1), (0, 0, 1))
    HID.quad(M_CONC, pt(SL, QT + 0.25, ZS), pt(SL, QL, ZS), pt(SE - 0.5, QL, zg2 - 0.05), pt(SE - 0.5, QT + 0.25, zg2 - 0.05), (0, 0, 1))
    wall([(SE, QT), (SL, QT), (F0, QT)], 0.25, [zg2 + 1.0, ZS + PAR, ZS + PAR], side=1)       # Wand zur Brücke hin
    wall([(SE, QL + 0.25), (SL, QL + 0.25)], 0.25, [zg2 + 1.0, ZS + PAR], side=-1)            # Wange zur Wiese hin
    return dict(ztop=round(ztop, 2), zg=round(zg, 2), stufen=nst, steigung=round(r, 3), auftritt=round(go, 3),
                podest_q=round(RQ[1], 1), zg_sued=round(zg2, 2), stufen_sued=n2)


def model():
    pr = _profiles()
    zw = lambda s: np.interp(s, *pr["w"])                       # noqa: E731
    ze = lambda s: np.interp(s, *pr["e"])                       # noqa: E731
    zside = {1: zw, -1: ze}
    zs = lambda s: np.minimum(zw(s), ze(s))                     # noqa: E731
    P = Parts()
    sv = np.unique(np.r_[np.arange(S0, S1, 2.0), S1, *stair_cut(1), *stair_cut(-1)])

    def line(s, q, z):
        s = np.asarray(s, float)
        return np.column_stack([s, np.broadcast_to(np.asarray(q, float), s.shape), np.broadcast_to(z, s.shape)])

    # ---- erhöhte Seitenstreifen (befahrbar) ----
    for sg in (1, -1):
        zf = zside[sg](sv)
        kerb = np.full(len(sv), KERB[sg])
        if sg == 1:                                             # Ausfahrt zur Bismarckstraße: Bord weicht aus
            kerb = np.where(sv < 12.0, 9.9 + (12.0 - sv) / 13.0 * 3.1, kerb)
        k1 = kerb + 0.08
        strip_o = np.minimum(k1 + 0.72, HALF - 0.6)
        bike_o = np.clip(np.maximum(strip_o, 12.75 if sg == 1 else 12.9), None, HALF - 0.45)
        edge = np.full(len(sv), HALF - 0.25)
        w = P["1ROAD_thb_gehweg"]
        for qa, za, qb, zb_, mat in ((kerb, 0.0, k1, RAISE, M_CURB), (k1, RAISE, strip_o, RAISE, M_WALK),
                                     (strip_o, RAISE, bike_o, RAISE, M_BIKE), (bike_o, RAISE, edge, RAISE, M_WALK)):
            w.strip(mat, line(sv, sg * qa, zf + za), line(sv, sg * qb, zf + zb_), (0, 0, 1))
        # Aufkantung unter dem Geländer (an den Treppen offen), Gesims, Kragplatte, Hauptträger
        b = P["thb_ueberbau"]
        c0, c1 = stair_cut(sg)
        for a0, a1 in ((S0, c0), (c1, S1)):
            m = (sv >= a0) & (sv <= a1)
            b.strip(M_CONC, line(sv[m], sg * (HALF - 0.25), zf[m] + RAISE), line(sv[m], sg * (HALF - 0.25), zf[m] + 0.30),
                    (0, -sg, 0))
            b.strip(M_CONC, line(sv[m], sg * (HALF - 0.25), zf[m] + 0.30), line(sv[m], sg * HALF, zf[m] + 0.30), (0, 0, 1))
        m = (sv > c0 - 0.01) & (sv < c1 + 0.01)                  # Gehweg läuft an der Treppe bis zur Kante durch
        w.strip(M_WALK, line(sv[m], sg * (HALF - 0.25), zf[m] + RAISE), line(sv[m], sg * HALF, zf[m] + RAISE), (0, 0, 1))
        b.strip(M_CONC, line(sv, sg * HALF, zf + 0.30), line(sv, sg * HALF, zf - 0.55), (0, sg, 0))
        b.strip(M_CONC, line(sv, sg * HALF, zf - 0.55), line(sv, sg * (HALF - 0.35), zf - 0.55), (0, 0, -1))
        b.strip(M_CONC, line(sv, sg * (HALF - 0.35), zf - 0.55), line(sv, sg * GIRD, zs(sv) - 0.80), (0, 0, -1))
        b.strip(M_CONC, line(sv, sg * GIRD, zs(sv) - 0.80), line(sv, sg * GIRD, zs(sv) - DEPTH), (0, sg, 0))
    # ---- Untersicht: Trägerrost ----
    zz = zs(sv)
    pts = []
    for c, wd in sorted([(sg * c, wd) for c, wd in RIBS for sg in (1, -1)]):
        pts += [(c - wd / 2, -DEPTH, 0), (c + wd / 2, -DEPTH, 1)]
    cross = [pts[0]]
    for i in range(1, len(pts)):
        q, dz, kind = pts[i]
        if kind == 0:                                           # neuer Träger: Platte davor schließen
            cross += [(pts[i - 1][0], -SLAB, 2), (q, -SLAB, 2), (q, -DEPTH, 0)]
        else:
            cross.append((q, dz, 1))
    u = P["thb_ueberbau"]
    for (qa, da, _), (qb, db, _) in zip(cross[:-1], cross[1:]):
        if abs(qa - qb) < 1e-6:
            out = (0, 1 if db > da else -1, 0)                  # Trägerflanke zeigt zur offenen Seite
        else:
            out = (0, 0, -1)
        u.strip(M_UNDER, line(sv, qa, zz + da), line(sv, qb, zz + db), out)

    # ---- Wandpfeiler ----
    pier = P["thb_pfeiler"]
    QS, QH, TS, TH = HALF + 1.4, HALF + 2.0, 1.5, 2.1
    for ip, p in enumerate(PIERS):
        land = ip == len(PIERS) - 1
        base = 105.0 if land else 102.5
        zt = float(zs(p))
        z_sh, z_hd = 109.4, 110.1
        zo, zi = zt - 2.6, zt - 1.0

        def away(c, p=p):
            o = c - [p, 0.0, 0.0]
            o[:, 2] = 0
            return o

        def away_dn(c, p=p):
            o = c - [p, 0.0, 0.0]
            o[:, 2] = -0.3 * np.hypot(o[:, 0], o[:, 1])
            return o
        sh = [(p - TS, -QS), (p + TS, -QS), (p + TS, QS), (p - TS, QS)]
        hd = [(p - TH, -QH), (p + TH, -QH), (p + TH, QH), (p - TH, QH)]
        for i in range(4):
            (s_a, q_a), (s_b, q_b) = sh[i], sh[(i + 1) % 4]
            (h_a, g_a), (h_b, g_b) = hd[i], hd[(i + 1) % 4]
            pier.quad(M_PUTZ, (s_a, q_a, base), (s_b, q_b, base), (s_b, q_b, z_sh), (s_a, q_a, z_sh), away)
            pier.quad(M_PUTZ, (s_a, q_a, z_sh), (s_b, q_b, z_sh), (h_b, g_b, z_hd), (h_a, g_a, z_hd), away_dn)
        zr = zt - 1.35                                           # Schieferdach steigt unter der Kragplatte bis zum Hauptträger
        for ss in (p - TH, p + TH):                              # Kopf: Längsseiten
            o = (np.sign(ss - p), 0, 0)
            pier.quad(M_PUTZ, (ss, -GIRD, z_hd), (ss, GIRD, z_hd), (ss, GIRD, zt - DEPTH), (ss, -GIRD, zt - DEPTH), o)
            for sg in (1, -1):
                pier.quad(M_PUTZ, (ss, sg * GIRD, z_hd), (ss, sg * QH, z_hd), (ss, sg * QH, zo), (ss, sg * GIRD, zr), o)
        for sg in (1, -1):                                       # Kopf: Stirnseiten, Schieferabdeckung, Vorlage am Hauptträger
            pier.quad(M_PUTZ, (p - TH, sg * QH, z_hd), (p + TH, sg * QH, z_hd), (p + TH, sg * QH, zo), (p - TH, sg * QH, zo),
                      (0, sg, 0))
            pier.quad(M_SLATE, (p - TH - 0.1, sg * (QH + 0.1), zo - 0.08), (p + TH + 0.1, sg * (QH + 0.1), zo - 0.08),
                      (p + TH + 0.1, sg * GIRD, zr), (p - TH - 0.1, sg * GIRD, zr), (0, sg, 1))
            qa_, qb_ = sorted((sg * (GIRD - 0.05), sg * (GIRD + 0.55)))
            pier.box(M_PUTZ, (p - 0.75, qa_, zr - 0.3), (p + 0.75, qb_, zt - 0.6), "xXyY")
        # Granit-Eckquader nur an den beiden südlichen Flusspfeilern (Foto 6); die nördlichen sind glatt (Foto 14)
        zq = WATER + 0.05
        for cs in ((1, -1) if ip < 2 else ()):
            for cq in (1, -1):
                cx, cy = p + cs * TS, cq * QS
                for i in range(6):
                    la, lb = (1.15, 0.55) if (i + (cs > 0) + (cq > 0)) % 2 else (0.55, 1.15)
                    z0, z1 = zq + 0.5 * i + 0.012, zq + 0.5 * i + 0.488
                    xs = sorted((cx + cs * 0.045, cx - cs * la))
                    ys = sorted((cy + cq * 0.045, cy - cq * 0.02))
                    pier.box(M_GRAN, (xs[0], ys[0], z0), (xs[1], ys[1], z1))
                    xs = sorted((cx + cs * 0.045, cx - cs * 0.02))
                    ys = sorted((cy + cq * 0.045, cy - cq * lb))
                    pier.box(M_GRAN, (xs[0], ys[0], z0), (xs[1], ys[1], z1))
        # Kanzeln: im Grundriss dreieckig (Luftbild), hohe Betonbrüstung, Konsole von der Vorlage am Hauptträger (Fotos 14/15)
        kz = P["thb_kanzel"]
        for sg in (1, -1):
            zf = float(zside[sg](p))
            b0, b1, ap = np.array([p - 2.6, sg * HALF]), np.array([p + 2.6, sg * HALF]), np.array([p, sg * (HALF + 2.5)])
            zl, zfl, ztop = zf - 0.75, zf + RAISE, zf + 1.35
            cen = (b0 + b1 + ap) / 3
            kz.add(M_WALK, [[(*b0, zfl), (*b1, zfl), (*ap, zfl)]], (0, 0, 1))
            kz.add(M_CONC, [[(*b0, zl), (*b1, zl), (*ap, zl)]], (0, 0, -1))
            for u0, u1 in ((b0, ap), (ap, b1)):
                d = (u1 - u0) / np.linalg.norm(u1 - u0)
                nin = np.array([-d[1], d[0]])
                if nin @ (cen - u0) < 0:
                    nin = -nin
                o3 = np.array([-nin[0], -nin[1], 0.0])
                v0, v1 = u0 + nin * 0.25, u1 + nin * 0.25
                kz.quad(M_CONC, (*u0, zl), (*u1, zl), (*u1, ztop), (*u0, ztop), o3)
                kz.quad(M_CONC, (*v0, zfl), (*v1, zfl), (*v1, ztop), (*v0, ztop), -o3)
                kz.quad(M_CONC, (*u0, ztop), (*u1, ztop), (*v1, ztop), (*v0, ztop), (0, 0, 1))
            qa, qb = sg * (GIRD + 0.55), sg * (HALF + 1.6)
            za_, zb_k, zc_ = zt - 1.5, zl - 0.02, zt - 0.6
            kz.quad(M_CONC, (p - 0.75, qa, za_), (p + 0.75, qa, za_), (p + 0.75, qb, zb_k), (p - 0.75, qb, zb_k), (0, sg * 0.3, -1))
            for ss in (p - 0.75, p + 0.75):
                kz.add(M_CONC, [[(ss, qa, za_), (ss, qb, zb_k), (ss, qa, zc_)],
                                [(ss, qb, zb_k), (ss, sg * HALF, zf - 0.55), (ss, qa, zc_)]], (np.sign(ss - p), 0, 0))

    # ---- Wandscheibe Nordufer, Widerlager ----
    wl = P["thb_pfeiler"]
    a, b = WALL_N
    zt = float(zs((a + b) / 2)) - SLAB
    wl.box(M_PUTZ, (a, -HALF + 0.4, 105.5), (b, HALF - 0.4, zt), "xXyY")
    for se, sgn in ((S0 + 0.2, 1), (S1 - 0.2, -1)):
        zt = float(zs(se))
        wl.quad(M_CONC, (se, -HALF, 104.0), (se, HALF, 104.0), (se, HALF, zt - SLAB), (se, -HALF, zt - SLAB), (sgn, 0, 0))

    # ---- Kollision der Pfeiler und der Wandscheibe (Neckarwiese und Flussbett sind befahrbar) ----
    pc = P["1WALL_thb_pfeiler"]
    for a_, b_, qh, zb0 in [(p - TS, p + TS, QS, 102.5) for p in PIERS] + [(WALL_N[0], WALL_N[1], HALF - 0.4, 105.5)]:
        c4 = [(a_, -qh), (b_, -qh), (b_, qh), (a_, qh)]
        for i in range(4):
            (s_a, q_a), (s_b, q_b) = c4[i], c4[(i + 1) % 4]
            _both(pc, M_CONC, [[(s_a, q_a, zb0), (s_b, q_b, zb0), (s_b, q_b, 111.0)], [(s_a, q_a, zb0), (s_b, q_b, 111.0), (s_a, q_a, 111.0)]])

    # ---- Geländer: Pfosten, Holme, Gitter (grün), Kollision ----
    g, col = P["thb_gelaender"], P["1WALL_thb_gelaender"]

    def railing(pts, stab):
        """pts: [(s, q, z_Aufkantung), …] – Pfosten an jedem Punkt, Holme, dazwischen Stäbe (stab) oder Streckmetall."""
        pts = [np.asarray(p_, float) for p_ in pts]
        mg = M_LGREEN if stab else M_GREEN
        for c in pts:
            g.box(mg, (c[0] - 0.03, c[1] - 0.03, c[2]), (c[0] + 0.03, c[1] + 0.03, c[2] + 1.05), "xXyYZ")
        for a_, b_ in zip(pts[:-1], pts[1:]):
            _bar(g, mg, a_ + [0, 0, 1.03], b_ + [0, 0, 1.03], 0.06, 0.05)
            _bar(g, mg, a_ + [0, 0, 0.10], b_ + [0, 0, 0.10], 0.04, 0.04)
            if not stab:
                _bar(g, mg, a_ + [0, 0, 0.56], b_ + [0, 0, 0.56], 0.04, 0.04)
            _both(P["thb_staebe" if stab else "thb_gitter"], M_PICK if stab else M_MESH,
                  [[a_ + [0, 0, 0.12], b_ + [0, 0, 0.12], b_ + [0, 0, 1.01]], [a_ + [0, 0, 0.12], b_ + [0, 0, 1.01], a_ + [0, 0, 1.01]]])

    def barrier(pts, lo=-0.1, hi=1.8):
        """unsichtbare Wand entlang pts [(s, q, z_Boden), …]"""
        pts = np.asarray(pts, float)
        L0, L1 = pts + [0, 0, lo], pts + [0, 0, hi]
        _both(col, M_CONC, np.concatenate([np.stack([L0[:-1], L0[1:], L1[1:]], 1), np.stack([L0[:-1], L1[1:], L1[:-1]], 1)]))

    for sg in (1, -1):
        zf = zside[sg]
        q = sg * (HALF - 0.125)
        cuts = sorted([(p - 2.6, p + 2.6) for p in PIERS] + [stair_cut(sg)])
        segs, a = [], S0
        for c0, c1 in cuts:
            segs.append((a, c0))
            a = c1
        segs.append((a, S1))
        for a, b in segs:
            n = max(1, int(round((b - a) / 2.5)))
            railing([(s_, q, float(zf(s_)) + 0.30) for s_ in np.linspace(a, b, n + 1)], (a + b) / 2 > PICKET_FROM)
        for a, b in ((S0, stair_cut(sg)[0]), (stair_cut(sg)[1], S1)):
            m = (sv >= a) & (sv <= b)
            barrier(line(sv[m], sg * (HALF - 0.3), zf(sv[m])))

    # ---- Übergänge an den vier Enden: Streifen läuft auf den Gehweg der Anschlussstraße, außen Stützwand ----
    # (Ende, Seite): (Länge, Bord am Ende, Außenkante am Ende, Absenkung am Ende, Unterkante der Stützwand)
    ENDS = {(S0, 1): (3.0, 13.6, 15.2, 0.20, 108.0), (S0, -1): (5.0, 10.3, 13.6, 0.20, 108.0),
            (S1, 1): (8.0, 9.9, 12.2, 0.0, 105.0), (S1, -1): (8.0, 10.3, 11.6, 0.0, 105.0)}
    ex = P["1ROAD_thb_gehweg"]
    for (se, sg), (ln, k_b, o_b, drop, zbot) in ENDS.items():
        dirn = -1.0 if se == S0 else 1.0
        sb = se + dirn * ln
        za = float(zside[sg](se))
        zb_ = za - drop
        k_a = 13.0 if (se == S0 and sg == 1) else KERB[sg]
        ka, kb, oa, ob = sg * k_a, sg * k_b, sg * HALF, sg * o_b
        ex.quad(M_CURB, (se, ka, za), (se, ka + sg * 0.08, za + RAISE), (sb, kb + sg * 0.08, zb_ + RAISE), (sb, kb, zb_), (0, 0, 1))
        ex.quad(M_WALK, (se, ka + sg * 0.08, za + RAISE), (se, oa, za + RAISE), (sb, ob, zb_ + RAISE), (sb, kb + sg * 0.08, zb_ + RAISE),
                (0, 0, 1))
        nn = np.array([-(ob - oa), sb - se, 0.0])
        nn = nn if nn[1] * sg > 0 else -nn                                     # nach außen
        P["thb_ueberbau"].quad(M_CONC, (se, oa, zbot), (sb, ob, zbot), (sb, ob, zb_ + 0.30), (se, oa, za + 0.30), nn)
        n = max(1, int(round(ln / 2.5)))
        t = np.linspace(0, 1, n + 1)
        inset = 0.125
        railing([(se + (sb - se) * u, oa + (ob - oa) * u - sg * inset, za + (zb_ - za) * u + 0.30) for u in t], se == S1)
        barrier([(se + (sb - se) * u, oa + (ob - oa) * u - sg * 0.3, za + (zb_ - za) * u) for u in t])

    # ---- Treppenanlagen am Nordufer (beide Seiten) ----
    info = {sg: _stair(P, sg, zside[sg]) for sg in (1, -1)}

    # ---- Masten, Leuchten, Fahnen, Oberleitung (Standorte aus den Mastschatten im Luftbild) ----
    mast, wire, glow, pilz, flags = P["thb_masten"], P["thb_draht"], P["thb_leuchten"], P["thb_pilzleuchten"], P["thb_fahnen"]
    groups = list(PIERS) + [193.5]                               # je Gruppe: Fahne – Lichtmast – Fahne im Abstand von 6 m
    for s_ in groups + [2.5, 221.5]:
        tops = {}
        for sg in (1, -1):
            qm = sg * MAST_Q[sg]
            if _on_road(s_, qm):                                 # („die grüne Säule steht auf der
                continue                                         # Straße“): kein Mast in der Fahrbahn der Anschlussstraßen
            z0 = float(zside[sg](s_)) + RAISE
            mast.lathe(M_LGREEN, s_, qm, [(0.12, z0), (0.085, z0 + 9.6), (0.0, z0 + 9.65)], n=8)
            _bar(mast, M_LGREEN, (s_, qm, z0 + 9.5), (s_, qm - sg * 0.6, z0 + 9.56), 0.07, 0.07)
            qh0, qh1 = sorted((qm - sg * 0.25, qm - sg * 1.15))
            mast.box(M_HEAD, (s_ - 0.2, qh0, z0 + 9.5), (s_ + 0.2, qh1, z0 + 9.64), "xXyYZ")
            glow.quad(M_LIGHT, (s_ - 0.17, qh0 + 0.05, z0 + 9.49), (s_ + 0.17, qh0 + 0.05, z0 + 9.49),
                      (s_ + 0.17, qh1 - 0.05, z0 + 9.49), (s_ - 0.17, qh1 - 0.05, z0 + 9.49), (0, 0, -1))
            tops[sg] = (s_, qm, z0 + 7.4)
        if s_ in groups and len(tops) == 2:                      # Querdraht der Oberleitung
            _bar(wire, M_WIRE, tops[1], tops[-1], 0.03, 0.03)
            for qr in RAIL_Q:
                zq_ = tops[1][2] + (tops[-1][2] - tops[1][2]) * (tops[1][1] - qr) / (tops[1][1] - tops[-1][1])
                _bar(wire, M_WIRE, (s_, qr, zq_), (s_, qr, float(zs(s_)) + 5.7), 0.02, 0.02)
    for gi, s0_ in enumerate(groups):                            # Fahnenmasten mit einfarbigen Fahnen (keine Aufdrucke)
        for ds in (-6.0, 6.0):
            for sg in (1, -1):
                s_, qm = s0_ + ds, sg * MAST_Q[sg]
                if _on_road(s_, qm):
                    continue
                z0 = float(zside[sg](s_)) + RAISE
                mast.lathe(M_POLE, s_, qm, [(0.07, z0), (0.045, z0 + 8.8), (0.0, z0 + 8.85)], n=6)
                zt_, zb_ = z0 + 8.7, z0 + 5.0
                cols = [(0.06, 0.0), (0.6, 0.09), (1.15, -0.05)]
                for (da, qa), (db, qb) in zip(cols[:-1], cols[1:]):
                    _both(flags, M_FLAG_R if gi % 2 == 0 else M_FLAG_W,
                          [[(s_ - da, qm + qa, zb_), (s_ - db, qm + qb, zb_), (s_ - db, qm + qb, zt_)],
                           [(s_ - da, qm + qa, zb_), (s_ - db, qm + qb, zt_), (s_ - da, qm + qa, zt_)]])
    for p in PIERS:                                              # zwei Pilzleuchten in jeder Kanzel
        for sg in (1, -1):
            for ds in (-1.8, 1.8):
                s_, q_ = p + ds, sg * (HALF + 0.3)
                z0 = float(zside[sg](s_)) + RAISE
                mast.lathe(M_LGREEN, s_, q_, [(0.06, z0), (0.05, z0 + 3.2), (0.10, z0 + 3.3)], n=6)
                pilz.lathe(M_PILZ, s_, q_, [(0.10, z0 + 3.3), (0.30, z0 + 3.5)], n=10)
                mast.lathe(M_LGREEN, s_, q_, [(0.31, z0 + 3.5), (0.31, z0 + 3.56), (0.0, z0 + 3.64)], n=10)
    cs_ = np.unique(np.r_[np.arange(S0, S1, 8.0), S1])
    for qr in RAIL_Q:                                            # Fahrdrähte
        for s_a, s_b in zip(cs_[:-1], cs_[1:]):
            _bar(wire, M_WIRE, (s_a, qr, float(zs(s_a)) + 5.7), (s_b, qr, float(zs(s_b)) + 5.7), 0.025, 0.025)
    return P, dict(treppen=info, zw=(float(zw(S0)), float(zw(100.0)), float(zw(S1))),
                   ze=(float(ze(S0)), float(ze(100.0)), float(ze(S1))))


def _mesh_dds():
    """Streckmetall-Gitter, grün, mit Alpha (ohne Mipmaps)."""
    S = 64
    yy, xx = np.mgrid[0:S, 0:S]
    d1, d2 = (xx + yy) % 16, (xx - yy) % 16
    on = (d1 < 4) | (d2 < 4)
    rgba = np.zeros((S, S, 4), np.uint8)
    rgba[..., :3] = (38, 104, 70)
    rgba[..., 3] = np.where(on, 255, 0)
    import textures
    return textures.dds_rgba(rgba)


def _pick_dds():
    """Stabgeländer: senkrechte Stäbe im Abstand von 12,5 cm, hellgrün, mit Alpha (ohne Mipmaps)."""
    S = 64
    rgba = np.zeros((S, S, 4), np.uint8)
    rgba[..., :3] = (112, 152, 110)
    rgba[:, (np.arange(S) % 16) < 3, 3] = 255
    import textures
    return textures.dds_rgba(rgba)


def _tex(base, amp, seed, stripes=False):
    import textures
    from PIL import Image
    S = 256
    img = np.empty((S, S, 3), float)
    img[:] = base
    img += textures._noise(S, [(0.8, amp), (6, amp * 0.8), (40, amp * 0.6)], seed)[..., None]
    if stripes:                                                  # Plattenfugen
        for i in range(0, S, 64):
            img[i:i + 2] *= 0.82
            img[:, i:i + 2] *= 0.82
    return textures.dds_bc1(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)))


def materials(k):
    spec = {M_CONC: ((176, 174, 168), 7, 0.03, False), M_PUTZ: ((214, 209, 196), 5, 0.03, False),
            M_GRAN: ((92, 96, 104), 9, 0.12, False), M_SLATE: ((58, 60, 66), 5, 0.2, False),
            M_UNDER: ((104, 106, 104), 6, 0.05, False), M_WALK: ((168, 164, 156), 7, 0.03, True),
            M_BIKE: ((150, 72, 62), 7, 0.03, False), M_CURB: ((150, 150, 148), 9, 0.08, False),
            M_GREEN: ((38, 104, 70), 2, 0.25, False), M_POLE: ((196, 198, 200), 2, 0.3, False),
            M_WIRE: ((40, 40, 42), 1, 0.1, False), M_HEAD: ((70, 73, 76), 2, 0.2, False),
            M_LIGHT: ((250, 238, 214), 1, 0.05, False), M_LGREEN: ((112, 152, 110), 2, 0.2, False),
            M_STEP: ((150, 148, 144), 12, 0.06, False), M_PILZ: ((244, 240, 226), 1, 0.05, False),
            M_FLAG_R: ((198, 54, 50), 3, 0.02, False), M_FLAG_W: ((232, 232, 228), 3, 0.02, False)}
    for i, (name, (col, amp, sp, stripes)) in enumerate(spec.items()):
        k.add_texture(f"{name}.dds", _tex(col, amp, 300 + i, stripes))
        k.add_material(name, "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": sp, "ksSpecularEXP": 25.0,
                                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{name}.dds"})
    k.add_texture(f"{M_MESH}.dds", _mesh_dds())
    k.add_material(M_MESH, "ksPerPixelAT", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.1, "ksSpecularEXP": 20.0,
                                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.5},
                   {"txDiffuse": f"{M_MESH}.dds"}, alpha_tested=True)
    k.add_texture(f"{M_PICK}.dds", _pick_dds())
    k.add_material(M_PICK, "ksPerPixelAT", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.1, "ksSpecularEXP": 20.0,
                                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.5},
                   {"txDiffuse": f"{M_PICK}.dds"}, alpha_tested=True)


UVS = {M_MESH: (0.5, 0.5), M_PICK: (0.5, 0.5), M_WALK: (2.0, 2.0), M_BIKE: (3.0, 3.0), M_CURB: (1.0, 1.0), M_GRAN: (1.5, 1.5),
       M_STEP: (1.2, 1.2)}
NEAR = ("thb_gelaender", "thb_gitter", "thb_staebe", "thb_draht", "thb_masten", "thb_leuchten", "thb_pilzleuchten")
SOLID_VISIBLE = ("1ROAD_thb_gehweg", "1ROAD_thb_rampe", "1WALL_thb_treppenhaus")


def build():
    import build as B
    from config import BUILD
    from kn5 import KN5
    P, info = model()
    k = KN5("theodor_heuss")
    materials(k)
    ntri = 0
    for name, soup in sorted(P.d.items()):
        for mat, parts in soup.d.items():
            t = np.vstack(parts)
            e, n = to_utm(t[:, :, 0], t[:, :, 1])
            w = np.stack([e, n, t[:, :, 2]], 2)
            nrm = np.cross(w[:, 1] - w[:, 0], w[:, 2] - w[:, 0])
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
            flat = np.abs(nrm[:, 2]) > 0.7
            su, sv_ = UVS.get(mat, (4.0, 3.0))
            ls, lq, lz = t[:, :, 0], t[:, :, 1], t[:, :, 2]
            along_s = np.abs(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 1]) > \
                np.abs(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 0])       # Fläche quer zu q -> u entlang s
            u = np.where(flat[:, None], ls / su, np.where(along_s[:, None], ls, lq) / su)
            v = np.where(flat[:, None], lq / sv_, -lz / sv_)
            Pa = B.to_ac(w[:, :, 0].ravel(), w[:, :, 1].ravel(), w[:, :, 2].ravel())
            Pn = np.cross(Pa[1::3] - Pa[0::3], Pa[2::3] - Pa[0::3])
            Pn /= np.maximum(np.linalg.norm(Pn, axis=1, keepdims=True), 1e-9)
            phys = name.startswith(("1ROAD_", "1WALL_"))
            hidden = name in ("1WALL_thb_gelaender", "1WALL_thb_treppe", "1ROAD_thb_treppe", "1WALL_thb_pfeiler")
            k.add_mesh(name if len(soup.d) == 1 else f"{name}_{mat}", Pa, np.arange(len(Pa)).reshape(-1, 3), mat,
                       normals=np.repeat(Pn, 3, axis=0).astype(np.float32),
                       uv=np.column_stack([u.ravel(), v.ravel()]).astype(np.float32),
                       lod_out=LOD_NEAR if name in NEAR else LOD_FAR, renderable=not hidden,
                       cast_shadows=not hidden and name not in ("thb_gitter", "thb_staebe", "thb_draht", "thb_leuchten",
                                                                "thb_pilzleuchten") and
                       not (phys and name not in SOLID_VISIBLE))
            ntri += len(t)
    out = BUILD / "theodor_heuss.kn5"
    k.write(out)
    print(f"{out}: {ntri} Dreiecke, {out.stat().st_size / 1e6:.2f} MB")
    print(info)
    return info


def ext_config():
    return """
[LIGHT_SERIES_...]
ACTIVE = 1
DESCRIPTION = Lichtmasten der Theodor-Heuss-Brücke (theodor_heuss.py)
MATERIALS = thb_light
OFFSET = 0, -0.05, 0
CLUSTER_THRESHOLD = 2
DIRECTION = 0, -1, 0
SPOT = 150
SPOT_SHARPNESS = 0.35
RANGE = 24
RANGE_GRADIENT_OFFSET = 0.2
FADE_AT = 280
FADE_SMOOTH = 40
COLOR = 1, 0.84, 0.64, 9
COLOR_OFF = 0
CONDITION = NIGHT_SMOOTH

[MATERIAL_ADJUSTMENT_...]
ACTIVE = 1
DESCRIPTION = Leuchten der Theodor-Heuss-Brücke nachts
MATERIALS = thb_light
KEY_0 = ksEmissive
VALUE_0 = 255, 222, 180, 0.06
VALUE_0_OFF = 0, 0, 0
CONDITION = NIGHT_SMOOTH

[LIGHT_SERIES_...]
ACTIVE = 1
DESCRIPTION = Pilzleuchten in den Kanzeln der Theodor-Heuss-Brücke
MATERIALS = thb_pilz
OFFSET = 0, -0.05, 0
CLUSTER_THRESHOLD = 1
DIRECTION = 0, -1, 0
SPOT = 170
SPOT_SHARPNESS = 0.3
RANGE = 9
RANGE_GRADIENT_OFFSET = 0.2
FADE_AT = 160
FADE_SMOOTH = 30
COLOR = 1, 0.88, 0.7, 4
COLOR_OFF = 0
CONDITION = NIGHT_SMOOTH

[MATERIAL_ADJUSTMENT_...]
ACTIVE = 1
DESCRIPTION = Pilzleuchten der Theodor-Heuss-Brücke nachts
MATERIALS = thb_pilz
KEY_0 = ksEmissive
VALUE_0 = 255, 230, 190, 0.05
VALUE_0_OFF = 0, 0, 0
CONDITION = NIGHT_SMOOTH
"""


if __name__ == "__main__":
    import theodor_heuss as TH           # dieselbe Modulinstanz, die build.py einbindet
    TH.build()
