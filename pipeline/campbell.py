"""Campbell Barracks Heidelberg-Südstadt als eigenes Modell (campbell.kn5).

Torhaus mit offener Durchfahrt und Uhrturm, Mannschaftsbauten am Paradeplatz, Klinker-Stallungen am
Marlene-Dietrich-Platz. Lage, Umriss, Trauf- und Firsthöhen aus LoD2, Dachfarben und Gauben nach dem Luftbild,
Gliederung nach Fotos auf Wikimedia Commons (nur angesehen, nicht als Textur verwendet).
Fensterzahlen, Uhrturmhöhe und Hallenfassade sind geschätzt. Bewusst ohne Figuren, Reliefs, Schrift und Hausnummern.

Örtliche Achsen aller Bauten: o = quer (Ost), n = längs (Nord), Azimut -3,98°; Höhen in NHN.
"""
import sys
import zlib
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
PIPE = Path(__file__).resolve().parent
if PIPE.exists() and str(PIPE) not in sys.path:
    sys.path.insert(0, str(PIPE))

AZ = np.radians(-3.98)
D = np.array([np.sin(AZ), np.cos(AZ)])          # Nord
V = np.array([D[1], -D[0]])                      # Ost
ROSA, WEISS = "cb_putz_rosa", "cb_putz_weiss"
ALT, NEU = "cb_schiefer_alt", "cb_schiefer_neu"
STEIN, KLINKER = "cb_sandstein", "cb_klinker"

# LoD2-Körper, die das Modell ersetzt: Kachel, Mitte (lod2.parse centers)
LOD2 = {(476, 5470): [(477026.2, 5470589.9), (476849.3, 5470484.4), (476859.6, 5470558.5), (476877.5, 5470393.6)],
        (477, 5470): [(477171.2, 5470501.4), (477117.1, 5470589.2), (477195.4, 5470628.4), (477023.2, 5470404.7),
                      (477078.1, 5470372.6), (477130.0, 5470412.4), (477213.1, 5470382.9)]}

# Mannschaftsbauten: Mitte (UTM), o0, o1, n0, n1, Fuß, Traufe, First, Walmtiefe, Geschosse, runder Erker (n-Seite, o, r, Höhe),
# Treppenachsen an der Ostseite (n), Putz, Dach
BAUTEN = {
    "west": dict(c=(477035.94, 5470602.22), o=(-35.15, -18.35), n=(-34.05, 32.6), fuss=109.4, ze=122.15, zr=128.6, h=5.6, g=3,
                 erker=(-1, -26.6, 1.75, 120.6), treppen=(15.5, -16.9), putz=WEISS, dach=NEU, aufzug=22.0),
    "mitte": dict(c=(477035.94, 5470602.22), o=(18.5, 35.25), n=(-33.9, 32.7), fuss=109.4, ze=122.2, zr=128.8, h=5.4, g=3,
                  erker=None, treppen=(15.5, -16.9), putz=WEISS, dach=NEU),
    "nordost": dict(c=(477116.43, 5470605.29), o=(-8.4, 8.4), n=(-31.2, 29.5), fuss=110.2, ze=122.5, zr=129.1, h=5.4, g=3,
                    erker=(-1, 0.1, 1.75, 120.7), treppen=(14.0, -15.6), putz=ROSA, dach=ALT),
    "suedwest": dict(c=(477024.85, 5470383.80), o=(-8.4, 8.5), n=(-32.5, 34.2), fuss=109.3, ze=122.15, zr=128.5, h=5.5, g=3,
                     erker=(1, 0.0, 1.75, 120.5), treppen=(17.0, -15.4), putz=WEISS, dach=NEU, aufzug=17.0, balkon=True),
    "suedmitte": dict(c=(477078.14, 5470390.53), o=(-8.35, 8.45), n=(-29.4, 31.35), fuss=109.4, ze=122.1, zr=128.6, h=5.4, g=3,
                      erker=None, treppen=(15.6, -13.8), putz=ROSA, dach=ALT),
    "suedost": dict(c=(477131.66, 5470394.50), o=(-8.35, 8.45), n=(-29.5, 31.25), fuss=109.5, ze=122.3, zr=128.7, h=5.4, g=3,
                    erker=(1, 0.0, 1.75, 120.7), treppen=(15.5, -13.9), putz=WEISS, dach=NEU),
    "strasse_nord": dict(c=(477195.41, 5470628.46), o=(-8.05, 8.05), n=(-25.55, 25.55), fuss=110.15, ze=119.6, zr=125.8, h=5.1, g=2,
                         erker=None, treppen=(0.0,), putz=WEISS, dach=NEU),
    "strasse_sued": dict(c=(477213.10, 5470382.92), o=(-8.05, 8.05), n=(-25.5, 25.5), fuss=110.0, ze=119.5, zr=125.7, h=5.1, g=2,
                         erker=None, treppen=(0.0,), putz=WEISS, dach=NEU),
}
TOR = dict(c=(477178.94, 5470502.90), o=(-8.25, 8.5), n=(-62.8, 64.7), fuss=109.75, ze=122.4, zr=128.9, h=5.45,
           gate=0.95, achse=2.885, boden=109.93, sturz=114.25)
STALL = {
    "stall_nord": dict(id=(476859.6, 5470558.5), c=(476871.64, 5470575.20), fuss=108.9, ze=114.3,
                       ring=[(-35.2, 13.8), (-35.2, -39.5), (-23.7, -39.5), (-23.7, 2.4), (60.8, 2.4), (60.8, 13.8)]),
    "stall_sued": dict(id=(476877.5, 5470393.6), c=(476888.19, 5470385.52), fuss=108.3, ze=114.4,
                       ring=[(-38.1, 28.5), (-38.1, -10.05), (56.7, -10.05), (56.7, 1.4), (-26.65, 1.4), (-26.65, 28.5)]),
}
# Dachaufbauten nach dem Luftbild: Kante des Rings -> (große Quergiebel, kleine Zwerchhäuser, Gauben), Lage auf o bzw. n
STALL_DACH = {
    "stall_nord": {0: ([], [], [10, 5.5, 1, -4, -8.5, -13, -18, -22.5, -27.5, -32]), 2: ([], [-17.5], [-3, -8, -12.5, -22.5, -27, -31.7]),
                   3: ([-5, 41], [-19.5, 17.5], [-14, 4, 8.7, 13.3, 23, 27.6, 32.6, 49, 53.7]), 4: ([], [], [8.1]),
                   5: ([-5, 41], [], [-27, -23, -17.8, -13.2, 4, 8.7, 13.5, 18.3, 23, 27.5, 32.6, 49, 53.7])},
    "stall_sued": {0: ([], [], [22, 17, 12.5, 7.5, 3, -1.5]), 1: ([-7.2, 38.3], [], [-31, -26, -21.2, -16.4, 0.5, 5.2, 10, 14.8, 19.5, 24.4, 29.3, 46.6, 50]),
                   2: ([], [], [-4.3]), 3: ([-7.2, 38.3], [-20, 16], [-15.8, 0.7, 5.3, 10, 20, 24.7, 29.5, 47, 51]), 4: ([], [22.5], [17.5, 12.5, 8])},
}
HALLE = dict(id=(476849.3, 5470484.4), c=(476846.45, 5470471.98), fuss=108.2)
# Paradeplatz: niedrige Sandsteinmauer und vier Fahnenmasten (Lage aus dem Luftbild), ohne Schrift und Fahnen
MAUER = ((477137.4, 5470511.0), (477138.4, 5470491.5))
MASTEN = [(477124.4, 5470522.4), (477125.3, 5470507.4), (477125.8, 5470492.8), (477126.6, 5470477.8)]


def lod2_mask(ke, kn, c):
    """LoD2-Gebäude, die dieses Modell ersetzt. Der moderne Verbindungsbau zwischen „west“ und „mitte“ gehört im LoD2 zum
    selben Körper (477026,2/5470589,9) und muss beim Einbau erhalten bleiben – siehe verbinder()."""
    m = np.zeros(len(c), bool)
    for e, n in LOD2.get((ke, kn), []):
        m |= (np.abs(c[:, 0] - e) < 1.0) & (np.abs(c[:, 1] - n) < 1.0)
    return m


def verbinder(t):
    """True für LoD2-Dreiecke (n,3,3 UTM) des modernen Verbindungsbaus zwischen den beiden Flügeln."""
    c = np.array(BAUTEN["west"]["c"])
    q = t[:, :, :2] - c
    o, n = q @ V, q @ D
    innen = (np.abs(o.mean(1)) < 18.05) & (n.mean(1) > -11.7) & (n.mean(1) < 10.4)
    seite = (o.max(1) - o.min(1) < 0.4) & (np.abs(np.abs(o.mean(1)) - 18.4) < 0.45) & (n.min(1) > -11.8) & (n.max(1) < 10.5) & (t[:, :, 2].max(1) > 123.0)
    return innen | seite


# ---------------------------------------------------------------- Netz
class Modell:
    def __init__(self):
        self.teile = {}
        self.c = np.zeros(2)
        self.gr = ""

    def ort(self, gruppe, c):
        self.gr, self.c = gruppe, np.asarray(c, float)

    def _leg(self, mat, p, uv, nrm, t, netz=None):
        P, N, U, T, z = self.teile.setdefault((netz or self.gr, mat), ([], [], [], [], [0]))
        p, nrm = np.asarray(p, float), np.asarray(nrm, float)
        P.append(np.column_stack([self.c + p[:, :1] * V + p[:, 1:2] * D, p[:, 2]]))
        N.append(np.column_stack([nrm[:, :1] * V + nrm[:, 1:2] * D, nrm[:, 2]]))
        U.append(np.asarray(uv, float))
        T.append(np.asarray(t) + z[0])
        z[0] += len(p)

    def quad(self, mat, p, uv, aus, nrm=None, netz=None):
        """Viereck oder Dreieck, Vorderseite zeigt nach `aus`; eigene Eckpunkte, ebene Normale (oder nrm je Ecke)."""
        p, uv = np.asarray(p, float), np.asarray(uv, float)
        k = len(p)
        q = np.cross(p[1] - p[0], p[2] - p[0]) if k == 3 else np.cross(p[2] - p[0], p[3] - p[1])
        l = np.linalg.norm(q)
        if l < 5e-4:
            return
        t = np.array([[0, 1, 2]] if k == 3 else [[0, 1, 2], [0, 2, 3]])
        if q @ np.asarray(aus, float) < 0:
            q, t = -q, t[:, ::-1]
        self._leg(mat, p, uv, np.tile(q / l, (k, 1)) if nrm is None else nrm, t, netz)

    def tafel(self, mat, p0, p1, z0, z1, kachel=4.0, uv=None, netz=None):
        """Senkrechte Fläche p0->p1, Außenseite rechts der Laufrichtung. Textur in Metern (kachel) oder uv=(u0,u1,v0,v1)."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = p1 - p0
        L = np.hypot(*d)
        if L < 1e-4 or z1 - z0 < 1e-4:
            return
        d = d / L
        if uv is None:
            a, b = p0 @ d / kachel, p1 @ d / kachel
            s = np.floor(a)
            u0, u1, v0, v1 = a - s, b - s, -(z0 - 100) / kachel, -(z1 - 100) / kachel
        else:
            u0, u1, v0, v1 = uv
        self.quad(mat, [[*p0, z0], [*p1, z0], [*p1, z1], [*p0, z1]], [[u0, v0], [u1, v0], [u1, v1], [u0, v1]], [d[1], -d[0], 0], netz=netz)

    def flach(self, mat, o0, o1, n0, n1, z, auf=1, kachel=4.0, netz=None):
        p = [[o0, n0, z], [o1, n0, z], [o1, n1, z], [o0, n1, z]]
        self.quad(mat, p, [[q[0] / kachel, -q[1] / kachel] for q in p], [0, 0, auf], netz=netz)

    def kasten(self, mat, o0, o1, n0, n1, z0, z1, seiten="ownst", kachel=4.0, netz=None):
        """Quader; seiten: o(st) w(est) n(ord) s(üd) t(op) b(oden)."""
        if "s" in seiten:
            self.tafel(mat, (o0, n0), (o1, n0), z0, z1, kachel, netz=netz)
        if "o" in seiten:
            self.tafel(mat, (o1, n0), (o1, n1), z0, z1, kachel, netz=netz)
        if "n" in seiten:
            self.tafel(mat, (o1, n1), (o0, n1), z0, z1, kachel, netz=netz)
        if "w" in seiten:
            self.tafel(mat, (o0, n1), (o0, n0), z0, z1, kachel, netz=netz)
        if "t" in seiten:
            self.flach(mat, o0, o1, n0, n1, z1, 1, kachel, netz=netz)
        if "b" in seiten:
            self.flach(mat, o0, o1, n0, n1, z0, -1, kachel, netz=netz)

    # ------------------------------------------------------------ Fassade
    def fassade(self, mat, p0, p1, z0, z1, oeff, gew=STEIN, rand=0.2, tief=0.17, kachel=4.0):
        """Wand mit echten Öffnungen. oeff: (u0, u1, za, zb, art) mit u in m ab p0; art 0..3 Fenster, "tuer", "breit", "loch"."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = float(np.hypot(*(p1 - p0)))
        d = (p1 - p0) / L
        w = np.array([d[1], -d[0]])
        P = lambda u, t=0.0: p0 + d * u + w * t
        zc = np.unique(np.round([z0, z1] + [z for o in oeff for z in o[2:4]], 4))
        for a, b in zip(zc[:-1], zc[1:]):
            u = 0.0
            for o in sorted(o for o in oeff if o[2] <= a + 1e-3 and o[3] >= b - 1e-3):
                self.tafel(mat, P(u), P(o[0]), a, b, kachel)
                u = o[1]
            self.tafel(mat, P(u), P(L), a, b, kachel)
        for ua, ub, za, zb, art in oeff:
            if art == "loch":
                continue
            self.oeffnung(P, ua, ub, za, zb, art, gew, rand, tief)

    def oeffnung(self, P, ua, ub, za, zb, art, gew=STEIN, rand=0.2, tief=0.17, vor=0.04):
        """Gewände, Leibung, Sohlbank und Fenster- bzw. Türblatt; tief < 0: aufgesetzt statt eingelassen."""
        t = -tief
        w = np.append(P(0, 1) - P(0, 0), 0)
        d = np.append(P(1, 0) - P(0, 0), 0)
        k = 4.0
        if art == "tuer":
            mat, uv = "cb_tuer", (0, 1, 1, 0)
        elif art == "breit":
            mat, uv = "cb_fenster_breit", (0, 1, 1, 0)
        elif art == "glas":
            mat, uv = "cb_glas", (0, round((ub - ua) / 1.5), round((zb - za) / 3.0) or 1, 0)
        else:
            mat, uv = "cb_fenster", (art / 4, (art + 1) / 4, 1, 0)
        # rund ein Sechstel der Fenster trägt die Materialien von fensterlicht.py: ext_config schaltet sie nachts ein
        if mat in ("cb_fenster", "cb_fenster_breit"):
            e = self.c + P(ua)[0] * V + P(ua)[1] * D
            z = zlib.crc32(b"%d %d %d" % (round(e[0] * 4), round(e[1] * 4), round(za * 4))) % 100
            if z < 17:
                mat = "fl_b" if mat == "cb_fenster_breit" else "fl_a" if z % 3 else "fl_c"
        self.tafel(mat, P(ua, t), P(ub, t), za, zb, uv=uv)
        if tief > 0:
            def leib(a, b, aus):
                self.quad(gew, [[*P(a[0], 0), a[1]], [*P(b[0], 0), b[1]], [*P(b[0], t), b[1]], [*P(a[0], t), a[1]]],
                          [[0, 0], [np.hypot(a[0] - b[0], a[1] - b[1]) / k, 0], [np.hypot(a[0] - b[0], a[1] - b[1]) / k, tief / k], [0, tief / k]], aus)
            leib((ua, za), (ua, zb), d)
            leib((ub, za), (ub, zb), -d)
            leib((ua, za), (ub, za), [0, 0, 1])
            leib((ua, zb), (ub, zb), [0, 0, -1])
        if rand:
            r = rand
            self.tafel(gew, P(ua - r, vor), P(ua, vor), za - (0 if art == "tuer" else r), zb + r)
            self.tafel(gew, P(ub, vor), P(ub + r, vor), za - (0 if art == "tuer" else r), zb + r)
            self.tafel(gew, P(ua, vor), P(ub, vor), zb, zb + r)
            if art != "tuer":
                self.tafel(gew, P(ua, vor), P(ub, vor), za - r, za)
                s0, s1 = ua - r, ub + r                              # Sohlbank
                self.tafel(gew, P(s0, 0.11), P(s1, 0.11), za - 0.1, za)
                self.quad(gew, [[*P(s0, 0.11), za], [*P(s1, 0.11), za], [*P(s1, t), za], [*P(s0, t), za]],
                          [[0, 0], [(s1 - s0) / k, 0], [(s1 - s0) / k, .07], [0, .07]], [0, 0, 1])

    # ------------------------------------------------------------ Dach und Zubehör
    def walmdach(self, mat, o0, o1, n0, n1, ze, zr, h, ue=0.55):
        om, b = (o0 + o1) / 2, (o1 - o0) / 2
        s, sh = (zr - ze) / b, (zr - ze) / h
        uh = ue * s / sh
        zt = ze - ue * s
        A, B, C, E = (o0 - ue, n0 - uh), (o1 + ue, n0 - uh), (o1 + ue, n1 + uh), (o0 - ue, n1 + uh)
        F0, F1 = (om, n0 + h), (om, n1 - h)
        ls, lh = np.hypot(b + ue, zr - zt), np.hypot(h + uh, zr - zt)
        ku, kv = 2.0, 1.4
        self.quad(mat, [[*B, zt], [*C, zt], [*F1, zr], [*F0, zr]], [[B[1] / ku, 0], [C[1] / ku, 0], [F1[1] / ku, -ls / kv], [F0[1] / ku, -ls / kv]], [1, 0, 1])
        self.quad(mat, [[*E, zt], [*A, zt], [*F0, zr], [*F1, zr]], [[E[1] / ku, 0], [A[1] / ku, 0], [F0[1] / ku, -ls / kv], [F1[1] / ku, -ls / kv]], [-1, 0, 1])
        self.quad(mat, [[*A, zt], [*B, zt], [*F0, zr]], [[A[0] / ku, 0], [B[0] / ku, 0], [om / ku, -lh / kv]], [0, -1, 1])
        self.quad(mat, [[*C, zt], [*E, zt], [*F1, zr]], [[C[0] / ku, 0], [E[0] / ku, 0], [om / ku, -lh / kv]], [0, 1, 1])
        a0, a1, b0, b1 = o0 - ue, o1 + ue, n0 - uh, n1 + uh
        self.kasten("cb_metall", a0 - 0.06, a1 + 0.06, b0 - 0.06, b1 + 0.06, zt - 0.2, zt + 0.02, "owns")     # Rinne
        for q in ((a0, o0, b0, b1), (o1, a1, b0, b1), (o0, o1, b0, n0), (o0, o1, n1, b1)):                  # Untersicht
            self.flach(STEIN, *q, zt - 0.05, -1)
        self.kasten("cb_metall", om - 0.12, om + 0.12, F0[1], F1[1], zr - 0.08, zr + 0.06, "owt")              # Firstblech
        return s, sh

    def gesims(self, o0, o1, n0, n1, z, mat=STEIN):
        for v, a, b in ((0.12, z - 0.62, z - 0.4), (0.26, z - 0.4, z)):
            self.kasten(mat, o0 - v, o1 + v, n0 - v, n1 + v, a, b, "owns")
            for q in ((o0 - v, o0, n0 - v, n1 + v), (o1, o1 + v, n0 - v, n1 + v), (o0, o1, n0 - v, n0), (o0, o1, n1, n1 + v)):
                self.flach(mat, *q, a, -1)

    def gaube(self, mat, kante, laengs, ze, s, r, b=1.15, hg=1.05, a=1.3, art="schlepp", fenster=2):
        """Dachgaube. r = (ro, rn) zeigt nach außen; kante = Lage der Wandflucht in Richtung r, laengs = Lage entlang der Traufe."""
        r = np.array(r, float)
        q = np.array([-r[1], r[0]])                                  # entlang der Traufe
        P = lambda tief, u, z: [*(r * (kante - tief) + q * (laengs + u)), z]
        zf = ze + s * a
        zo = zf + hg
        aus, h2 = [*r, 0], b / 2
        v = fenster / 4
        self.quad("cb_metall", [P(a, -h2, zf - .1), P(a, h2, zf - .1), P(a, h2, zo), P(a, -h2, zo)], np.zeros((4, 2)), aus)
        g, m = h2 - 0.14, 0.12
        self.quad("cb_fenster", [P(a - .03, -g, zf + m), P(a - .03, g, zf + m), P(a - .03, g, zo - m), P(a - .03, -g, zo - m)],
                  [[v, 1], [v + .25, 1], [v + .25, .3], [v, .3]], aus)
        if art == "giebel":
            hz = 0.55
            tf, tr = (hg) / s, (hg + hz) / s
            self.quad("cb_metall", [P(a, -h2, zo), P(a, h2, zo), P(a, 0, zo + hz)], np.zeros((3, 2)), aus)
            for u in (-1, 1):
                self.quad(mat, [P(a - .2, u * (h2 + .15), zo - .12), P(a - .2, 0, zo + hz + .02), P(a + tr, 0, zo + hz + .02), P(a + tf, u * (h2 + .15), zo - .12)],
                          [[0, 0], [0, -.5], [1.5, -.5], [1, 0]], [*(q * u), 1])
                self.quad(mat, [P(a, u * h2, zf), P(a, u * h2, zo), P(a + tf, u * h2, zo)], [[0, 0], [0, -.7], [.7, -.7]], [*(q * u), 0])
        else:
            sg = 0.22
            tb = hg / (s - sg)
            zb = zo + sg * tb
            self.quad(mat, [P(a - .22, -h2 - .1, zo + .03 - sg * .22), P(a - .22, h2 + .1, zo + .03 - sg * .22), P(a + tb, h2 + .1, zb + .03), P(a + tb, -h2 - .1, zb + .03)],
                      [[0, 0], [b / 2, 0], [b / 2, -tb / 1.4], [0, -tb / 1.4]], [*(r * .2), 1])
            self.quad("cb_metall", [P(a - .22, -h2 - .1, zo - .08), P(a - .22, h2 + .1, zo - .08), P(a - .22, h2 + .1, zo - .01), P(a - .22, -h2 - .1, zo - .01)], np.zeros((4, 2)), aus)
            for u in (-1, 1):
                self.quad(mat, [P(a, u * h2, zf), P(a, u * h2, zo), P(a + tb, u * h2, zb)], [[0, 0], [0, -.7], [tb / 2, -.8]], [*(q * u), 0])

    def kamin(self, o, n, z0, z1, a=0.55, b=0.9, mat="cb_metall"):
        self.kasten(mat, o - a, o + a, n - b, n + b, z0, z1, "owns")
        self.kasten("cb_beton", o - a - .08, o + a + .08, n - b - .08, n + b + .08, z1, z1 + .14, "ownstb")

    def rundbau(self, om, nm, r, richt, z0, z1, mat=STEIN, seg=12, tuer=True, reihen=(), spalten=(2, 5.5, 9), b=0.0):
        """Halbrunder Treppenturm vor einer Wand; richt = Winkel der Mitte (0 = Ost, 90 = Nord)."""
        w = np.radians(richt - 90 + np.arange(seg + 1) * 180 / seg)
        c, s = np.cos(w), np.sin(w)
        bog = r * np.pi / seg
        for i in range(seg):
            j = i + 1
            nn = [[c[i], s[i], 0], [c[j], s[j], 0], [c[j], s[j], 0], [c[i], s[i], 0]]
            for a, e, m, v in ((z0, z1, mat, 0.0), (z0, z0 + 1.75, mat, 0.08), (z1 - .45, z1, mat, .12)):
                self.quad(m, [[om + (r + v) * c[i], nm + (r + v) * s[i], a], [om + (r + v) * c[j], nm + (r + v) * s[j], a], [om + (r + v) * c[j], nm + (r + v) * s[j], e], [om + (r + v) * c[i], nm + (r + v) * s[i], e]],
                          [[i * bog / 4, -(a - 100) / 4], [j * bog / 4, -(a - 100) / 4], [j * bog / 4, -(e - 100) / 4], [i * bog / 4, -(e - 100) / 4]], [c[i] + c[j], s[i] + s[j], 0], nn)
            ra, hk = r + 0.42, 0.75                                     # Dachscheibe und flacher Kegel
            self.quad("cb_metall", [[om + ra * c[i], nm + ra * s[i], z1], [om + ra * c[j], nm + ra * s[j], z1], [om + ra * c[j], nm + ra * s[j], z1 + .2], [om + ra * c[i], nm + ra * s[i], z1 + .2]],
                      np.zeros((4, 2)), [c[i] + c[j], s[i] + s[j], 0], nn)
            self.quad(STEIN, [[om, nm, z1], [om + ra * c[i], nm + ra * s[i], z1], [om + ra * c[j], nm + ra * s[j], z1]], np.zeros((3, 2)), [0, 0, -1])
            self.quad("cb_metall", [[om + ra * c[i], nm + ra * s[i], z1 + .2], [om + ra * c[j], nm + ra * s[j], z1 + .2], [om, nm, z1 + .2 + hk]], np.zeros((3, 2)), [c[i] + c[j], s[i] + s[j], 2])
        # schmale Fenster auf der Rundung (aufgesetzt, mit Sandsteinrahmen)
        for za, zb in reihen:
            for k in spalten:
                a = np.radians(richt - 90 + (k + 0.5) * 180 / seg)
                rr = r * np.cos(np.pi / seg / 2) + 0.03
                m0 = np.array([om + rr * np.cos(a), nm + rr * np.sin(a)])
                t = np.array([-np.sin(a), np.cos(a)])
                hb = min(0.42, bog * 0.8)
                P = lambda u, v=0.0: m0 + t * u + np.array([np.cos(a), np.sin(a)]) * v
                self.tafel("cb_fenster", P(-hb), P(hb), za, zb, uv=(.25, .5, 1, 0))
                for u in (-hb - .12, hb):
                    self.tafel(STEIN, P(u, .05), P(u + .12, .05), za - .12, zb + .12)
                self.tafel(STEIN, P(-hb, .05), P(hb, .05), zb, zb + .12)
                self.tafel(STEIN, P(-hb, .07), P(hb, .07), za - .14, za)
        if tuer:
            a = np.radians(richt)
            x, t = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            m0 = np.array([om, nm]) + x * (r + 0.16)
            P = lambda u, v=0.0: m0 + t * u + x * v
            self.tafel("cb_tuer", P(-.75), P(.75), z0, z0 + 3.0, uv=(0, 1, 1, 0))
            for u0, u1, za, zb in ((-1.15, -.75, z0, z0 + 3.4), (.75, 1.15, z0, z0 + 3.4), (-.75, .75, z0 + 3.0, z0 + 3.4)):
                self.tafel(STEIN, P(u0, .14), P(u1, .14), za, zb)
            for u, sgn in ((-1.15, -1), (1.15, 1)):
                e = [[*P(u, .14), z0], [*P(u, -.6), z0], [*P(u, -.6), z0 + 3.4], [*P(u, .14), z0 + 3.4]]
                self.quad(STEIN, e, [[0, 0], [.18, 0], [.18, -.85], [0, -.85]], [*(t * sgn), 0])
            self.quad(STEIN, [[*P(-1.15, .14), z0 + 3.4], [*P(1.15, .14), z0 + 3.4], [*P(1.15, -.6), z0 + 3.4], [*P(-1.15, -.6), z0 + 3.4]], [[0, 0], [.6, 0], [.6, .2], [0, .2]], [0, 0, 1])

    # ------------------------------------------------------------ Kollision
    def sperre(self, punkte, z0, z1, zu=True):
        p = [np.asarray(q, float) for q in punkte]
        for a, b in zip(p, p[1:] + ([p[0]] if zu else [])):
            self.tafel("cb_kollision", a, b, z0, z1, netz="1WALL_campbell")


def achsen(a, b, n, breite=1.25):
    """n gleichmäßig verteilte Fenster zwischen a und b (Mitten im Achsraster)."""
    t = (b - a) / n
    return [(a + t * (i + .5) - breite / 2, a + t * (i + .5) + breite / 2) for i in range(n)]


def _art(*k):
    return [0, 1, 2, 0, 3, 1, 0, 2, 0, 1, 0][hash(tuple(int(round(x * 7)) for x in k)) % 11]


def reihen(fuss, ze, g):
    """Fensterhöhen je Geschoss."""
    gh = (ze - 0.75 - (fuss + 1.25)) / g
    return [(fuss + 1.25 + i * gh + 0.95, fuss + 1.25 + i * gh + 0.95 + min(1.75, gh - 1.45)) for i in range(g)]


def sockel_ecken(m, o0, o1, n0, n1, z0, zs, ze, luecke=None):
    """Sandsteinsockel (vorgesetzt) und Eckquader."""
    v = 0.07
    for p0, p1 in (((o0 - v, n0 - v), (o1 + v, n0 - v)), ((o1 + v, n1 + v), (o0 - v, n1 + v))):
        m.tafel(STEIN, p0, p1, z0, zs)
    for x, sgn in ((o1 + v, 1), (o0 - v, -1)):
        st = [(n0 - v, n1 + v)] if not luecke else [(n0 - v, luecke[0]), (luecke[1], n1 + v)]
        for a, b in st:
            m.tafel(STEIN, (x, a) if sgn > 0 else (x, b), (x, b) if sgn > 0 else (x, a), z0, zs)
    st = [(n0 - v, n1 + v)] if not luecke else [(n0 - v, luecke[0]), (luecke[1], n1 + v)]
    for a, b in st:
        m.flach(STEIN, o0 - v, o0, a, b, zs)
        m.flach(STEIN, o1, o1 + v, a, b, zs)
    m.flach(STEIN, o0, o1, n0 - v, n0, zs)
    m.flach(STEIN, o0, o1, n1, n1 + v, zs)
    e, w = 0.05, 1.05
    for o, so in ((o0, -1), (o1, 1)):
        for n, sn in ((n0, -1), (n1, 1)):
            a, b = sorted((o + so * e, o - so * w))
            c, d = sorted((n + sn * e, n - sn * w))
            m.kasten(STEIN, a, b, c, d, zs, ze - .3, ("o" if so > 0 else "w") + ("n" if sn > 0 else "s"))


def kellerfenster(m, wand, us, z0):
    P = wand
    for a, b in us:
        x = (a + b) / 2
        m.tafel("cb_dunkel", P(x - .42, .085), P(x + .42, .085), z0 + .45, z0 + .85, uv=(0, 1, 1, 0))


def kaserne(m, name, b):
    m.ort("cb_" + name, b["c"])
    (o0, o1), (n0, n1), f, ze, g = b["o"], b["n"], b["fuss"], b["ze"], b["g"]
    z0, zs = f - 0.6, f + 1.25
    rh = reihen(f, ze, g)
    om, putz = (o0 + o1) / 2, b["putz"]
    TB, TV = 3.1, 0.32                                                  # Treppenachse: Breite, Vorsprung
    # Längsseite Ost mit Treppenachsen
    tr = sorted(b["treppen"])
    felder, a = [], n0 + .9
    for t in tr:
        felder.append((a, t - TB / 2 - .2))
        a = t + TB / 2 + .2
    felder.append((a, n1 - .9))
    ost = [x for a, e in felder for x in achsen(a, e, max(1, round((e - a) / 3.0)))]
    oe = [(u0 - n0, u1 - n0, za, zb, _art(om, u0, za)) for za, zb in rh for u0, u1 in ost]
    loch = [(t - TB / 2 - n0, t + TB / 2 - n0, z0, ze, "loch") for t in tr]
    m.fassade(putz, (o1, n0), (o1, n1), z0, ze, oe + loch)
    west = achsen(n0 + .9, n1 - .9, round((n1 - n0 - 1.8) / 3.0))
    m.fassade(putz, (o0, n1), (o0, n0), z0, ze, [(n1 - u1, n1 - u0, za, zb, _art(o0, u0, za)) for za, zb in rh for u0, u1 in west])
    for t in tr:
        x = o1 + TV
        p0, p1 = (x, t - TB / 2), (x, t + TB / 2)
        zt = z0 + .6
        tueren = [(TB / 2 - .8, TB / 2 + .8, zt, zt + 2.6, "tuer")]
        obere = [(TB / 2 - .55, TB / 2 + .55, rh[i][0] - 1.15, rh[i][0] + .95, 1) for i in range(1, g)]
        m.fassade(STEIN, p0, p1, z0, ze - .05, tueren + obere, rand=.22, tief=.28)
        m.tafel(STEIN, (o1, t - TB / 2), p0, z0, ze)
        m.tafel(STEIN, p1, (o1, t + TB / 2), z0, ze)
        for u in (-1, 1):
            m.kasten(STEIN, x, x + .1, t + u * (TB / 2 - .16) - .16, t + u * (TB / 2 - .16) + .16, z0, ze - .4, "ownst")
        m.kasten("cb_beton", x, x + 1.3, t - 1.2, t + 1.2, z0, zt, "onst")
    # Stirnseiten
    er = b["erker"]
    for sgn, n in ((-1, n0), (1, n1)):
        P0, P1 = ((o0, n), (o1, n)) if sgn < 0 else ((o1, n), (o0, n))
        B = o1 - o0
        if er and er[0] == sgn:
            q = [x for x in achsen(.9, B - .9, 6) if abs((x[0] + x[1]) / 2 - B / 2) > er[2] + .75]
        else:
            q = achsen(.9, B - .9, 5)
        m.fassade(putz, P0, P1, z0, ze, [(u0, u1, za, zb, _art(n, u0, za)) for za, zb in rh for u0, u1 in q])
        if er and er[0] == sgn:
            m.rundbau(er[1], n, er[2], 90 * sgn, z0 + .6, er[3], reihen=[(z - .1, e) for z, e in rh[1:]], spalten=(3, 5.5, 8))
        else:
            d = np.array([-sgn, 0.0]) if sgn > 0 else np.array([1.0, 0.0])
            kellerfenster(m, lambda u, v=0., P0=P0, d=d, sgn=sgn: np.array(P0) + d * u + np.array([0, sgn]) * v, q, f)
    kellerfenster(m, lambda u, v=0.: np.array([o1 + v, u]), ost, f)
    kellerfenster(m, lambda u, v=0.: np.array([o0 - v, -u]), [(-u1, -u0) for u0, u1 in west], f)
    sockel_ecken(m, o0, o1, n0, n1, z0, zs, ze)
    m.gesims(o0, o1, n0, n1, ze - .35)
    s, sh = m.walmdach(b["dach"], o0, o1, n0, n1, ze, b["zr"], b["h"])
    hb = (o1 - o0) / 2
    gn = [n for n in np.linspace(n0 + 4.6, n1 - 4.6, round((n1 - n0 - 9.2) / 3.1) + 1)]
    for i, n in enumerate(gn):
        if b["dach"] == ALT and i % 5 == 4:
            continue
        if b.get("aufzug") is None or abs(n - b["aufzug"]) > 3.2:
            m.gaube(b["dach"], o1, n, ze, s, (1, 0), fenster=_art(n, 1))
        m.gaube(b["dach"], -o0, -n, ze, s, (-1, 0), fenster=_art(n, 2))
    for u in (-2.6, 0, 2.6):
        for sgn, n in ((-1, n0), (1, n1)):
            if er and er[0] == sgn and u == 0:
                continue
            m.gaube(b["dach"], sgn * n, -sgn * (om + u), ze, sh, (0, sgn), b=1.0, hg=.95, a=1.0, fenster=0)
    if b.get("aufzug") is not None:
        a = b["aufzug"]
        m.kasten(WEISS, om - 2.4, om + 2.4, a - 2.6, a + 2.6, b["zr"] - 3.8, b["zr"] + .9, "owns")
        m.kasten("cb_metall", om - 2.5, om + 2.5, a - 2.7, a + 2.7, b["zr"] + .9, b["zr"] + 1.05, "ownstb")
    for i, n in enumerate(np.linspace(n0 + 12, n1 - 12, 4)):
        if b.get("aufzug") is None or abs(n - b["aufzug"]) > 4.5:
            m.kamin(om + (1.6 if i % 2 else -1.6), n, b["zr"] - 2.4, b["zr"] + 1.0)
    if b.get("balkon"):                                                 # Stahlbalkone nach dem Umbau (Foto 2022)
        for mitte in (-17.0, 1.0, 19.0):
            for i in range(1, g):
                z = rh[i][0] - 1.05
                m.kasten("cb_metall", o0 - 1.9, o0, mitte - 4.6, mitte + 4.6, z - .16, z, "wnstb")
                m.kasten("cb_metall", o0 - 1.9, o0 - 1.85, mitte - 4.6, mitte + 4.6, z + 1.0, z + 1.06, "owtb")
                for y in np.arange(-4.6, 4.61, .23):
                    m.tafel("cb_metall", (o0 - 1.88, mitte + y + .02), (o0 - 1.88, mitte + y - .02), z, z + 1.0, uv=(0, 0, 0, 0))
            for y in (-4.5, 0, 4.5):
                m.kasten("cb_metall", o0 - 1.95, o0 - 1.83, mitte + y - .06, mitte + y + .06, f - .5, rh[-1][0] + 1.6, "owns")
    m.sperre([(o0, n0), (o1, n0), (o1, n1), (o0, n1)], f - 1, ze)


# ---------------------------------------------------------------- Torhaus
def torhaus(m, gelaende=None):
    t = TOR
    m.ort("cb_torhaus", t["c"])
    (o0, o1), (n0, n1), f, ze, zr = t["o"], t["n"], t["fuss"], t["ze"], t["zr"]
    g0, ax, zb0, zst = t["gate"], t["achse"], t["boden"], t["sturz"]
    z0, zs = f - .6, f + 1.25
    rh = reihen(f, ze, 3)
    hs = 6.5 * ax                                                      # halbe Breite Sandsteinfeld (13 Achsen)
    hd = 2.5 * ax                                                      # halbe Breite Durchfahrt (5 Achsen)
    PF = (1.5 * ax, 2.5 * ax)                                          # Pfeiler
    # ---- Ostseite: Putzflügel, Sandsteinfeld mit Pilastern
    fl = [(n0, g0 - hs), (g0 + hs, n1)]
    for i, (a, e) in enumerate(fl):
        q = achsen(a + (.9 if i == 0 else 0), e - (.9 if i else 0), 15)
        m.fassade(ROSA, (o1, a), (o1, e), z0, ze, [(u0 - a, u1 - a, za, zb, _art(9, u0, za)) for za, zb in rh for u0, u1 in q])
        kellerfenster(m, lambda u, v=0.: np.array([o1 + v, u]), q, f)
    xs = o1 + .14
    A = g0 - hs
    oe = []
    for i in range(13):
        mi = A + (i + .5) * ax
        for k, (za, zb) in enumerate(rh):
            if k == 0 and abs(mi - g0) < hd:
                continue
            oe.append((mi - .62 - A, mi + .62 - A, za, zb, _art(3, mi, za)))
    oe.append((hs - hd, hs + hd, z0, zst, "loch"))
    m.fassade(STEIN, (xs, A), (xs, A + 13 * ax), z0, ze - .3, oe, rand=.17)
    for n, r in ((A, 1), (A + 13 * ax, -1)):
        m.quad(STEIN, [[o1, n, z0], [xs, n, z0], [xs, n, ze - .3], [o1, n, ze - .3]], [[0, 0], [.04, 0], [.04, -3.2], [0, -3.2]], [0, -r, 0])
    for i in range(14):                                                 # doppelt gestufte Pilaster zwischen den Achsen
        n = A + i * ax
        innen = abs(n - g0) < hd - .1
        zu = zst + .55 if innen else zs
        for w, v in ((.56, .16), (.42, .3), (.17, .46)):
            m.kasten(STEIN, xs, xs + v, n - w, n + w, zu, ze - .5, "ons" + ("b" if innen else ""))
        m.kasten(STEIN, xs, xs + .52, n - .62, n + .62, ze - 1.0, ze - .62, "onstb")
    m.kasten(STEIN, xs, xs + .5, g0 - hd - .6, g0 + hd + .6, zst, zst + .55, "onstb")   # Sturzgesims über der Durchfahrt
    # ---- Westseite: Putz mit vier runden Treppentürmen
    tuerme = (45.1, 24.9, -22.5, -43.3)
    grenzen = [n1 - .9, tuerme[0] + 2.45, tuerme[0] - 2.45, tuerme[1] + 2.45, tuerme[1] - 2.45, g0 + hd + .7, g0 - hd - .7, tuerme[2] + 2.45, tuerme[2] - 2.45,
               tuerme[3] + 2.45, tuerme[3] - 2.45, n0 + .9]
    oe, keller = [], []
    for k in range(0, 12, 2):
        e, a = grenzen[k], grenzen[k + 1]
        nah = k in (4, 6)                                               # zwischen innerem Turm und Tor: unten nur kleine Hochfenster
        for u0, u1 in achsen(a, e, round((e - a) / 3.05)):
            for i, (za, zb) in enumerate(rh):
                if nah and i == 0:
                    oe.append((n1 - u1 + .15, n1 - u0 - .15, zb - .6, zb, 1))
                else:
                    oe.append((n1 - u1, n1 - u0, za, zb, _art(4, u0, za)))
            keller.append((-u1, -u0))
    for u0, u1 in achsen(g0 - hd - .7, g0 + hd + .7, 5):
        for za, zb in rh[1:]:
            oe.append((n1 - u1, n1 - u0, za, zb, _art(5, u0, za)))
    oe.append((n1 - g0 - hd, n1 - g0 + hd, z0, zst, "loch"))
    m.fassade(ROSA, (o0, n1), (o0, n0), z0, ze, oe)
    kellerfenster(m, lambda u, v=0.: np.array([o0 - v, -u]), keller, f)
    for nm in tuerme:
        gh = rh[1][0] - rh[0][0]
        m.rundbau(o0, nm, 2.35, 180, f, ze + .25, reihen=[(z - .15, e + .1) for z, e in rh[1:]] + [], spalten=(2, 5.5, 9))
    for u, (a, e) in enumerate(((g0 - hd - .75, g0 - hd), (g0 + hd, g0 + hd + .75))):    # Torrahmen West
        m.kasten(STEIN, o0 - .14, o0, a, e, z0, zst + .7, "wns")
    m.kasten(STEIN, o0 - .14, o0, g0 - hd - .75, g0 + hd + .75, zst, zst + .7, "wnstb")
    # ---- Stirnseiten
    for sgn, n in ((-1, n0), (1, n1)):
        P0, P1 = ((o0, n), (o1, n)) if sgn < 0 else ((o1, n), (o0, n))
        q = achsen(.9, o1 - o0 - .9, 5)
        m.fassade(ROSA, P0, P1, z0, ze, [(u0, u1, za, zb, _art(n, u0, za)) for za, zb in rh for u0, u1 in q])
    sockel_ecken(m, o0, o1, n0, n1, z0, zs, ze, luecke=(g0 - hd, g0 + hd))
    m.kasten(STEIN, xs, xs + .2, A, g0 - hd, z0, zs, "onst")
    m.kasten(STEIN, xs, xs + .2, g0 + hd, A + 13 * ax, z0, zs, "onst")
    # ---- Durchfahrt: Decke mit Balken, zwei Pfeilerreihen, Seitenwände, Boden
    w0, w1 = o0, xs
    m.flach("cb_decke", w0, w1, g0 - hd, g0 + hd, zst, -1, 3.0)
    m.quad(STEIN, [[w0, g0 + hd, z0], [w1, g0 + hd, z0], [w1, g0 + hd, zst], [w0, g0 + hd, zst]], [[0, 0], [4.2, 0], [4.2, -1.3], [0, -1.3]], [0, -1, 0])
    m.quad(STEIN, [[w0, g0 - hd, z0], [w1, g0 - hd, z0], [w1, g0 - hd, zst], [w0, g0 - hd, zst]], [[0, 0], [4.2, 0], [4.2, -1.3], [0, -1.3]], [0, 1, 0])
    reihe = np.linspace(w0 + .45, w1 - .45, 6)
    for x in reihe:
        m.kasten("cb_decke", x - .25, x + .25, g0 - hd, g0 + hd, zst - .38, zst, "owb", 3.0)
        for u in (-1, 1):
            n = g0 + u * PF[0]
            m.kasten(STEIN, x - .42, x + .42, n - .42, n + .42, z0, zst, "owns")
            m.kasten(STEIN, x - .52, x + .52, n - .52, n + .52, z0, zb0 + .85, "ownst")
    if gelaende is not None:
        # rötlicher Belag knapp über dem Bestand, Seitengänge als flacher Bordstein
        ns = np.linspace(g0 - PF[0] + .5, g0 + PF[0] - .5, 9)
        os_ = np.linspace(w0 - .3, w1 + .3, 13)
        H = np.array([[gelaende(o, n) for n in ns] for o in os_]) + .02
        for i in range(12):
            for j in range(8):
                p = [[os_[a], ns[b], H[a, b]] for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
                m.quad("cb_belag", p, [[q[0] / 3, q[1] / 3] for q in p], [0, 0, 1], netz="cb_boden")
        for u in (-1, 1):
            a, e = sorted((g0 + u * (PF[0] - .52), g0 + u * hd))
            zg = max(gelaende(o, n) for o in os_ for n in np.linspace(a, e, 5)) + .04
            m.kasten("cb_belag", w0 - .02, w1 + .02, a, e, z0, zg, "ownst", 3.0)
            print("  Seitengang", u, "Höhe", round(zg, 2), "Fahrbahn", H.min().round(2), H.max().round(2))
    # ---- Gesims, Dach, Gauben, Kamine
    m.gesims(o0, xs, n0, n1, ze - .35)
    s, sh = m.walmdach(ALT, o0, o1, n0, n1, ze, zr, t["h"], ue=.75)
    om = (o0 + o1) / 2
    for i in range(44):
        n = g0 + (i - 21.5) * ax
        if n0 + 5 < n < n1 - 5:
            m.gaube(ALT, o1, n, ze, s, (1, 0), art="giebel", b=1.1, hg=.95, fenster=_art(n, 7))
            if abs(n - g0) > 5 and i % 3 != 1:
                m.gaube(ALT, -o0, -n, ze, s, (-1, 0), art="giebel", b=1.1, hg=.95, fenster=_art(n, 8))
    for u in (-2.8, 0, 2.8):
        for sgn, n in ((-1, n0), (1, n1)):
            m.gaube(ALT, sgn * n, -sgn * (om + u), ze, sh, (0, sgn), b=1.0, hg=.9, a=1.0, art="giebel", fenster=0)
    for n in (-52, -38, -27, -13, 15, 29, 41, 54):
        m.kamin(om + (1.2 if n % 2 else -1.2), g0 + n, zr - 2.2, zr + 1.0)
    # ---- Uhrturm: verschieferter Unterbau mit Brüstung, achteckiger Schaft, Scheibe, Uhren ohne Ziffern
    zu = zr + 2.7
    a, b = 3.5, 4.2
    m.kasten(ALT, om - a, om + a, g0 - b, g0 + b, zr - 3.4, zu, "owns", 1.6)
    m.kasten("cb_metall", om - a - .2, om + a + .2, g0 - b - .2, g0 + b + .2, zu, zu + .22, "ownstb")
    for x0, x1, y0, y1 in ((-a, a, -b, -b), (a, a, -b, b), (a, -a, b, b), (-a, -a, b, -b)):
        L = np.hypot(x1 - x0, y1 - y0)
        d = np.array([x1 - x0, y1 - y0]) / L
        for z in (zu + .65, zu + 1.1):
            p, q = np.array([om + x0, g0 + y0]), np.array([om + x1, g0 + y1])
            for w in (.03, -.03):
                nn = np.array([d[1], -d[0]]) * w
                m.tafel("cb_metall", *((p + nn, q + nn) if w > 0 else (q + nn, p + nn)), z - .03, z + .03, uv=(0, 0, 0, 0))
        for u in np.linspace(0, L, int(L / .5) + 1):
            p = np.array([om + x0, g0 + y0]) + d * u
            m.kasten("cb_metall", p[0] - .025, p[0] + .025, p[1] - .025, p[1] + .025, zu + .2, zu + 1.1, "owns")
    R, zt = 1.55, zu + 7.6
    w = np.radians(22.5 + 45 * np.arange(9))
    for i in range(8):
        p, q = [np.array([om + R * np.cos(x), g0 + R * np.sin(x)]) for x in (w[i], w[i + 1])]
        m.tafel(STEIN, p, q, zu + .2, zt)
        for x in np.radians(22.5 + 45 * i + np.array([0, 15, 30])):                # senkrechte Rippen
            c = np.array([np.cos(x), np.sin(x)])
            t_ = np.array([-c[1], c[0]])
            k = [np.array([om, g0]) + c * e + t_ * h for e, h in ((R + .13, -.12), (R + .13, .12), (R - .3, .12), (R - .3, -.12))]
            for a_, b_ in ((3, 0), (0, 1), (1, 2)):
                m.tafel(STEIN, k[a_], k[b_], zu + .2, zt)
    k = 20
    w = np.linspace(0, 2 * np.pi, k + 1)
    for i in range(k):
        p, q = [np.array([om + 2.05 * np.cos(x), g0 + 2.05 * np.sin(x)]) for x in (w[i], w[i + 1])]
        m.tafel("cb_metall", p, q, zt, zt + .3, uv=(0, 0, 0, 0))
        m.quad(STEIN, [[*p, zt], [*q, zt], [om, g0, zt]], np.zeros((3, 2)), [0, 0, -1])
        m.quad("cb_metall", [[*p, zt + .3], [*q, zt + .3], [om, g0, zt + .75]], np.zeros((3, 2)), [np.cos(w[i]), np.sin(w[i]), 3])
    m.kasten("cb_metall", om - .03, om + .03, g0 - .03, g0 + .03, zt + .6, zt + 4.6, "owns")
    zu_ = zt - 2.3                                                      # Skelettuhr: 12 Striche und Zeiger (10:10)
    for c in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        c = np.array(c, float)
        q = np.array([-c[1], c[0]])
        B = np.array([om, g0]) + c * (R + .2)
        def strich(w, r0, r1, h):
            e, f_ = np.array([np.sin(w), np.cos(w)]), np.array([np.cos(w), -np.sin(w)])
            p = [e * r0 - f_ * h, e * r1 - f_ * h, e * r1 + f_ * h, e * r0 + f_ * h]
            m.quad("cb_uhr", [[*(B + q * x[0]), zu_ + x[1]] for x in p], np.zeros((4, 2)), [*c, 0])
        for i in range(12):
            strich(i * np.pi / 6, .98, 1.3, .07 if i % 3 == 0 else .045)
        strich(np.radians(305), -.15, .7, .055)
        strich(np.radians(60), -.2, 1.05, .04)
    # ---- Kollision: zwei Flügel und die Pfeilerreihen, Fahrweg frei
    m.sperre([(o0, n0), (o1, n0), (o1, g0 - hd), (o0, g0 - hd)], f - 1, ze)
    m.sperre([(o0, g0 + hd), (o1, g0 + hd), (o1, n1), (o0, n1)], f - 1, ze)
    for u in (-1, 1):
        for x in reihe:
            n = g0 + u * PF[0]
            m.sperre([(x - .52, n - .52), (x + .52, n - .52), (x + .52, n + .52), (x - .52, n + .52)], f - 1, zst)


# ---------------------------------------------------------------- Stallungen
def _koerper(e, n, tile=(476, 5470)):
    import lod2
    b = lod2.parse(*tile)
    c = np.asarray(b["centers"])
    i = np.flatnonzero((np.abs(c[:, 0] - e) < 1) & (np.abs(c[:, 1] - n) < 1))
    assert len(i) == 1, (e, n, i)
    return b["walls"][b["wall_bid"] == i[0]], b["roofs"][b["roof_bid"] == i[0]]


def _dachflaechen(m, R, mat, flachmat, heb=0.04):
    q = np.array(m.c)
    for t in R:
        p = np.column_stack([(t[:, :2] - q) @ V, (t[:, :2] - q) @ D, t[:, 2] + heb])
        n = np.cross(p[1] - p[0], p[2] - p[0])
        n = n * np.sign(n[2] or 1)
        fl = n[2] / np.linalg.norm(n) > .985
        h = n[:2] / max(np.linalg.norm(n[:2]), 1e-9)
        uv = p[:, :2] / 4 if fl else np.column_stack([p[:, :2] @ np.array([-h[1], h[0]]) / 2.0, -(p[:, 2] - 100) * np.linalg.norm(n) / max(np.linalg.norm(n[:2]), 1e-9) / 1.4])
        m.quad(flachmat if fl else mat, p, uv, [0, 0, 1])


def stall(m, name, b):
    m.ort("cb_" + name, b["c"])
    ring, f, ze = [np.array(p, float) for p in b["ring"]], b["fuss"], b["ze"]
    z0 = f - .6
    s = 4.45 / 5.75
    for i, p in enumerate(ring):
        q = ring[(i + 1) % len(ring)]
        L = np.hypot(*(q - p))
        d = (q - p) / L
        w = np.array([d[1], -d[0]])
        gross, klein, gauben = STALL_DACH[name].get(i, ([], [], []))
        ach = 0 if abs(d[0]) > .5 else 1
        lage = lambda x: (x - p[ach]) * np.sign(d[ach])                # Achswert -> Abstand von p
        k = max(1, round(L / 4.3))
        t = L / k
        zw = {int(lage(x) / t) for x in klein}
        tor = {int(lage(x) / t) for x in gross}
        oe = []
        for j in range(k):
            mi = (j + .5) * t
            if j in zw:
                oe += [(mi - .6, mi + .6, f, f + 2.35, "tuer"), (mi - .7, mi + .7, f + 3.2, f + 4.3, "breit")]
            elif j in tor:
                oe.append((mi - .85, mi + .85, f, f + 2.6, "tuer"))
            else:
                oe.append((mi - 1.05, mi + 1.05, f + 1.95, f + 3.45, "breit"))
        m.fassade(KLINKER, p, q, z0, ze, oe, gew="cb_klinker_dunkel", rand=.14, tief=.15, kachel=2.0)
        P = lambda u, v=0.: p + d * u + w * v
        m.tafel("cb_klinker_dunkel", P(-.05, .05), P(L + .05, .05), z0, f + .45, 2.0)             # Sockelschicht
        for a, e, v, mat in ((ze - .35, ze - .1, .1, "cb_klinker_dunkel"), (ze - .1, ze + .08, .32, "cb_metall")):
            m.tafel(mat, P(-v, v), P(L + v, v), a, e, 2.0)
            m.quad(mat, [[*P(-v, v), a], [*P(L + v, v), a], [*P(L, 0), a], [*P(0, 0), a]], [[0, 0], [L / 2, 0], [L / 2, .1], [0, .1]], [0, 0, -1])
        m.quad("cb_metall", [[*P(-.32, .32), ze + .08], [*P(L + .32, .32), ze + .08], [*P(L, 0), ze + .1], [*P(0, 0), ze + .1]], np.zeros((4, 2)), [0, 0, 1])
        r = w
        kante, q_ = float(p @ r), np.array([-r[1], r[0]])
        la = lambda x: float(P(lage(x)) @ q_)
        for x in gross:
            zwerchhaus(m, kante, la(x), ze, s, r, b=10.0, hw=.85, hg=3.55)
        for x in klein:
            zwerchhaus(m, kante, la(x), ze, s, r)
        for x in gauben:
            m.gaube("cb_ziegel_braun", kante, la(x), ze, s, r, b=1.7, hg=.85, a=1.5, fenster=1)
    _, R = _koerper(*b["id"])
    _dachflaechen(m, R, "cb_ziegel_braun", "cb_kies")
    m.sperre(ring, f - 1, ze)


def zwerchhaus(m, kante, la, ze, s, r, b=3.7, hw=1.9, hg=1.35):
    r = np.array(r, float)
    q = np.array([-r[1], r[0]])
    P = lambda tief, u, z: [*(r * (kante - tief) + q * (la + u)), z]
    h2, zo, zf = b / 2, ze + hw, ze + hw + hg
    aus = [*r, 0]
    uv = lambda p: [[u / 2, -(z - 100) / 2] for u, z in p]
    v = .06
    k = [(-h2, ze - .4), (h2, ze - .4), (h2, zo), (-h2, zo)]
    m.quad(KLINKER, [P(-v, *x) for x in k], uv(k), aus)
    m.quad(KLINKER, [P(-v, -h2, zo), P(-v, h2, zo), P(-v, 0, zf)], uv([(-h2, zo), (h2, zo), (0, zf)]), aus)
    F = lambda u, x=0.: r * (kante + v + x) + q * (la + u)              # q läuft gegen den Uhrzeigersinn: Außenseite rechts
    if b > 6:
        for u in (-2.6, 0, 2.6):
            m.oeffnung(F, u - .75, u + .75, ze + .15, ze + 1.55, "breit", "cb_klinker_dunkel", .14, -.03, .06)
        m.oeffnung(F, -.45, .45, ze + 2.35, ze + 3.2, "breit", "cb_klinker_dunkel", .12, -.03, .06)
    else:
        m.oeffnung(F, -.65, .65, ze + .45, ze + 1.7, "breit", "cb_klinker_dunkel", .13, -.03, .06)
    tw, tf = hw / s, (hw + hg) / s
    for u in (-1, 1):
        m.quad(KLINKER, [P(0, u * h2, ze), P(tw, u * h2, zo), P(-v, u * h2, zo), P(-v, u * h2, ze - .4)], [[0, -.2], [tw / 2, -1.1], [0, -1.1], [0, 0]], [*(q * u), 0])
        ue, sl = .3, hg / h2
        m.quad("cb_ziegel_braun", [P(-.35, u * (h2 + ue), zo - ue * sl + .05), P(-.35, 0, zf + .05), P(tf, 0, zf + .05), P(tw - ue * sl / s, u * (h2 + ue), zo - ue * sl + .05)],
               [[0, 0], [0, -1.6], [tf / 2, -1.6], [tw / 2, 0]], [*(q * u), 1.5])
        m.quad("cb_metall", [P(-.35, u * (h2 + ue), zo - ue * sl - .1), P(-.35, 0, zf - .1), P(-.35, 0, zf + .05), P(-.35, u * (h2 + ue), zo - ue * sl + .05)], np.zeros((4, 2)), aus)


def halle(m):
    """Reithalle mit den angrenzenden Bauteilen: LoD2-Körper mit Klinker, Pfeilerfeldern und Hallenfenstern."""
    b = HALLE
    m.ort("cb_halle", b["c"])
    W, R = _koerper(*b["id"])
    q0 = np.array(b["c"])
    f = b["fuss"]
    _dachflaechen(m, R, "cb_dach_halle", "cb_kies", .03)
    L = lambda t: np.column_stack([(t[:, :2] - q0) @ V, (t[:, :2] - q0) @ D, t[:, 2]])
    neu = lambda o, n: o > 14.95 or n < -34.6                             # Foyer-Vorbau und Südteil: neuere Bauteile
    for t in W:
        p = L(t)
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n[:2]) < 1e-6:
            continue
        h = n[:2] / np.linalg.norm(n[:2])
        d = np.array([-h[1], h[0]])
        mat = "cb_putz_grau" if neu(*p[:, :2].mean(0)) else KLINKER
        uv = np.column_stack([p[:, :2] @ d / 2, -(p[:, 2] - 100) / 2])
        for sg in (1, -1):
            m.quad(mat, p, uv, [*(h * sg), 0])
    ring = [(-19.7, -61.2), (-19.5, -34.4), (-16.6, -34.4), (-16.6, -11.9), (-17.3, -11.9), (-17.4, 19.5), (-15.7, 19.5), (-15.8, 34.0), (-15.1, 34.0), (-15.1, 42.5), (-14.4, 42.5),
            (-14.4, 50.8), (-13.4, 50.8), (-13.5, 61.7), (8.6, 61.8), (8.4, 50.6), (14.1, 50.5), (14.1, 22.3), (27.0, 22.3), (27.1, -6.0), (14.3, -6.1), (14.3, -34.3), (8.6, -34.9), (9.0, -60.7)][::-1]
    ring = [np.array(p) for p in ring]
    for p, q in zip(ring, ring[1:] + ring[:1]):
        l = np.hypot(*(q - p))
        if l < 5.5:
            continue
        d = (q - p) / l
        w = np.array([d[1], -d[0]])
        mitte = (p + q) / 2
        ost = w[0] > .9 and mitte[0] < 15 and abs(mitte[1]) < 40
        P = lambda u, v=0.: p + d * u + w * v
        if mitte[0] > 14.9:                                              # Foyer: Glasband in zwei Ebenen
            for za, zb in ((f + .3, f + 3.6), (f + 4.6, f + 8.4)):
                m.oeffnung(P, 1.0, l - 1.0, za, zb, "glas", "cb_metall", .12, -.05, .09)
            continue
        k = max(1, round(l / 8.45)) if ost else max(1, round(l / 4.4))
        t = l / k
        for j in range(k):
            mi = (j + .5) * t
            if ost:
                for x in (-2.1, 0, 2.1):
                    m.oeffnung(P, mi + x - .75, mi + x + .75, f + 2.4, f + 5.2, "breit", "cb_klinker_dunkel", .14, -.04, .08)
            elif neu(*mitte):
                m.oeffnung(P, mi - 1.3, mi + 1.3, f + 1.6, f + 2.7, "breit", "cb_metall", .1, -.04, .07)
            else:
                m.oeffnung(P, mi - 1.05, mi + 1.05, f + 1.5, f + 2.9, "breit", "cb_klinker_dunkel", .14, -.04, .08)
    m.sperre(ring, f - 1, 112.3)


def platz(m, gelaende):
    m.ort("cb_platz", TOR["c"])
    c = np.array(TOR["c"])
    loc = lambda e, n: np.array([(np.array([e, n]) - c) @ V, (np.array([e, n]) - c) @ D])
    a, b = loc(*MAUER[0]), loc(*MAUER[1])
    o, n0, n1 = (a[0] + b[0]) / 2, min(a[1], b[1]), max(a[1], b[1])
    z = min(gelaende(o, n) for n in np.linspace(n0, n1, 9))
    zt = max(gelaende(o, n) for n in np.linspace(n0, n1, 9)) + .95
    m.kasten(STEIN, o - .3, o + .3, n0, n1, z - .3, zt, "owns", 2.0)
    m.kasten(STEIN, o - .38, o + .38, n0 - .08, n1 + .08, zt, zt + .14, "ownstb", 2.0)
    m.sperre([(o - .3, n0), (o + .3, n0), (o + .3, n1), (o - .3, n1)], z - .5, zt)
    for e, n in MASTEN:
        x, y = loc(e, n)
        z = gelaende(x, y)
        w = np.linspace(0, 2 * np.pi, 9)
        for i in range(8):
            p, q = [np.array([np.cos(k), np.sin(k)]) for k in (w[i], w[i + 1])]
            for ra, rb, za, zb in ((.26, .26, z - .2, z + .25), (.1, .05, z + .25, z + 15.0)):
                m.quad("cb_mast", [[x + ra * p[0], y + ra * p[1], za], [x + ra * q[0], y + ra * q[1], za], [x + rb * q[0], y + rb * q[1], zb], [x + rb * p[0], y + rb * p[1], zb]],
                       np.zeros((4, 2)), [*(p + q), 0], [[*p, 0], [*q, 0], [*q, 0], [*p, 0]])
            m.quad("cb_mast", [[x + .26 * p[0], y + .26 * p[1], z + .25], [x + .26 * q[0], y + .26 * q[1], z + .25], [x, y, z + .27]], np.zeros((3, 2)), [0, 0, 1])
        m.sperre([(x - .15, y - .15), (x + .15, y - .15), (x + .15, y + .15), (x - .15, y + .15)], z - .5, z + 3)


# ---------------------------------------------------------------- Texturen
def _bild(a):
    return np.clip(a, 0, 255).astype(np.uint8)


def tex_sandstein(S=512, rgb=(138, 90, 77), seed=5):
    """4 x 4 m Buntsandsteinplatten: 9 Lagen, je Lage 4 versetzte Platten mit eigener Tönung."""
    r = np.random.default_rng(seed)
    img = np.empty((S, S, 3), np.float32)
    img[:] = rgb
    ys = np.linspace(0, S, 10).astype(int)
    for i in range(9):
        off = int(r.integers(0, S // 4)) if i % 2 else 0
        for j in range(4):
            x0 = off + j * S // 4
            ton = np.array([1, 1, 1]) * r.uniform(.93, 1.06) * np.array([1, r.uniform(.97, 1.03), r.uniform(.97, 1.03)])
            for x in range(x0, x0 + S // 4):
                img[ys[i]:ys[i + 1], x % S] *= ton
            img[ys[i]:ys[i + 1], x0 % S] *= .84
        img[ys[i]] *= .82
    k = r.normal(0, 1, (S, S))
    f = np.fft.fft2(k)
    fy, fx = np.meshgrid(np.fft.fftfreq(S), np.fft.fftfreq(S), indexing="ij")
    wolke = np.real(np.fft.ifft2(f * np.exp(-((fx * 26) ** 2 + (fy * 60) ** 2))))
    return _bild(img * (1 + .035 * wolke / wolke.std())[..., None] + r.normal(0, 3, (S, S, 1)))


def tex_putz(rgb, S=512, seed=3):
    r = np.random.default_rng(seed)
    f = np.fft.fft2(r.normal(0, 1, (S, S)))
    fy, fx = np.meshgrid(np.fft.fftfreq(S), np.fft.fftfreq(S), indexing="ij")
    w = np.real(np.fft.ifft2(f * np.exp(-((fx * 60) ** 2 + (fy * 25) ** 2))))
    return _bild(np.array(rgb, np.float32) * (1 + .012 * w / w.std())[..., None] + r.normal(0, 2.4, (S, S, 1)))


def tex_klinker(rgb=(104, 62, 52), S=512, seed=8):
    """2 x 2 m Klinker im Läuferverband (Schicht 8,3 cm)."""
    r = np.random.default_rng(seed)
    img = np.empty((S, S, 3), np.float32)
    img[:] = (122, 112, 104)
    ys = np.linspace(0, S, 25).astype(int)
    for i in range(24):
        for j in range(8):
            x0 = j * S // 8 + (S // 16 if i % 2 else 0)
            f = np.array(rgb) * r.uniform(.78, 1.2) * np.array([1, r.uniform(.94, 1.04), r.uniform(.92, 1.06)])
            for x in range(x0 + 1, x0 + S // 8 - 1):
                img[ys[i] + 1:ys[i + 1] - 1, x % S] = f
    return _bild(img + r.normal(0, 5, (S, S, 1)))


def tex_schiefer(rgb, S=512, seed=4, reihe=16):
    r = np.random.default_rng(seed)
    img = np.empty((S, S, 3), np.float32)
    img[:] = rgb
    b = S // 12
    for i, ya in enumerate(range(0, S, S // reihe)):
        for xa in range(0, S, b):
            f = r.uniform(.84, 1.13) * np.array([1, r.uniform(.98, 1.02), r.uniform(.96, 1.05)])
            for x in range(xa, xa + b):
                img[ya:ya + S // reihe, (x + (b // 2 if i % 2 else 0)) % S] *= f
            img[ya:ya + S // reihe, (xa + (b // 2 if i % 2 else 0)) % S] *= .8
        img[ya:ya + 2] *= .68
    return _bild(img + r.normal(0, 3, (S, S, 1)))


def tex_fenster():
    """Vier Varianten eines zweiflügeligen Fensters mit Oberlicht (je 128 x 256): frei, Vorhang, dunkel, Rollo halb."""
    H, W = 256, 128
    r = np.random.default_rng(2)
    aus = []
    for k in range(4):
        g = np.linspace(0, 1, H)[:, None, None]
        img = np.array([96, 118, 140]) * (1 - g) + np.array([38, 46, 55]) * g
        img = np.repeat(img, W, 1)
        yy, xx = np.mgrid[0:H, 0:W]
        img *= (1 + .16 * (((xx * 1.2 + yy * .6) % 150) < 45))[..., None]
        if k == 1:
            for a, b in ((8, 34), (W - 34, W - 8)):
                img[60:H - 8, a:b] = np.array([176, 172, 162]) * (.82 + .18 * np.sin(np.arange(a, b) * .9))[None, :, None]
        if k == 2:
            img *= .62
        if k == 3:
            img[8:130, 8:W - 8] = 196
            img[8:130:7, 8:W - 8] = 165
        rah = np.array([222, 221, 214])
        for a in (img[:9], img[-11:], img[:, :8], img[:, -8:], img[:, W // 2 - 6:W // 2 + 6], img[70:79]):
            a[:] = rah
        img[9:11] *= .5
        img[79:81] *= .55
        img[:, W // 2 + 6:W // 2 + 8] *= .7
        aus.append(img + r.normal(0, 1.5, (H, W, 1)))
    return _bild(np.concatenate(aus, 1))


def tex_fenster_breit():
    """Stahlsprossenfenster der Stallungen."""
    H, W = 128, 256
    g = np.linspace(0, 1, H)[:, None, None]
    img = np.repeat(np.array([104, 122, 138]) * (1 - g) + np.array([44, 52, 60]) * g, W, 1)
    r = np.random.default_rng(6)
    for i in range(6):
        for j in range(3):
            img[j * H // 3:(j + 1) * H // 3, i * W // 6:(i + 1) * W // 6] *= r.uniform(.8, 1.15)
    for x in np.linspace(0, W, 7):
        a = int(np.clip(x - 2, 0, W - 5))
        img[:, a:a + 5] = (206, 204, 196)
    for y in np.linspace(0, H, 4):
        a = int(np.clip(y - 2, 0, H - 5))
        img[a:a + 5] = (206, 204, 196)
    return _bild(img)


def tex_tuer():
    H, W = 256, 128
    r = np.random.default_rng(9)
    img = np.empty((H, W, 3), np.float32)
    img[:] = (74, 50, 40)
    for x in range(0, W, 12):
        img[:, x:x + 12] *= r.uniform(.88, 1.12)
        img[:, x] *= .6
    for a, b in ((14, 54), (74, 114)):
        img[26:96, a:b] = (52, 60, 68)
        for y in (26, 48, 71, 94):
            img[y:y + 3, a:b] = (66, 45, 36)
        img[150:230, a:b] *= .85
        img[150:152, a:b] *= .6
    img[:, 62:66] = (36, 26, 22)
    img[140:146, 68:74] = (170, 160, 140)
    return _bild(img + r.normal(0, 2, (H, W, 1)))


def tex_glas():
    H, W = 256, 128
    g = np.linspace(0, 1, H)[:, None, None]
    img = np.repeat(np.array([112, 134, 152]) * (1 - g) + np.array([52, 62, 70]) * g, W, 1)
    for a in (img[:6], img[-6:], img[:, :5], img[:, -5:], img[60:66]):
        a[:] = (60, 63, 66)
    return _bild(img)


def tex_belag(S=256):
    r = np.random.default_rng(12)
    return _bild(np.array([140, 96, 84], np.float32) + r.normal(0, 9, (S, S, 1)) + r.normal(0, 3, (S, S, 3)))


def tex_decke(S=256):
    r = np.random.default_rng(13)
    img = np.empty((S, S, 3), np.float32)
    img[:] = (118, 78, 62)
    for x in range(0, S, 16):
        img[x:x + 16] *= r.uniform(.88, 1.1)
        img[x] *= .6
    return _bild(img + r.normal(0, 3, (S, S, 1)))


BILDER = {
    STEIN: tex_sandstein, ROSA: lambda: tex_putz((178, 146, 130)), WEISS: lambda: tex_putz((190, 182, 165), seed=4), "cb_putz_grau": lambda: tex_putz((158, 157, 152), seed=6),
    KLINKER: tex_klinker, "cb_klinker_dunkel": lambda: tex_klinker((78, 46, 40), seed=9),
    ALT: lambda: tex_schiefer((50, 47, 46)), NEU: lambda: tex_schiefer((46, 51, 59), seed=5), "cb_ziegel_braun": lambda: tex_schiefer((56, 47, 42), seed=6),
    "cb_dach_halle": lambda: tex_schiefer((66, 67, 70), seed=7, reihe=4), "cb_fenster": tex_fenster, "cb_fenster_breit": tex_fenster_breit, "cb_tuer": tex_tuer, "cb_glas": tex_glas,
    "fl_a": tex_fenster, "fl_c": tex_fenster, "fl_b": tex_fenster_breit, "cb_belag": tex_belag, "cb_decke": tex_decke}
FLACH = {"cb_metall": (48, 50, 54), "cb_beton": (168, 164, 156), "cb_dunkel": (34, 34, 36), "cb_kies": (104, 101, 95), "cb_uhr": (46, 38, 30), "cb_mast": (226, 228, 228),
         "cb_kollision": (128, 128, 128)}
GLANZ = {"fl_a": (.55, 90), "fl_b": (.45, 80), "fl_c": (.55, 90), "cb_fenster": (.55, 90), "cb_fenster_breit": (.45, 80), "cb_glas": (.6, 100), "cb_metall": (.14, 25), "cb_uhr": (.35, 40), NEU: (.1, 25), ALT: (.07, 20)}


def modell(gelaende=None):
    m = Modell()
    torhaus(m, gelaende)
    for name, b in BAUTEN.items():
        kaserne(m, name, b)
    for name, b in STALL.items():
        stall(m, name, b)
    halle(m)
    if gelaende is not None:
        platz(m, gelaende)
    return m


def schreiben(m, ziel):
    import textures
    from build import to_ac
    from dds import dds_bc1
    from kn5 import KN5
    from PIL import Image
    k = KN5("campbell")
    ntri, nahe = 0, ("cb_uhr", "cb_dunkel")
    for (name, mat), (P, N, U, T, _) in sorted(m.teile.items()):
        if mat not in k._mat_index:
            k.add_texture(f"{mat}.dds", dds_bc1(Image.fromarray(BILDER[mat]())) if mat in BILDER else textures.flat_dds(FLACH[mat]))
            sp, ex = GLANZ.get(mat, (.04, 30.0))
            k.add_material(mat, "ksPerPixel", {"ksAmbient": .22, "ksDiffuse": .55, "ksSpecular": sp, "ksSpecularEXP": float(ex), "ksEmissive": (0., 0., 0.), "ksAlphaRef": 0.},
                           {"txDiffuse": f"{mat}.dds"})
        P, N, U, T = map(np.vstack, (P, N, U, T))
        A = to_ac(P[:, 0], P[:, 1], P[:, 2])
        No = np.column_stack([N[:, 0], N[:, 2], -N[:, 1]]).astype(np.float32)
        No /= np.linalg.norm(No, axis=1, keepdims=True)
        wand = name.startswith("1WALL")
        k.add_mesh(name if wand else f"{name}_{mat if mat.startswith('fl_') else mat[3:]}", A, T, mat, normals=No, uv=U.astype(np.float32), cast_shadows=not wand and name != "cb_boden", renderable=not wand,
                   lod_out=0.0 if wand else 180.0 if name == "cb_boden" else 700.0 if mat in nahe else 2500.0)
        ntri += len(T)
    k.write(ziel)
    print(f"campbell: {len(m.teile)} Netze, {ntri} Dreiecke, {len(k.materials)} Materialien -> {ziel} ({Path(ziel).stat().st_size / 1e6:.1f} MB)")
