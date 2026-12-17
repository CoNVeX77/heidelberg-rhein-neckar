"""Dachaufbauten auf den LoD2-Dächern, kartenweit.

Die LoD2-Dächer sind glatte Flächen. Dieses Modul setzt darauf, je Gebäude fest ausgewürfelt (Lage der Gebäudemitte):
  geneigte Dächer   Schornsteine (Klinker/Putz/Schiefer), Dachfenster, Schleppgauben, Solarmodule (nicht nach Norden,
                    nicht in der Heidelberger Altstadt), Solarflächen auf Scheunen und Gewerbedächern
  Flachdächer       Lüftungsgeräte, Aufzugs-/Treppenhauskopf (ab 11 m Gebäudehöhe), Lichtkuppeln, aufgeständerte
                    Solarreihen
Nichts auf Garagen, Kirchen, Überdachungen und Kleinbauten. Rein visuell, keine Kollision, kein Schattenwurf.

Quelle der Dachflächen sind die fertig gebauten Blöcke (build/kn5/block_*.kn5, Netze roof_ziegel_*/roof_flach_*):
nur was dort wirklich als Dach gezeichnet wird, bekommt Aufbauten – Landmarken, eigene Modelle und ausgeblendete
Gebäude bleiben damit automatisch frei. Die Gebäudezuordnung kommt aus lod2.parse über den Dreiecksschwerpunkt.
Gebäude weiter als 350 m von jeder Fahrbahn bekommen nichts (Sichtweite 300 m).

Je 2-km-Block eine Datei build/dachaufbauten/dachaufbauten_<E>_<N>.kn5, Netze in 200-m-Zellen.

    python dachaufbauten.py                 alle Blöcke
    python dachaufbauten.py 477 5474        nur dieser Block (Test)

Daten: LoD2 (c) LGL BW, dl-de/by-2-0.
"""
import collections
import re
import sys

import numpy as np
import shapely

from config import BUILD, tiles_2km
from zaeune import Netz, _ac

AUSGABE = BUILD / "dachaufbauten"
LOD = 300.0
ZELLE = 200.0
STRASSE_MAX = 350.0
ALTSTADT = shapely.box(477700, 5472850, 479700, 5473700)      # Heidelberg: Denkmalschutz, keine Solardächer
MODUL_B, MODUL_H = 1.05, 1.75                                  # Solarmodul (hochkant, entlang der Traufe x Falllinie)
KACHELN = {"kamin_klinker": 0, "kamin_putz": 1, "kamin_dunkel": 2, "kamin_top": 3, "fenster": 4, "gaube_front": 5,
           "gaube_seite": 6, "luefter": 7, "luefter_top": 8, "kuppel": 9, "aufzug": 10, "dunkel": 11}
ROOF_RE = re.compile(r"roof_((?:ziegel|flach)_[a-z]+)_(\d+)_(\d+)_c\d+")


# ---------------------------------------------------------------- Texturen
def kachel(name):
    """-> (u0, v0, u1, v1) der 128-px-Kachel im 512er Atlas, 3 px eingerückt (v0 = oben)."""
    i = KACHELN[name]
    r = 3 / 512
    return (i % 4) / 4 + r, (i // 4) / 4 + r, (i % 4 + 1) / 4 - r, (i // 4 + 1) / 4 - r


def atlas():
    import textures
    from dds import dds_bc1
    from PIL import Image
    S, K = 512, 128
    A = np.zeros((S, S, 3), np.float32)
    n = textures._noise(256, [(2, 3), (12, 3), (48, 2)], 61)[:K, :K]
    yy, xx = np.mgrid[0:K, 0:K]

    def setze(name, img):
        i = KACHELN[name]
        A[(i // 4) * K:(i // 4 + 1) * K, (i % 4) * K:(i % 4 + 1) * K] = img

    def flaeche(farbe, rausch=1.0):
        img = np.empty((K, K, 3), np.float32)
        img[:] = farbe
        return img + n[..., None] * rausch

    # Schornsteine: oben Abdeckplatte (dunkel), darunter Mauerwerk
    k = flaeche((126, 66, 52))
    fuge = (yy % 10 < 1) | (((xx + (yy // 10 % 2) * 14) % 28) < 1)
    k[fuge] = (112, 104, 96)
    k[:10] = (58, 56, 54)
    k[10:13] *= 0.7
    setze("kamin_klinker", k)
    k = flaeche((158, 154, 144), 1.4)
    k[:10] = (62, 60, 58)
    k[10:13] *= 0.7
    k[90:] *= np.linspace(1.0, 0.86, K - 90)[:, None, None]
    setze("kamin_putz", k)
    k = flaeche((62, 64, 70), 0.8)
    k[(yy % 12 < 1) | (((xx + (yy // 12 % 2) * 8) % 16) < 1)] *= 0.78
    k[:10] = (44, 44, 46)
    setze("kamin_dunkel", k)
    k = flaeche((60, 58, 56), 0.8)
    k[np.hypot(xx - 64, yy - 64) < 34] = (14, 13, 12)
    setze("kamin_top", k)
    # Dachfenster: Eindeckrahmen grau, Glas dunkel mit Himmelsverlauf
    k = flaeche((74, 76, 80), 0.5)
    glas = (xx > 13) & (xx < 114) & (yy > 13) & (yy < 114)
    verlauf = np.stack([34 + yy * 0.10, 44 + yy * 0.14, 58 + yy * 0.20], -1)
    k[glas] = verlauf[glas]
    k[(np.abs(xx - 13) < 2) | (np.abs(xx - 114) < 2) | (np.abs(yy - 13) < 2) | (np.abs(yy - 114) < 2)] = (48, 50, 54)
    setze("fenster", k)
    # Gaubenfront: Putz mit zweiflügligem Fenster
    k = flaeche((196, 190, 176), 1.0)
    rahmen = (xx > 18) & (xx < 110) & (yy > 16) & (yy < 112)
    k[rahmen] = (224, 222, 216)
    glas = (xx > 25) & (xx < 103) & (yy > 23) & (yy < 105) & (np.abs(xx - 64) > 3)
    verlauf = np.stack([40 + yy * 0.08, 50 + yy * 0.10, 62 + yy * 0.14], -1)
    k[glas] = verlauf[glas]
    k[:6] *= 0.75
    setze("gaube_front", k)
    k = flaeche((72, 74, 80), 0.8)
    k[(yy % 14 < 1) | (((xx + (yy // 14 % 2) * 9) % 18) < 1)] *= 0.8
    setze("gaube_seite", k)
    # Lüftungsgerät: helles Blech mit Lamellenfeld
    k = flaeche((150, 153, 156), 0.6)
    lam = (xx > 14) & (xx < 114) & (yy > 22) & (yy < 100)
    k[lam & (yy % 7 < 3)] = (70, 72, 76)
    k[(np.abs(xx - 64) < 1)] *= 0.8
    k[118:] *= 0.7
    setze("luefter", k)
    k = flaeche((140, 143, 146), 0.6)
    for cx in (36, 92):
        d = np.hypot(xx - cx, yy - 64)
        k[d < 24] = (52, 54, 58)
        k[(d < 24) & ((xx + yy) % 8 < 2)] = (88, 90, 94)
        k[np.abs(d - 24) < 2] = (96, 98, 102)
    setze("luefter_top", k)
    k = flaeche((206, 212, 216), 0.5)
    k += (18 - np.hypot(xx - 50, yy - 46) * 0.3).clip(0, 18)[..., None]
    k[(xx < 6) | (xx > 121) | (yy < 6) | (yy > 121)] = (120, 122, 124)
    setze("kuppel", k)
    k = flaeche((164, 162, 156), 1.2)
    k[:8] = (88, 88, 88)
    k[8:40] *= np.linspace(0.84, 1.0, 32)[:, None, None]
    setze("aufzug", k)
    setze("dunkel", flaeche((66, 66, 68), 0.8))
    return dds_bc1(Image.fromarray(np.clip(A, 0, 255).astype(np.uint8)))


def solar_tex():
    """ein Modul 64 x 128: 6 x 10 Zellen dunkelblau, Alurahmen."""
    from dds import dds_bc1
    from PIL import Image
    W, H = 64, 128
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.empty((H, W, 3), np.float32)
    img[:] = (20, 26, 44)
    img += ((xx // 10 + yy // 12) % 2)[..., None] * 3.0
    img[((xx - 2) % 10 < 1) | ((yy - 4) % 12 < 1)] = (40, 48, 70)
    img[(xx < 2) | (xx > 61) | (yy < 3) | (yy > 124)] = (128, 132, 138)
    return dds_bc1(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)))


# ---------------------------------------------------------------- Geometrie
def quad(M, P, uv, nsoll):
    """P (4,3) UTM umlaufend; Wicklung wird so gedreht, dass die Vorderseite nach nsoll zeigt."""
    P = np.asarray(P, float)
    g = np.cross(P[1] - P[0], P[2] - P[0])
    T = [[0, 1, 2], [0, 2, 3]] if g @ nsoll >= 0 else [[0, 2, 1], [0, 3, 2]]
    nn = np.array([nsoll[0], nsoll[2], -nsoll[1]], np.float32)
    nn /= max(np.linalg.norm(nn), 1e-9)
    M.add(_ac(P[:, 0], P[:, 1], P[:, 2]), np.tile(nn, (4, 1)), T, uv)


def tri(M, P, uv, nsoll):
    P = np.asarray(P, float)
    g = np.cross(P[1] - P[0], P[2] - P[0])
    T = [[0, 1, 2]] if g @ nsoll >= 0 else [[0, 2, 1]]
    nn = np.array([nsoll[0], nsoll[2], -nsoll[1]], np.float32)
    nn /= max(np.linalg.norm(nn), 1e-9)
    M.add(_ac(P[:, 0], P[:, 1], P[:, 2]), np.tile(nn, (3, 1)), T, uv)


def kasten(M, ecken, zb, zt, seite, deckel, hoehe_voll=None):
    """Quader auf vier Ecken (4,2 UTM, umlaufend), Unterkanten zb je Ecke, Oberkante zt. Kacheln seite/deckel.
    hoehe_voll: Höhe, die der ganzen Kachel entspricht (sonst wird die Kachel auf die Höhe gestreckt)."""
    ecken = np.asarray(ecken, float)
    zb = np.broadcast_to(np.asarray(zb, float), (4,))
    mitte = ecken.mean(0)
    u0, v0, u1, v1 = kachel(seite)
    # Seiten mit gemeinsamen Eckpunkten (8 statt 16): Textur an jeder zweiten Seite gespiegelt, Normalen über Eck
    aus = ecken - mitte
    aus /= np.maximum(np.linalg.norm(aus, axis=1, keepdims=True), 1e-9)
    vb = v0 + (v1 - v0) * np.minimum(1.0, (zt - zb) / hoehe_voll) if hoehe_voll else np.full(4, v1)
    uu = np.array([u0, u1, u0, u1])
    V = np.vstack([np.column_stack([ecken, zb]), np.column_stack([ecken, np.full(4, zt)])])
    UV = np.vstack([np.column_stack([uu, vb]), np.column_stack([uu, np.full(4, v0)])])
    N = np.tile(np.column_stack([aus[:, 0], np.zeros(4), -aus[:, 1]]), (2, 1))
    T = []
    for i in range(4):
        j = (i + 1) % 4
        d = ecken[j] - ecken[i]
        if d[0] * (mitte - ecken[i])[1] - d[1] * (mitte - ecken[i])[0] > 0:      # Mitte links -> Ecken laufen gegen den Uhrzeigersinn
            T += [[i, j, 4 + j], [i, 4 + j, 4 + i]]
        else:
            T += [[i, 4 + j, j], [i, 4 + i, 4 + j]]
    M.add(_ac(V[:, 0], V[:, 1], V[:, 2]), N, T, UV)
    u0, v0, u1, v1 = kachel(deckel)
    quad(M, np.column_stack([ecken, np.full(4, zt)]), [[u0, v1], [u1, v1], [u1, v0], [u0, v0]], np.array([0, 0, 1.0]))


class Ebene:
    """Dachebene eines Gebäudes: Dreiecke gleicher Normale und Lage."""

    def __init__(self, T, kind):
        self.T, self.kind = T, kind
        nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        fl = np.linalg.norm(nrm, axis=1)
        n = (nrm * (np.sign(nrm[:, 2:3]) + (nrm[:, 2:3] == 0))).sum(0)
        self.n = n / max(np.linalg.norm(n), 1e-9)
        self.flaeche = fl.sum() / 2
        self.p0 = (T.mean(1) * fl[:, None]).sum(0) / max(fl.sum(), 1e-9)
        self.grad = float(np.degrees(np.arccos(np.clip(self.n[2], -1, 1))))
        self.flach = kind.startswith("flach")
        h = np.hypot(self.n[0], self.n[1])
        if self.flach or h < 1e-3:
            self.tr, self.auf = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        else:
            auf = np.array([-self.n[0] * self.n[2], -self.n[1] * self.n[2], h * h])
            self.auf = auf / np.linalg.norm(auf)                 # Falllinie, bergauf
            self.tr = np.cross(self.auf, self.n)                 # entlang der Traufe (waagrecht)
        self._poly = None

    def uv(self, P):
        d = np.asarray(P, float) - self.p0
        return np.stack([d @ self.tr, d @ self.auf], -1)

    def achse(self, tr2):
        """Flachdach: Koordinaten an der Gebäudekante ausrichten."""
        self.tr = np.array([tr2[0], tr2[1], 0.0])
        self.auf = np.array([-tr2[1], tr2[0], 0.0])
        self._poly = None

    @property
    def poly(self):
        if self._poly is None:
            g = shapely.union_all(shapely.polygons(self.uv(self.T))).buffer(0.02)
            if g.geom_type != "Polygon":
                g = max(getattr(g, "geoms", [shapely.Polygon()]), key=lambda q: q.area, default=shapely.Polygon())
            self._poly = g
        return self._poly

    def pt(self, u, v, hoch=0.0):
        """Punkt(e) auf der Ebene (UTM); hoch = Abstand entlang der Flächennormale."""
        u, v = np.asarray(u, float), np.asarray(v, float)
        P = self.p0 + u[..., None] * self.tr + v[..., None] * self.auf
        P[..., 2] = self.p0[2] - ((P[..., 0] - self.p0[0]) * self.n[0] + (P[..., 1] - self.p0[1]) * self.n[1]) / self.n[2]
        return P + hoch * self.n


def ebenen(T, kinds):
    """Dreiecke eines Gebäudes -> [Ebene], größte zuerst."""
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    fl = np.linalg.norm(nrm, axis=1)
    ok = fl > 1e-4
    T, kinds, nrm, fl = T[ok], kinds[ok], nrm[ok], fl[ok]
    nrm = nrm / fl[:, None]
    nrm[nrm[:, 2] < 0] *= -1
    c = T.mean(1)
    frei = np.ones(len(T), bool)
    out = []
    for i in np.argsort(-fl):
        if not frei[i]:
            continue
        s = frei & (nrm @ nrm[i] > 0.996) & (np.abs((c - c[i]) @ nrm[i]) < 0.2) & (kinds == kinds[i])
        frei &= ~s
        out.append(Ebene(T[s], str(kinds[i])))
    out.sort(key=lambda e: -e.flaeche)
    return out


# ---------------------------------------------------------------- Aufbauten
def schornstein(M, e, u, v, first_z, stil, r):
    b, t = r.uniform(0.45, 0.6), r.uniform(0.45, 0.85)
    uu, vv = np.array([-b, b, b, -b]) / 2 + u, np.array([-t, -t, t, t]) / 2 * np.cos(np.radians(e.grad)) + v
    P = e.pt(uu, vv)
    zt = float(np.clip(first_z + r.uniform(0.35, 0.6), P[:, 2].max() + 0.7, P[:, 2].max() + 2.6))
    kasten(M, P[:, :2], P[:, 2] - 0.08, zt, f"kamin_{stil}", "kamin_top", hoehe_voll=2.2)


def dachfenster(M, e, u, v):
    b, h = 0.78, 1.18
    P = e.pt(np.array([-b, b, b, -b]) / 2 + u, np.array([-h, -h, h, h]) / 2 + v, 0.05)
    u0, v0, u1, v1 = kachel("fenster")
    quad(M, P, [[u0, v1], [u1, v1], [u1, v0], [u0, v0]], e.n)


def gaube(M, D, e, u, v, breite, hg):
    """Schleppgaube: Front bei v (Fußpunkte auf der Dachfläche), Dach mit 10° zurück bis zur Dachfläche."""
    a = np.radians(e.grad)
    d = hg / (np.tan(a) - np.tan(np.radians(10.0)))          # waagrechte Tiefe
    vr = v + d / np.cos(a)                                    # Rückpunkt entlang der Falllinie
    fl, fr = e.pt(u - breite / 2, v), e.pt(u + breite / 2, v)
    bl, br = e.pt(u - breite / 2, vr), e.pt(u + breite / 2, vr)
    tl, trr = fl + [0, 0, hg], fr + [0, 0, hg]
    hz = np.array([e.n[0], e.n[1], 0.0])
    hz /= max(np.linalg.norm(hz), 1e-9)                       # waagrecht talwärts = Blickrichtung der Front
    u0, v0, u1, v1 = kachel("gaube_front")
    quad(M, [fl - [0, 0, 0.06], fr - [0, 0, 0.06], trr, tl], [[u0, v1], [u1, v1], [u1, v0], [u0, v0]], hz)
    u0, v0, u1, v1 = kachel("gaube_seite")
    tri(M, np.array([fl, tl, bl]), [[u0, v1], [u0, v0], [u1, v0]], -e.tr)
    tri(M, np.array([fr, trr, br]), [[u0, v1], [u0, v0], [u1, v0]], e.tr)
    # Gaubendach in der Ziegelart des Hauses, 12 cm Überstand vorn und seitlich
    ub = e.tr * 0.12
    vo = hz * 0.15
    P = np.array([tl - ub + vo, trr + ub + vo, br + ub, bl - ub]) + [0, 0, 0.04]
    nd = np.cross(P[1] - P[0], P[3] - P[0])
    nd = nd / np.linalg.norm(nd) * (1 if nd[2] > 0 else -1)
    L = np.linalg.norm(P[3] - P[0]) / 1.6
    B = (breite + 0.24) / 1.6
    quad(D, P, [[0, L], [B, L], [B, 0], [0, 0]], nd)
    return shapely.box(u - breite / 2 - 0.3, v - 0.3, u + breite / 2 + 0.3, vr + 0.3)


def solar_geneigt(S, e, frei, max_module):
    """Modulraster in die freie Fläche; je Zeile zusammenhängende Läufe -> ein Viereck. -> Zahl der Module."""
    if frei.is_empty:
        return 0
    x0, y0, x1, y1 = frei.bounds
    nu, nv = int((x1 - x0) // MODUL_B), int((y1 - y0) // MODUL_H)
    if nu < 2 or nv < 1:
        return 0
    ox, oy = x0 + ((x1 - x0) - nu * MODUL_B) / 2, y0 + ((y1 - y0) - nv * MODUL_H) / 2
    gu, gv = np.meshgrid(np.arange(nu), np.arange(nv))
    drin = np.ones(gu.shape, bool)
    for du, dv in ((0.03, 0.03), (0.97, 0.03), (0.03, 0.97), (0.97, 0.97), (0.5, 0.5)):
        drin &= shapely.contains_xy(frei, ox + (gu + du) * MODUL_B, oy + (gv + dv) * MODUL_H)
    laeufe = []
    for j in range(nv):
        i = 0
        while i < nu:
            if drin[j, i]:
                k = i
                while k < nu and drin[j, k]:
                    k += 1
                if k - i >= 2:
                    laeufe.append((j, i, k))
                i = k
            else:
                i += 1
    n = sum(k - i for _, i, k in laeufe)
    if n < 6:
        return 0
    # zu viele Module: Zeilen von oben weglassen
    laeufe.sort(key=lambda q: (q[0], q[1]))
    gesetzt = 0
    for j, i, k in laeufe:
        if gesetzt + (k - i) > max_module:
            break
        ua, ub = ox + i * MODUL_B, ox + k * MODUL_B
        va, vb = oy + j * MODUL_H, oy + (j + 1) * MODUL_H - 0.02
        P = e.pt(np.array([ua, ub, ub, ua]), np.array([va, va, vb, vb]), 0.09)
        quad(S, P, [[0, 1], [k - i, 1], [k - i, 0], [0, 0]], e.n)
        gesetzt += k - i
    return gesetzt


def solar_flach(S, e, frei, r):
    """Aufgeständerte Reihen nach Süden (15°), Reihenabstand 2,4 m. Koordinaten der Ebene = Ost/Nord."""
    x0, y0, x1, y1 = frei.bounds
    n = 0
    tief, hoch = 1.6, 0.45
    for y in np.arange(y0 + 1.0, y1 - tief, 2.4):
        for band in (shapely.box(x0, y, x1, y + tief).intersection(frei),):
            for g in getattr(band, "geoms", [band]):
                if g.geom_type != "Polygon" or g.area < 6:
                    continue
                a, _, b, _ = g.bounds
                if not frei.contains(shapely.box(a + 0.2, y, b - 0.2, y + tief)):
                    continue
                nm = int((b - a - 0.4) // MODUL_B)
                if nm < 3:
                    continue
                a = (a + b) / 2 - nm * MODUL_B / 2
                b = a + nm * MODUL_B
                P = e.pt(np.array([a, b, b, a]), np.array([y, y, y + tief, y + tief]))
                P[:, 2] += [0.12, 0.12, 0.12 + hoch, 0.12 + hoch]
                nn = np.array([0, -np.sin(np.radians(15)), np.cos(np.radians(15))])
                quad(S, P, [[0, 1], [nm, 1], [nm, 0], [0, 0]], nn)
                n += nm
                if n > 400:
                    return n
    return n


def gebaeude(netze, T, kinds, func, mitte, hoehe, zaehl):
    """Aufbauten eines Gebäudes."""
    r = np.random.default_rng(abs(int(mitte[0] * 10) * 7919 + int(mitte[1] * 10)) % (2 ** 32))
    wohn = func.startswith("31001_1")
    scheune = func.startswith("31001_272")
    gewerbe = func.startswith(("31001_20", "31001_21", "31001_25", "31001_26", "31001_30", "31001_32", "31001_2740"))
    if func.startswith(("31001_2463", "51009", "31001_304", "31001_2523", "53001", "51002", "51003")) \
            or not (wohn or scheune or gewerbe):
        return
    E = ebenen(T, kinds)
    grund = sum(e.flaeche * e.n[2] for e in E)
    if grund < 40:
        return
    A, S = netze["da_atlas"], netze["da_solar"]
    altstadt = ALTSTADT.contains(shapely.Point(mitte[0], mitte[1]))
    geneigt = [e for e in E if not e.flach and 12 <= e.grad <= 62 and e.flaeche > 14]
    flach = [e for e in E if e.flach and e.flaeche > 70]
    belegt = collections.defaultdict(list)                       # id(Ebene) -> [Sperrfläche in u/v]

    def frei(e, rand):
        g = e.poly.buffer(-rand)
        if belegt[id(e)]:
            g = g.difference(shapely.union_all(belegt[id(e)]))
        return g

    def platz(e, u, v, halb):
        return frei(e, 0.25).contains(shapely.box(u - halb[0], v - halb[1], u + halb[0], v + halb[1]))

    if geneigt:
        first = max(e.T[:, :, 2].max() for e in geneigt)
        # ---- Gauben (Wohnhäuser, steile Dächer)
        if wohn and r.random() < (0.5 if altstadt else 0.16):
            for e in [q for q in geneigt if 32 <= q.grad <= 55 and q.flaeche > 40][:2]:
                x0, y0, x1, y1 = e.poly.bounds
                breite, hg = r.choice([1.5, 1.9, 2.3]), 1.25
                tief = hg / (np.tan(np.radians(e.grad)) - np.tan(np.radians(10.0))) / np.cos(np.radians(e.grad))
                if y1 - y0 < tief + 2.2 or x1 - x0 < breite + 2.0:
                    continue
                v = y0 + (y1 - y0) * r.uniform(0.18, 0.30)
                anz = int(np.clip((x1 - x0 - 1.5) // (breite + 1.6), 1, 3))
                anz = int(r.integers(1, anz + 1))
                for u in x0 + (x1 - x0) * (np.arange(anz) + 0.5) / anz:
                    if frei(e, 0.5).contains(shapely.box(u - breite / 2, v, u + breite / 2, v + tief)):
                        belegt[id(e)].append(gaube(A, netze[f"dach_{e.kind}"], e, u, v, breite, hg))
                        zaehl["Gauben"] += 1
        # ---- Schornsteine (Wohnhäuser; Gewerbe selten)
        if (wohn and r.random() < 0.8) or (gewerbe and r.random() < 0.25):
            stil = r.choice(["klinker", "putz", "dunkel"], p=[0.45, 0.3, 0.25])
            for nr in range(2 if grund > 170 and r.random() < 0.5 else 1):
                e = geneigt[min(nr, len(geneigt) - 1)]
                x0, y0, x1, y1 = e.poly.bounds
                for _ in range(6):
                    u, v = r.uniform(x0 + (x1 - x0) * 0.2, x1 - (x1 - x0) * 0.2), y0 + (y1 - y0) * r.uniform(0.62, 0.9)
                    if platz(e, u, v, (0.5, 0.6)):
                        schornstein(A, e, u, v, first, stil, r)
                        belegt[id(e)].append(shapely.box(u - 0.7, v - 0.8, u + 0.7, v + 0.8))
                        zaehl["Schornsteine"] += 1
                        break
        # ---- Dachfenster
        if wohn and r.random() < 0.38:
            e = geneigt[int(r.integers(0, min(2, len(geneigt))))]
            if 22 <= e.grad <= 58:
                x0, y0, x1, y1 = e.poly.bounds
                v = y0 + (y1 - y0) * r.uniform(0.35, 0.55)
                for u in x0 + (x1 - x0) * (np.arange(3) + 0.5) / 3 * 1.0:
                    if r.random() < 0.7 and platz(e, u, v, (0.6, 0.8)):
                        dachfenster(A, e, u, v)
                        belegt[id(e)].append(shapely.box(u - 0.6, v - 0.8, u + 0.6, v + 0.8))
                        zaehl["Dachfenster"] += 1
        # ---- Solar: nicht nach Norden, nicht in der Altstadt
        p = 0.0 if altstadt else 0.22 if wohn else 0.2 if scheune else 0.25
        if r.random() < p:
            sued = [e for e in geneigt if e.grad <= 52 and e.n[1] / max(np.hypot(e.n[0], e.n[1]), 1e-9) < 0.45
                    and e.flaeche > (22 if wohn else 60)]
            if sued:
                e = max(sued, key=lambda q: q.flaeche * (1.2 - 0.6 * q.n[1] / max(np.hypot(q.n[0], q.n[1]), 1e-9)))
                nmod = solar_geneigt(S, e, frei(e, 0.45), int(r.integers(14, 36)) if wohn else 240)
                zaehl["Solardächer"] += nmod > 0
                zaehl["Solarmodule"] += nmod
    if flach and (gewerbe or (wohn and grund > 220)):
        e = flach[0]
        # Achse = längste Kante des umschließenden Rechtecks
        rect = np.asarray(e.poly.minimum_rotated_rectangle.exterior.coords)
        k1, k2 = rect[1] - rect[0], rect[2] - rect[1]
        ax = k1 if np.linalg.norm(k1) >= np.linalg.norm(k2) else k2
        ax = ax / max(np.linalg.norm(ax), 1e-9)
        solar = not altstadt and e.flaeche > 250 and r.random() < 0.22
        if not solar:
            e.achse(ax)
        innen = e.poly.buffer(-2.2)
        if innen.is_empty:
            return
        x0, y0, x1, y1 = innen.bounds
        # ---- Aufzugs-/Treppenhauskopf
        if hoehe > 11 and e.flaeche > 140:
            for _ in range(6):
                u, v = r.uniform(x0, x1), r.uniform(y0, y1)
                if innen.contains(shapely.box(u - 1.5, v - 2.0, u + 1.5, v + 2.0)):
                    P = e.pt(np.array([-1.3, 1.3, 1.3, -1.3]) + u, np.array([-1.8, -1.8, 1.8, 1.8]) + v)
                    kasten(A, P[:, :2], P[:, 2] - 0.05, P[:, 2].max() + r.uniform(2.2, 2.9), "aufzug", "dunkel")
                    belegt[id(e)].append(shapely.box(u - 2.0, v - 2.5, u + 2.0, v + 2.5))
                    zaehl["Aufzugsköpfe"] += 1
                    break
        # ---- Lüftungsgeräte
        for _ in range(int(np.clip(e.flaeche / 380, 1, 6)) if gewerbe or hoehe > 11 else 0):
            for _ in range(4):
                u, v = r.uniform(x0, x1), r.uniform(y0, y1)
                b, t, h = r.uniform(1.2, 2.4), r.uniform(0.9, 1.4), r.uniform(0.8, 1.3)
                if frei(e, 2.0).contains(shapely.box(u - b / 2 - 0.3, v - t / 2 - 0.3, u + b / 2 + 0.3, v + t / 2 + 0.3)):
                    P = e.pt(np.array([-b, b, b, -b]) / 2 + u, np.array([-t, -t, t, t]) / 2 + v)
                    kasten(A, P[:, :2], P[:, 2] - 0.05, P[:, 2].max() + h, "luefter", "luefter_top")
                    belegt[id(e)].append(shapely.box(u - b / 2 - 0.6, v - t / 2 - 0.6, u + b / 2 + 0.6, v + t / 2 + 0.6))
                    zaehl["Lüftungsgeräte"] += 1
                    break
        if solar:
            nmod = solar_flach(S, e, frei(e, 1.8), r)
            zaehl["Solar-Flachdächer"] += nmod > 0
            zaehl["Solarmodule"] += nmod
        elif gewerbe and e.flaeche > 400 and r.random() < 0.5:
            # ---- Lichtkuppeln im Raster
            g = frei(e, 2.5)
            schritt = float(r.choice([6.0, 7.5, 9.0]))
            n = 0
            for u in np.arange(x0 + schritt / 2, x1, schritt):
                for v in np.arange(y0 + schritt / 2, y1, schritt * 1.4):
                    if n < 30 and g.contains(shapely.box(u - 1.0, v - 1.0, u + 1.0, v + 1.0)):
                        P = e.pt(np.array([-0.7, 0.7, 0.7, -0.7]) + u, np.array([-0.7, -0.7, 0.7, 0.7]) + v)
                        kasten(A, P[:, :2], P[:, 2] - 0.03, P[:, 2].max() + 0.32, "dunkel", "kuppel")
                        n += 1
            zaehl["Lichtkuppeln"] += n


# ---------------------------------------------------------------- Bau
_STRASSEN = None


def _strassen():
    global _STRASSEN
    if _STRASSEN is None:
        from roads import load_roads
        _STRASSEN = shapely.STRtree([w["line"] for w in load_roads()])
    return _STRASSEN


def bau_block(be_bn):
    """-> (be, bn, Zähler) ; schreibt build/dachaufbauten/dachaufbauten_<be>_<bn>.kn5 (oder nichts)."""
    import daecher
    import kn5_read
    import lod2
    from kn5 import KN5
    from scipy.spatial import cKDTree
    be, bn = be_bn
    src = BUILD / "kn5" / f"block_{be}_{bn}.kn5"
    zaehl = collections.Counter()
    if not src.exists():
        return be, bn, zaehl
    _, _, meshes, _ = kn5_read.read(src)
    je = collections.defaultdict(lambda: ([], []))               # (ke, kn) -> (Schwerpunkte UTM, kind)
    from config import ORIGIN_E, ORIGIN_N
    for m in meshes:
        mm = ROOF_RE.fullmatch(m["name"])
        if not mm:
            continue
        v = m["v"][:, :3][m["i"]].astype(np.float64).mean(1)     # AC-Schwerpunkte
        utm = np.column_stack([v[:, 0] + ORIGIN_E, ORIGIN_N - v[:, 2], v[:, 1] + 100.0])
        d = je[int(mm.group(2)), int(mm.group(3))]
        d[0].append(utm)
        d[1].append(np.full(len(utm), mm.group(1), "U24"))
    netze = collections.defaultdict(Netz)
    st = _strassen()
    for (ke, kn), (cs, ks) in sorted(je.items()):
        b = lod2.parse(ke, kn)
        if not len(b["roofs"]) or "func" not in b:
            continue
        cs, ks = np.vstack(cs), np.concatenate(ks)
        dist, j = cKDTree(cs).query(b["roofs"].mean(1))
        ok = dist < 0.06
        T, bid, kinds = b["roofs"][ok], b["roof_bid"][ok], ks[j[ok]]
        nb = len(b["centers"])
        zmin = np.full(nb, np.inf)
        if len(b["walls"]):
            np.minimum.at(zmin, b["wall_bid"], b["walls"][:, :, 2].min(1))
        nah = np.zeros(nb, bool)
        ii = st.query(shapely.points(b["centers"]), predicate="dwithin", distance=STRASSE_MAX)[0]
        nah[ii] = True
        order = np.argsort(bid, kind="stable")
        T, bid, kinds = T[order], bid[order], kinds[order]
        grenzen = np.flatnonzero(np.diff(bid)) + 1
        for a, e in zip(np.concatenate([[0], grenzen]), np.concatenate([grenzen, [len(bid)]])):
            g = int(bid[a])
            if not nah[g]:
                zaehl["zu weit von der Straße"] += 1
                continue
            Tg = T[a:e]                  # Ost-Stufe 2 endet an der Genauigkeitsgrenze (ost2_grenze.py)
            if Tg[:, :, 0].min() >= 495000 and Tg[:, :, 1].min() >= 5452000 and \
                    (Tg[:, :, 0].max() > 508750 or Tg[:, :, 1].max() > 5485998):
                zaehl["jenseits der Genauigkeitsgrenze"] += 1
                continue
            hoehe = float(T[a:e, :, 2].max() - zmin[g]) if np.isfinite(zmin[g]) else 0.0
            try:
                gebaeude(netze, T[a:e], kinds[a:e], str(b["func"][g]), b["centers"][g], hoehe, zaehl)
            except shapely.errors.GEOSException:
                zaehl["Geometriefehler"] += 1
            zaehl["Gebäude"] += 1
    ziel = AUSGABE / f"dachaufbauten_{be}_{bn}.kn5"
    if not any(M.V for M in netze.values()):
        ziel.unlink(missing_ok=True)                             # nur eigene Ausgabe
        return be, bn, zaehl
    k = KN5(f"dachaufbauten_{be}_{bn}")
    pr = {"ksAmbient": 0.4, "ksDiffuse": 0.42, "ksSpecular": 0.04, "ksSpecularEXP": 12.0, "ksEmissive": (0.0, 0.0, 0.0),
          "ksAlphaRef": 0.0}
    for name, M in sorted(netze.items()):
        if not M.V:
            continue
        if name == "da_atlas":
            k.add_texture("da_atlas.dds", atlas())
            k.add_material(name, "ksPerPixel", pr, {"txDiffuse": "da_atlas.dds"})
        elif name == "da_solar":
            k.add_texture("da_solar.dds", solar_tex())
            k.add_material(name, "ksPerPixel", dict(pr, ksAmbient=0.3, ksDiffuse=0.3, ksSpecular=0.35, ksSpecularEXP=60.0),
                           {"txDiffuse": "da_solar.dds"})
        else:                                                    # Gaubendach: Ziegel wie das Haus (daecher.py)
            daecher.material(k, name[len("dach_"):])
        V, N, T, UV = M.mesh()
        k.add_mesh(f"da_{name}", V, T, name, normals=N, uv=UV, cast_shadows=False, lod_out=LOD, group=f"da_{name}")
        zaehl["Dreiecke"] += len(T)
    k.flush_groups(cell=ZELLE)
    k.write(ziel)
    return be, bn, zaehl


def build(nur=None):
    from multiprocessing import Pool
    AUSGABE.mkdir(parents=True, exist_ok=True)
    bl = [nur] if nur else sorted(set(tiles_2km()))
    ges = collections.Counter()
    if nur:
        erg = [bau_block(nur)]
    else:
        with Pool(6) as p:
            erg = p.map(bau_block, bl, chunksize=4)
    for be, bn, z in erg:
        ges.update(z)
    print(f"{len(list(AUSGABE.glob('dachaufbauten_*.kn5')))} Blockdateien in {AUSGABE}")
    for k_, v in ges.most_common():
        print(f"  {k_:26s} {v:,}")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        build((int(sys.argv[1]), int(sys.argv[2])))
    else:
        build()
