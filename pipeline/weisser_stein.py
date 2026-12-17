"""Weißer Stein (Dossenheim): Fahrstraße, Parkplatz, Aussichtsturm, Biergarten -> build/weisser_stein.kn5

Befund vor dem Umbau (build/perf/weisser_stein/, Bestandsaufnahme 14.12.):
  * Die Fahrstraße Hauptweg / Am Weißen Stein (OSM unclassified, Asphalt, 5,2 km ab Dossenheim) war im Spiel eine
    INSEL: 477 m Lücke im Wald (OSM 603955532 + 1305839946, nördlich N 5477,5 nicht extrahiert), am Gipfel fehlten die
    letzten 40 m bis zum Parkplatz (621416856, 506411989), und unten in Dossenheim fehlte der Anschluss über
    Talstraße/Wilhelmstraße (296727563, 26992114, 44829817) an die Neubergstraße (-> B 3).
  * Breite 5,8 m mit Mittel- und Randlinien (DLM fsz=1, OSM lane_markings=no -> im Original einspurig ohne Linien).
  * Parkplatz (OSM 506286008) nur Gras, Aussichtsturm = LoD2-Klotz 4,9 x 4,9 m mit Zeltdach, kein Umfeld.
  * Fernmeldeturm (108 m) steht schon als Drehkörper in tuerme.py, der 38-m-Mast als LoD2 – hier nichts zu tun.

Schalter (AKTIV = False -> alles wie vorher; Einzelschalter wirken nur bei AKTIV):
  LUECKE                Lückenschluss Hauptweg + Gipfelzufahrt (roads.load_roads -> road_changes)
  ANSCHLUSS_DOSSENHEIM  Talstraße/Wilhelmstraße bis Neubergstraße (Block 475_5476 + 477_5476)
  BREITE                feste Breite der ganzen Bergstraße (None = Klasse, 5,8 m); 5,0 m -> keine Linien (markings < 5,5)
  PARKPLATZ             befestigte Fläche mit Straßenphysik (build._paved_extra_for), baumfrei (build_trees)
  TURM                  eigenes Turmmodell, LoD2-Klotz entfällt (build.add_buildings -> lod2_mask)
  AUSSTATTUNG           Biergarten, Laternen (ohne Licht), Fahrradständer, Wegweiser, Poller, Randsteine, Bänke
  MARKIERUNG            Parkstände (weiße Linien)  – ANNAHME, im Luftbild nicht erkennbar (OSM: surface=compacted)
  LEITPFOSTEN           alle 50 m beidseitig an der Bergstraße außerorts (signs.py setzt an unclassified keine)
  ANBAU                 eingeschossiger Flachdach-Anbau der Gaststätte (OSM-Umriss ohne LoD2) – Höhe GESCHÄTZT, aus

Maße und Quellen: siehe Konstanten unten (LoD2 = amtlich, OSM, Luftbild DOP 0,5 m; GESCHÄTZT = ohne Quelle).
Keine Schrift, Logos, Ziffern, Wappen; alle Texturen gezeichnet (PIL/numpy).

    python weisser_stein.py            -> build/weisser_stein.kn5 (nur bei AKTIV; Höhen aus build/kn5/block_479_5476.kn5)
    python weisser_stein.py probe      -> build/perf/weisser_stein/weisser_stein_probe.kn5 + Prüfung (AKTIV erzwungen)
Daten © OpenStreetMap-Mitwirkende (ODbL), LoD2/DGM © LGL BW.
"""
import os
import sys

import numpy as np
import shapely

from config import BUILD

AKTIV = True  # dauerhaft an; vorher Umgebungsvariable WEISSER_STEIN  # Standard aus; zum Bau hier True setzen (oder WEISSER_STEIN=1)
LUECKE = True
ANSCHLUSS_DOSSENHEIM = True
BREITE = 5.0
PARKPLATZ = True
TURM = True
AUSSTATTUNG = True
MARKIERUNG = True
LEITPFOSTEN = True
ANBAU = False

OUT = BUILD / "weisser_stein.kn5"
PROBE = BUILD / "perf" / "weisser_stein" / "weisser_stein_probe.kn5"
BLOCK = (479, 5476)                                     # Gipfel liegt im 2-km-Block 479_5476 (1-km-Kachel 479_5477)

# ---------------------------------------------------------------- Straßen
# Bergstraße Dossenheim (Talstraße) -> Gipfel, wie in load_roads (DLM/OSM-IDs)
BERGSTRASSE = [514539418, 666474172, 514539417, 28913288, 666474174, 665990218, 666471606,   # Hauptweg unten
               603955532, 1305839946,                                                          # Lücke (neu)
               603955533, 37565400,                                                            # Hauptweg oben, Am Weißen Stein
               621416856, 506411989]                                                           # Gipfelzufahrt (neu)
NEU_LUECKE = [603955532, 1305839946, 621416856, 506411989]
NEU_DOSSENHEIM = [296727563, 26992114, 44829817]       # Talstraße, Talstraße, Wilhelmstraße (residential, Klassenbreite)
# die Wilhelmstraße endete an der Neubergstraße (Knoten 262447756) blind – Replay 15:25 fuhr geradeaus weiter und stand
# an der Schulstraße. Es fehlten 30612379 (Neubergstraße -> Schulstraße, bindet auch das tote Ende der Oberen
# Beintstraße 313357019 an) und 1341238409 (Schulstraße -> Heidelberger Straße 298492987). Beide residential.
NEU_DOSSENHEIM += [30612379, 1341238409]
GIPFEL_W = 4.5                                          # m, die zwei kurzen Gipfelstücke (Parkplatzzufahrt)
DOSSENHEIM_W = 5.0                                      # m, Talstraße/Wilhelmstraße (enge Ortsstraße, sonst 5,6)
# Talstraße im Mühltal: die OSM-Achse liegt zwischen E 477090 und 477290 an den Hausfronten der Südzeile (LoD2 und
# Luftbild DOP 0,5 m stimmen überein, Straßenmitte rund 4–5 m weiter nördlich) -> Achse dort nach Norden; bei E 476960
# steht ein Nebengebäude 1,0 m neben der Achse (Nordseite frei 1,5 m, Südseite > 6 m) -> dort 2,5 m nach Süden.
TAL_SHIFT = [(4.0, 477090.0, 477290.0, 40.0), (-2.5, 476948.0, 476968.0, 20.0)]   # (Versatz m +links/Nord, von E, bis E, Übergang m)
# Wilhelmstraße im alten Ortskern, Hauswände (Block 475_5476) quer zur OSM-Achse gemessen (build/perf/dossenheim/
# hausabstand.py): 1341238409 E 476527–476553 Nordwand 1,8–2,8 m / Süd 5,2–7,4 m -> 1,5 m nach Süden;
# 30612379 E 476760–476793 Südwand 2,6–3,4 m / Nord 4,4–6,1 m -> 1,0 m nach Norden. Beide Wege laufen West -> Ost.
VERSATZ = {296727563: TAL_SHIFT,
           1341238409: [(-1.5, 476527.0, 476553.0, 5.0)],
           30612379: [(1.0, 476760.0, 476793.0, 5.0)]}


def _talstrasse(xy, nodes, shift=None, wid=296727563):
    """Achse verdichten (5 m) und im Bereich TAL_SHIFT (bzw. shift) nach links (Norden) versetzen; Endknoten bleiben."""
    shift = TAL_SHIFT if shift is None else shift
    L = shapely.segmentize(shapely.LineString(xy), 5.0)
    P = np.asarray(L.coords)[:, :2]
    old = {tuple(np.round(q, 3)): n for q, n in zip(np.asarray(xy)[:, :2], nodes)}
    nn = []
    for k, q in enumerate(P):
        nn.append(old.get(tuple(np.round(q, 3)), -(9 * 10 ** 14) - (0 if wid == 296727563 else wid % 10 ** 6 * 1000) - k))   # je Weg eigene Ersatz-IDs
    t = np.gradient(P, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    off = np.zeros(len(P))
    for d, e0, e1, tp in shift:
        f = np.clip(np.minimum((P[:, 0] - (e0 - tp)) / tp, ((e1 + tp) - P[:, 0]) / tp), 0, 1)
        off += d * f * f * (3 - 2 * f)
    off[0] = off[-1] = 0.0
    return P + n * off[:, None], nn


def _aktiv():
    return AKTIV


def road_changes(roads):
    """Aufruf aus roads.load_roads: Breite der Bergstraße setzen, fehlende Wege anhängen -> Liste neuer Wege."""
    if not _aktiv():
        return []
    import weisser_stein_osm as O
    if BREITE:
        for r in roads:
            if r["id"] in BERGSTRASSE:
                r["brf"], r["width"] = None, BREITE
    have = {r["id"] for r in roads}
    ids = (NEU_LUECKE if LUECKE else []) + (NEU_DOSSENHEIM if ANSCHLUSS_DOSSENHEIM else [])
    out = []
    for i in ids:
        if i in have:
            continue
        w = O.WEGE[i]
        if i in (621416856, 506411989):
            width = GIPFEL_W
        elif i in BERGSTRASSE:
            width = BREITE
        else:
            width = DOSSENHEIM_W
        xy, nodes = np.array(w["xy"], float), list(w["nodes"])
        if VERSATZ.get(i):                                      # auch Wilhelmstraße (vorher nur Talstraße)
            xy, nodes = _talstrasse(xy, nodes, VERSATZ[i], i)
        out.append(dict(id=i, hw=w["hw"], xy=xy, nodes=nodes, name=w["name"], ref="",
                        lanes=None, width=width, oneway=w["oneway"], bridge=False, tunnel=False, layer=0,
                        surface=w["surface"], junction="", brf=None, fsz=1 if i in BERGSTRASSE else None))
    return out


# ---------------------------------------------------------------- Lagen (UTM32)
# Aussichtsturm, LoD2 479_5477 Gebäude 4 (amtlich): Grundriss 4,90 x 4,90 m, um 9,2° gedreht, Fuß 547,92 m,
# Traufe 569,10 m (+21,2 m), Zeltdachspitze 571,61 m (+23,7 m). OSM 1952575099: height 23, Baujahr 1906.
TURM_ECKEN = np.array([[479926.84, 5477867.29], [479931.68, 5477868.07], [479930.90, 5477872.91], [479926.06, 5477872.13]])
TURM_FUSS, TURM_TRAUFE, TURM_SPITZE = 547.92, 569.10, 571.61
# GESCHÄTZT (Luftbild: Dach erscheint 10–12 m breit, Schatten/Neigung verfälschen): umlaufende Aussichtsgalerie auf
# Konsolen unter weit auskragendem, unten abgeknicktem Zeltdach (OSM roof:shape=quadruple_saltbox).
GALERIE_Z = 17.6            # m über Fuß, Boden der Galerie
GALERIE_A = 1.6             # m Auskragung über die Turmwand
GELAENDER_H = 1.1
DACH_A = 2.1                # m Traufüberstand des Knickdachs über die Wand
DACH_KNICK_Z = 20.2         # m: Traufe des Überstands; an der Wand (21,2 m, LoD2) beginnt das steile Zeltdach

TURM_VORPLATZ = 2.5         # m Fußgängerfläche um den Turm (nicht befahrbar, gepflastert, mit Randstein) – Entwurf

LOD_TURM, LOD_HAUS, LOD_KLEIN, LOD_BODEN = 4000.0, 1500.0, 250.0, 350.0


def _flaeche(name):
    import weisser_stein_osm as O
    return np.array(O.FLAECHEN[name][1], float)


def _turm_poly():
    return shapely.Polygon(TURM_ECKEN)


# Zusätzlicher Parkstreifen südlich des OSM-Parkplatzes (Luftbild DOP: geparkte Autos E 479926–479948, N 5477847–5477855)
SUEDSTREIFEN = [(479922.0, 5477852.0), (479928.4, 5477855.5), (479939.7, 5477854.9), (479944.0, 5477857.8),
                (479948.5, 5477861.2), (479954.0, 5477852.0), (479951.0, 5477845.5), (479936.0, 5477846.0), (479926.0, 5477847.0)]


def paved():
    """Befestigte Gipfelfläche (Parkplatz OSM 506286008 + Südstreifen), ohne Turm, Gaststätte und Schuppen."""
    if not (_aktiv() and PARKPLATZ):
        return shapely.Polygon()
    g = shapely.union_all([shapely.Polygon(_flaeche("parkplatz")).buffer(0.3), shapely.Polygon(SUEDSTREIFEN)])
    weg = shapely.union_all([_turm_poly().buffer(TURM_VORPLATZ), shapely.Polygon(_flaeche("gaststaette")).buffer(0.4),
                             shapely.Polygon(_flaeche("schuppen2")).buffer(0.4),
                             shapely.Polygon(_flaeche("fahrradstaender")).buffer(0.6)])   # Bügel stehen auf einer Insel
    g = shapely.make_valid(g.difference(weg))
    return shapely.set_precision(g, 0.01)


# Biergarten östlich der Gaststätte (OSM amenity=biergarten 2449678126 bei E 479984 N 5477894; Fläche zwischen Haus,
# Gartenzaun 184745892, Teich und Schuppen nach Luftbild)
BIERGARTEN = [(479976.5, 5477873.5), (479994.0, 5477873.5), (479994.0, 5477888.5), (479993.0, 5477899.0),
              (479976.5, 5477899.0)]


def frei_flaeche():
    """Baumfreie Fläche (build_trees): Parkplatz + Biergarten (+2 m). Leer, wenn aus."""
    if not _aktiv():
        return shapely.Polygon()
    parts = [paved().buffer(2.0)] if PARKPLATZ else []
    if AUSSTATTUNG:
        parts.append(shapely.Polygon(BIERGARTEN).buffer(1.5))
    if TURM:
        parts.append(_turm_poly().buffer(5.0))                 # Dach/Galerie frei von Baumkronen
    return shapely.union_all(parts) if parts else shapely.Polygon()


def lod2_mask(ke, kn, c):
    """LoD2-Turmklotz entfällt (eigenes Modell) – Aufruf aus build.add_buildings."""
    c = np.asarray(c, float)
    m = np.zeros(len(c), bool)
    if _aktiv() and TURM and (ke, kn) == (479, 5477) and len(c):
        m |= np.hypot(c[:, 0] - 479928.9, c[:, 1] - 5477870.1) < 2.0
    return m


# ---------------------------------------------------------------- Texturen (gezeichnet)
def _korn(S, seed, sig=1.2):
    from scipy import ndimage
    r = np.random.default_rng(seed)
    k = ndimage.gaussian_filter(r.random((S, S)), sig, mode="wrap")
    return (k - k.mean()) / (k.std() + 1e-9)


def _tex_quader(S=512, seed=3):
    """Rotes Sandstein-Quadermauerwerk (Odenwälder Buntsandstein – Farbe GESCHÄTZT): Kachel 4 x 4 m,
    Schichthöhe 0,40 m, Steinlängen 0,6–1,3 m, helle Kalkfugen."""
    r = np.random.default_rng(seed)
    img = np.zeros((S, S, 3), np.float32)
    rows = 10
    h = S / rows
    pal = np.array([(150, 92, 74), (162, 104, 82), (140, 86, 72), (170, 116, 92), (146, 98, 84), (132, 82, 70)], np.float32)
    for i in range(rows):
        y0, y1 = int(i * h), int((i + 1) * h)
        x = -r.uniform(0, 0.2) * S
        while x < S:
            L = r.uniform(0.15, 0.32) * S
            c = pal[r.integers(len(pal))] * r.uniform(0.9, 1.08)
            xa, xb = int(max(x, 0)), int(min(x + L, S))
            img[y0:y1, xa:xb] = c
            img[y0:y1, max(xb - 3, 0):xb] = (196, 184, 168)                  # Stoßfuge
            x += L
        img[y0:y0 + 3] = (196, 184, 168)                                     # Lagerfuge
        img[y0 + 3:y0 + 5] *= 1.08
        img[y1 - 3:y1] *= 0.86
    img *= (1 + 0.08 * _korn(S, seed + 1)[..., None]) * (1 + 0.06 * _korn(S, seed + 2, 30)[..., None])
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_ziegel(S=512):
    """Biberschwanz-/Flachziegel rotbraun (Luftbild: rotbraunes Dach), Kachel 3 x 3 m."""
    r = np.random.default_rng(7)
    img = np.zeros((S, S, 3), np.float32)
    rows, cols = 18, 16
    h, w = S / rows, S / cols
    for i in range(rows):
        off = (i % 2) * w / 2
        for j in range(cols + 1):
            x0 = int(j * w - off)
            c = np.array([150, 70, 52], np.float32) * r.uniform(0.82, 1.1)
            img[int(i * h):int((i + 1) * h), max(x0, 0):max(min(int(x0 + w), S), 0)] = c
            img[int(i * h):int((i + 1) * h), max(x0, 0):max(min(x0 + 2, S), 0)] *= 0.6
        img[int((i + 1) * h) - 3:int((i + 1) * h)] *= 0.55
    img *= (1 + 0.07 * _korn(S, 8)[..., None])
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_holz(S=256, col=(118, 84, 56)):
    r = np.random.default_rng(11)
    img = np.zeros((S, S, 3), np.float32)
    img[:] = col
    from scipy import ndimage
    f = ndimage.gaussian_filter(r.random((S, S)), (0.6, 18), mode="wrap")
    img *= (0.85 + 0.3 * (f - f.min()) / (f.max() - f.min() + 1e-9))[..., None]
    for x in range(0, S, S // 8):
        img[:, x:x + 2] *= 0.6                                               # Brettfugen
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_kies(S=256, col=(176, 166, 146)):
    img = np.zeros((S, S, 3), np.float32)
    img[:] = col
    img *= (1 + 0.12 * _korn(S, 21, 0.7)[..., None]) * (1 + 0.05 * _korn(S, 22, 12)[..., None])
    return np.clip(img, 0, 255).astype(np.uint8)


FARBEN = {"ws_holz_dunkel": (70, 52, 38), "ws_metall": (150, 154, 158), "ws_anthrazit": (52, 56, 60),
          "ws_lampenglas": (226, 222, 196), "ws_weiss": (236, 236, 230), "ws_stoff": (232, 226, 210),
          "ws_beton": (168, 166, 160), "ws_fenster": (34, 38, 44), "ws_tuer": (86, 58, 40), "ws_rot": (190, 40, 36),
          "ws_putz": (226, 220, 206), "ws_dach_flach": (120, 122, 124)}
BILDER = {"ws_quader": _tex_quader, "ws_ziegel": _tex_ziegel, "ws_holz": _tex_holz, "ws_kies": _tex_kies}


# ---------------------------------------------------------------- Geometrie
class Netz:
    """Dreiecke je (Meshname, Material) in UTM + Höhe, beidseitig, mit Flächennormalen."""

    def __init__(self):
        self.parts = {}

    def tri(self, name, mat, P, uv=None, beidseitig=True):
        P = np.asarray(P, float).reshape(-1, 3, 3)
        uv = np.zeros((len(P), 3, 2)) if uv is None else np.asarray(uv, float).reshape(-1, 3, 2)
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        g = self.parts.setdefault((name, mat), [[], [], []])
        g[0].append(P); g[1].append(uv); g[2].append(np.repeat(n[:, None], 3, 1))
        if beidseitig:
            g[0].append(P[:, ::-1]); g[1].append(uv[:, ::-1]); g[2].append(np.repeat(-n[:, None], 3, 1))

    def quad(self, name, mat, p, uv=None, beidseitig=True):
        p = np.asarray(p, float)
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float) if uv is None else np.asarray(uv, float)
        self.tri(name, mat, [p[0], p[1], p[2], p[0], p[2], p[3]], [uv[0], uv[1], uv[2], uv[0], uv[2], uv[3]], beidseitig)

    def wand(self, name, mat, a, b, z0, z1, tw=4.0, th=4.0, beidseitig=True, za=None, zb=None):
        """Senkrechte Wand a->b (UTM 2D); optional andere Fußhöhen je Ende (za, zb)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        za = z0 if za is None else za
        zb = z0 if zb is None else zb
        self.quad(name, mat, [[*a, za], [*b, zb], [*b, z1], [*a, z1]],
                  [[0, -za / th], [L / tw, -zb / th], [L / tw, -z1 / th], [0, -z1 / th]], beidseitig)

    def kasten(self, name, mat, c, u, a, b, z0, z1, tw=1.0, deckel=True, boden=False, beidseitig=False):
        """Quader um Mittelpunkt c, Achse u (2D-Einheitsvektor), halbe Länge a, halbe Breite b, z0..z1."""
        c, u = np.asarray(c, float), np.asarray(u, float)
        v = np.array([-u[1], u[0]])
        E = [c - u * a - v * b, c + u * a - v * b, c + u * a + v * b, c - u * a + v * b]
        for i in range(4):
            self.wand(name, mat, E[i], E[(i + 1) % 4], z0, z1, tw, tw, beidseitig)
        if deckel:
            self.quad(name, mat, [[*e, z1] for e in E], [[0, 0], [2 * a / tw, 0], [2 * a / tw, 2 * b / tw], [0, 2 * b / tw]], beidseitig)
        if boden:
            self.quad(name, mat, [[*e, z0] for e in E[::-1]], None, beidseitig)
        return E

    def zylinder(self, name, mat, c, r0, r1, z0, z1, seg=8, deckel=True):
        w = np.linspace(0, 2 * np.pi, seg + 1)
        for j in range(seg):
            p0 = np.array([np.cos(w[j]), np.sin(w[j])]); p1 = np.array([np.cos(w[j + 1]), np.sin(w[j + 1])])
            self.quad(name, mat, [[*(c + p0 * r0), z0], [*(c + p1 * r0), z0], [*(c + p1 * r1), z1], [*(c + p0 * r1), z1]],
                      [[j / seg, 0], [(j + 1) / seg, 0], [(j + 1) / seg, 1], [j / seg, 1]], beidseitig=False)
            if deckel:
                self.tri(name, mat, [[*c, z1], [*(c + p0 * r1), z1], [*(c + p1 * r1), z1]], beidseitig=False)

    def stab(self, name, mat, p, q, d):
        """Vierkantstab von p nach q (3D), Kantenlänge d."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        t = (q - p) / max(np.linalg.norm(q - p), 1e-9)
        a = np.cross(t, [0, 0, 1.0]) if abs(t[2]) < 0.9 else np.cross(t, [1.0, 0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(t, a)
        e = [(a + b) * d / 2, (a - b) * d / 2, (-a - b) * d / 2, (-a + b) * d / 2]
        for i in range(4):
            j = (i + 1) % 4
            self.quad(name, mat, [p + e[i], p + e[j], q + e[j], q + e[i]], beidseitig=False)


# ---------------------------------------------------------------- Boden
class Boden:
    """Höhe des gebauten Bodens (oberste Fläche aus 1ROAD/1GRASS/1DIRT des Blocks), sonst DGM."""

    def __init__(self, kn5_path, box=(479880, 5477820, 480020, 5477930)):
        from shapely.strtree import STRtree
        import kn5_read
        self.T = np.zeros((0, 3, 3))
        self.quelle = "DGM"
        if kn5_path and os.path.exists(kn5_path):
            _, _, meshes, _ = kn5_read.read(kn5_path)
            out = []
            for m in meshes:
                if not m["name"].startswith(("1ROAD", "1GRASS", "1DIRT", "1SAND")):
                    continue
                v = m["v"][:, :3].astype(float)
                P = np.stack([v[:, 0] + 476000, -v[:, 2] + 5469000, v[:, 1] + 100], 1)
                T = P[m["i"].astype(int)]
                c = T.mean(1)
                s = (c[:, 0] > box[0]) & (c[:, 0] < box[2]) & (c[:, 1] > box[1]) & (c[:, 1] < box[3])
                out.append(T[s])
            if out:
                self.T = np.vstack(out)
                self.quelle = os.path.basename(kn5_path)
        self.tree = STRtree([shapely.Polygon(t[:, :2]) for t in self.T]) if len(self.T) else None

    def z(self, x, y):
        best = np.nan
        if self.tree is not None:
            for i in self.tree.query(shapely.Point(x, y)):
                t = self.T[i]
                M = np.array([t[1, :2] - t[0, :2], t[2, :2] - t[0, :2]]).T
                if abs(np.linalg.det(M)) < 1e-9:
                    continue
                l = np.linalg.solve(M, np.array([x, y]) - t[0, :2])
                if l.min() >= -1e-6 and l.sum() <= 1 + 1e-6:
                    z = t[0, 2] + l[0] * (t[1, 2] - t[0, 2]) + l[1] * (t[2, 2] - t[0, 2])
                    best = z if np.isnan(best) else max(best, z)
        if np.isnan(best):
            from geo import sample
            best = float(sample(np.array([x]), np.array([y]))[0])
        return float(best)

    def zmin(self, pts):
        return min(self.z(*p) for p in pts)

    def zmax(self, pts):
        return max(self.z(*p) for p in pts)


# ---------------------------------------------------------------- Aussichtsturm
def _turm(m, B, stat):
    E = TURM_ECKEN
    c = E.mean(0)
    u = (E[1] - E[0]) / np.linalg.norm(E[1] - E[0])
    v = np.array([-u[1], u[0]])
    s = float(np.linalg.norm(E[1] - E[0])) / 2                       # 2,45 m
    zg = B.zmin(E)
    z0 = min(zg, TURM_FUSS) - 0.6                                    # Schürze unter den Boden
    zf = TURM_FUSS
    stat["turm_boden"] = (round(B.zmin(E), 2), round(B.zmax(E), 2), TURM_FUSS)
    zt = TURM_TRAUFE
    # Sockel (0,8 m, 0,15 m vorspringend) + Schaft
    m.kasten("ws_turm", "ws_quader", c, u, s + 0.15, s + 0.15, z0, zf + 0.8, tw=4.0, deckel=True)
    for i in range(4):
        m.wand("ws_turm", "ws_quader", E[i], E[(i + 1) % 4], zf + 0.8, zt, 4.0, 4.0, beidseitig=False)
    # Gurtgesims unter der Galerie + Kranzgesims
    for zz, d in ((zf + GALERIE_Z - 0.35, 0.12), (zt - 0.3, 0.10)):
        m.kasten("ws_turm", "ws_quader", c, u, s + d, s + d, zz, zz + 0.3, tw=4.0)
    # Tür (Ostseite zum Parkplatz/Gaststätte, Lage GESCHÄTZT), Rundbogen angedeutet
    a, b = E[1], E[2]
    t = (b - a) / np.linalg.norm(b - a)
    n_out = np.array([t[1], -t[0]])
    mid = (a + b) / 2 + n_out * 0.03
    for k in range(5):
        w0, w1 = np.pi * k / 5, np.pi * (k + 1) / 5
        p0 = mid + t * 0.6 * np.cos(w0); p1 = mid + t * 0.6 * np.cos(w1)
        m.tri("ws_turm_fenster", "ws_tuer", [[*mid, zf + 1.9], [*p0, zf + 1.9 + 0.5 * np.sin(w0)], [*p1, zf + 1.9 + 0.5 * np.sin(w1)]])
    m.quad("ws_turm_fenster", "ws_tuer", [[*(mid - t * 0.6), zf + 0.05], [*(mid + t * 0.6), zf + 0.05],
                                         [*(mid + t * 0.6), zf + 1.9], [*(mid - t * 0.6), zf + 1.9]])
    # Schlitzfenster: je Seite und Geschoss eines, versetzt (7 Geschosse laut OSM building:levels; Lage GESCHÄTZT)
    for i in range(4):
        a, b = E[i], E[(i + 1) % 4]
        t = (b - a) / np.linalg.norm(b - a)
        n_out = np.array([t[1], -t[0]])
        for k, zz in enumerate(np.arange(3.6, GALERIE_Z - 1.5, 2.9)):
            if i == 1 and zz < 3.0:
                continue
            p = (a + b) / 2 + t * (0.6 if (k + i) % 2 else -0.6) + n_out * 0.03
            m.quad("ws_turm_fenster", "ws_fenster", [[*(p - t * 0.22), zf + zz], [*(p + t * 0.22), zf + zz],
                                                    [*(p + t * 0.22), zf + zz + 1.1], [*(p - t * 0.22), zf + zz + 1.1]])
        # Aussichtsstube oben: zwei Fenster je Seite zwischen Galerie und Traufe
        for f in (-0.9, 0.9):
            p = (a + b) / 2 + t * f + n_out * 0.03
            m.quad("ws_turm_fenster", "ws_fenster", [[*(p - t * 0.5), zf + GALERIE_Z + 0.5], [*(p + t * 0.5), zf + GALERIE_Z + 0.5],
                                                    [*(p + t * 0.5), zt - 0.6], [*(p - t * 0.5), zt - 0.6]])
    # Galerie: Bodenplatte (Holz), Konsolen, Geländer, Dachstützen
    zg_ = zf + GALERIE_Z
    m.kasten("ws_turm_galerie", "ws_holz", c, u, s + GALERIE_A, s + GALERIE_A, zg_ - 0.18, zg_, tw=2.0, boden=True)
    for i in range(4):
        a, b = E[i], E[(i + 1) % 4]
        t = (b - a) / np.linalg.norm(b - a)
        n_out = np.array([t[1], -t[0]])
        for f in np.linspace(-s + 0.4, s - 0.4, 3):                 # Steinkonsolen
            p = (a + b) / 2 + t * f
            m.stab("ws_turm", "ws_quader", [*p, zg_ - 1.3], [*(p + n_out * (GALERIE_A - 0.2)), zg_ - 0.18], 0.3)
    R = s + GALERIE_A - 0.08
    ring = [c - u * R - v * R, c + u * R - v * R, c + u * R + v * R, c - u * R + v * R]
    for i in range(4):
        a, b = ring[i], ring[(i + 1) % 4]
        L = np.linalg.norm(b - a)
        n = int(np.ceil(L / 1.1))
        for k in range(n + 1):
            p = a + (b - a) * k / n
            m.stab("ws_turm_galerie", "ws_holz_dunkel", [*p, zg_], [*p, zg_ + GELAENDER_H], 0.08)
        for zz, d in ((GELAENDER_H, 0.1), (GELAENDER_H * 0.5, 0.06)):
            m.stab("ws_turm_galerie", "ws_holz_dunkel", [*a, zg_ + zz], [*b, zg_ + zz], d)
        for f in (0.0, 0.5):                                         # Dachstützen an Ecken und Seitenmitte
            p = a + (b - a) * f
            m.stab("ws_turm_galerie", "ws_holz_dunkel", [*p, zg_], [*p, zf + DACH_KNICK_Z], 0.16)
    # Knickdach: flacher Überstand (Traufe zf+DACH_KNICK_Z, Abstand s+DACH_A) bis Wandkrone (zt), dann Zeltdach zur Spitze
    Ra = s + DACH_A
    au = [c - u * Ra - v * Ra, c + u * Ra - v * Ra, c + u * Ra + v * Ra, c - u * Ra + v * Ra]
    inn = [c - u * s - v * s, c + u * s - v * s, c + u * s + v * s, c - u * s + v * s]
    spitze = np.array([*c, TURM_SPITZE])
    for i in range(4):
        j = (i + 1) % 4
        za = zf + DACH_KNICK_Z
        m.quad("ws_turm_dach", "ws_ziegel", [[*au[i], za], [*au[j], za], [*inn[j], zt], [*inn[i], zt]],
               [[0, 0], [2 * Ra / 3, 0], [2 * Ra / 3 - DACH_A / 3, 0.8], [DACH_A / 3, 0.8]])
        m.tri("ws_turm_dach", "ws_ziegel", [[*inn[i], zt], [*inn[j], zt], spitze], [[0, 0], [2 * s / 3, 0], [s / 3, 1.1]])
        m.wand("ws_turm_dach", "ws_holz_dunkel", au[i], au[j], za - 0.25, za, 3.0, 3.0)      # Traufbrett
    m.zylinder("ws_turm_dach", "ws_anthrazit", c, 0.05, 0.03, TURM_SPITZE, TURM_SPITZE + 1.4, seg=6)   # Spitzstange
    # Kollision: Schaft bis 4 m (einfacher Körper)
    m.kasten("1WALL_ws_turm", "ws_quader", c, u, s + 0.15, s + 0.15, z0, zf + 4.0, tw=4.0, deckel=False, beidseitig=False)


# ---------------------------------------------------------------- Ausstattung
def _garnitur(m, B, p, u):
    """Bierzeltgarnitur: Tisch 2,2 x 0,5 m (0,77 m), zwei Bänke 2,2 x 0,25 m (0,47 m), Holz auf dunklen Klappbeinen."""
    v = np.array([-u[1], u[0]])
    z = B.z(*p)
    m.kasten("ws_biergarten", "ws_holz", p, u, 1.1, 0.25, z + 0.73, z + 0.77, tw=2.0, boden=True)
    for off, h in ((0.0, 0.73), (0.62, 0.43), (-0.62, 0.43)):
        q = p + v * off
        if off:
            m.kasten("ws_biergarten", "ws_holz", q, u, 1.1, 0.125, z + h, z + h + 0.04, tw=2.0, boden=True)
        for e in (-0.85, 0.85):
            f = q + u * e
            m.stab("ws_biergarten", "ws_anthrazit", [*(f - v * 0.1), z - 0.05], [*(f + v * 0.1), z + h], 0.035)
            m.stab("ws_biergarten", "ws_anthrazit", [*(f + v * 0.1), z - 0.05], [*(f - v * 0.1), z + h], 0.035)


def _schirm(m, B, p, r=1.6):
    z = B.z(*p)
    m.zylinder("ws_biergarten", "ws_holz_dunkel", p, 0.025, 0.025, z - 0.1, z + 2.45, seg=6, deckel=False)
    w = np.linspace(0, 2 * np.pi, 9)
    for j in range(8):
        a = p + r * np.array([np.cos(w[j]), np.sin(w[j])]); b = p + r * np.array([np.cos(w[j + 1]), np.sin(w[j + 1])])
        m.tri("ws_schirme", "ws_stoff", [[*p, z + 2.55], [*a, z + 2.05], [*b, z + 2.05]])


def _laterne(m, B, p):
    """Mastleuchte im Laternenstil (Optik, keine Lichtquelle): Mast 3,6 m anthrazit, Glaskörper 0,35 m."""
    z = B.z(*p)
    m.zylinder("ws_laternen", "ws_anthrazit", p, 0.09, 0.06, z - 0.2, z + 3.6, seg=8)
    m.zylinder("ws_laternen", "ws_lampenglas", p, 0.14, 0.2, z + 3.6, z + 4.05, seg=6, deckel=False)
    m.zylinder("ws_laternen", "ws_anthrazit", p, 0.24, 0.02, z + 4.05, z + 4.3, seg=6)


def _wegweiser(m, B, p, richtungen):
    """Holzpfosten mit leeren Richtungsbrettern (ohne Schrift)."""
    z = B.z(*p)
    m.kasten("ws_wegweiser", "ws_holz", p, (1.0, 0.0), 0.06, 0.06, z - 0.2, z + 2.4, tw=1.0)
    for k, ang in enumerate(richtungen):
        d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        zz = z + 2.15 - 0.25 * k
        q = p + d * 0.45
        m.kasten("ws_wegweiser", "ws_holz", q, d, 0.38, 0.015, zz - 0.09, zz + 0.09, tw=1.0)
        tip = p + d * 0.93
        nrm = np.array([-d[1], d[0]]) * 0.016
        for sgn in (1, -1):
            m.tri("ws_wegweiser", "ws_holz", [[*(q + d * 0.38 + nrm * sgn), zz - 0.09], [*(tip + nrm * sgn), zz], [*(q + d * 0.38 + nrm * sgn), zz + 0.09]])


def _fahrradstaender(m, B):
    P = _flaeche("fahrradstaender")[:-1]
    # lange Achse des OSM-Rechtecks (4,3 x 1,2 m), 6 Anlehnbügel (OSM capacity=6 -> 3 Bügel je 2 Räder)
    e = [np.linalg.norm(P[(i + 1) % 4] - P[i]) for i in range(4)]
    i = int(np.argmax(e))
    a, b = P[i], P[(i + 1) % 4]
    t = (b - a) / np.linalg.norm(b - a)
    q = P.mean(0)
    v = np.array([-t[1], t[0]])
    for f in (-1.4, 0.0, 1.4):
        c = q + t * f
        z = B.z(*c)
        p0, p1 = c - v * 0.4, c + v * 0.4
        m.stab("ws_fahrrad", "ws_metall", [*p0, z - 0.1], [*p0, z + 0.75], 0.05)
        m.stab("ws_fahrrad", "ws_metall", [*p1, z - 0.1], [*p1, z + 0.75], 0.05)
        m.stab("ws_fahrrad", "ws_metall", [*p0, z + 0.75], [*p1, z + 0.75], 0.05)


def _bank(m, B, p, u):
    v = np.array([-u[1], u[0]])
    z = B.z(*p)
    m.kasten("ws_baenke", "ws_holz", p, u, 0.9, 0.22, z + 0.42, z + 0.46, tw=2.0, boden=True)
    m.quad("ws_baenke", "ws_holz", [[*(p - u * 0.9 - v * 0.24), z + 0.55], [*(p + u * 0.9 - v * 0.24), z + 0.55],
                                    [*(p + u * 0.9 - v * 0.3), z + 0.88], [*(p - u * 0.9 - v * 0.3), z + 0.88]])
    for e in (-0.75, 0.75):
        m.kasten("ws_baenke", "ws_anthrazit", p + u * e, u, 0.03, 0.22, z - 0.1, z + 0.42, tw=1.0)


def _rand(m, B, linie, name, mat, w, h, z_off=0.0, schritt=1.0):
    """Streifen (Randstein/Markierung) entlang einer Linie, Höhe je Punkt vom Boden."""
    L = shapely.LineString(linie) if not isinstance(linie, shapely.LineString) else linie
    if L.length < 0.3:
        return 0
    s = np.linspace(0, L.length, max(2, int(np.ceil(L.length / schritt)) + 1))
    P = np.array([L.interpolate(q).coords[0] for q in s])
    d = np.gradient(P, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    n = np.stack([-d[:, 1], d[:, 0]], 1) * w / 2
    z = np.array([B.z(*p) for p in P]) + z_off
    for k in range(len(P) - 1):
        a0, a1, b0, b1 = P[k] - n[k], P[k] + n[k], P[k + 1] - n[k + 1], P[k + 1] + n[k + 1]
        m.quad(name, mat, [[*a0, z[k] + h], [*b0, z[k + 1] + h], [*b1, z[k + 1] + h], [*a1, z[k] + h]], beidseitig=False)
        if h > 0.02:
            for x0, x1 in ((a0, b0), (b1, a1)):
                zz0, zz1 = (z[k], z[k + 1]) if x0 is a0 else (z[k + 1], z[k])
                m.quad(name, mat, [[*x0, zz0 - 0.1], [*x1, zz1 - 0.1], [*x1, zz1 + h], [*x0, zz0 + h]], beidseitig=False)
    return L.length


def _parkplatz(m, B, stat, fahr):
    pv = paved()
    if pv.is_empty:
        return
    # Randsteine (Optik, 0,12 m) dort, wo die Fläche an Wald/Wiese grenzt (nicht an Straßen, Turm, Haus)
    frei = shapely.LineString(np.asarray(_flaeche("gaststaette"))).buffer(1.0)
    ws = shapely.union_all([_wege_flaeche(), fahr])
    rand_len = 0.0
    for q in getattr(pv, "geoms", [pv]):
        kante = shapely.union_all([q.exterior] + list(q.interiors)).difference(ws.buffer(0.3)).difference(frei)
        for g in getattr(kante, "geoms", [kante]):
            if g.length > 1.0:
                rand_len += _rand(m, B, g, "ws_randstein", "ws_beton", 0.15, 0.12)
    stat["randstein_m"] = round(rand_len, 1)
    # Holzpoller mit Kollisionsband (0,5 m außerhalb der Fläche) entlang West- und Südrand – nur Abschnitte > 4 m
    aussen = shapely.union_all([q.exterior for q in getattr(pv.buffer(0.5, join_style="mitre"), "geoms", [pv.buffer(0.5, join_style="mitre")])])
    poller = aussen.difference(ws.buffer(2.0)).difference(frei.buffer(1.0)).difference(fahr.buffer(1.0))
    n_p = 0
    poller = shapely.line_merge(poller) if poller.geom_type == "MultiLineString" else poller
    for g in getattr(poller, "geoms", [poller]):
        if g.length < 4.0:
            continue
        for s_ in np.arange(0.5, g.length, 2.5):
            p = np.array(g.interpolate(s_).coords[0])
            z = B.z(*p)
            m.zylinder("ws_poller", "ws_holz", p, 0.08, 0.08, z - 0.2, z + 0.75, seg=6)
            n_p += 1
        P = np.asarray(shapely.segmentize(g, 2.0).coords)[:, :2]             # Ecken bleiben Stützpunkte
        for k in range(len(P) - 1):
            za, zb = B.z(*P[k]), B.z(*P[k + 1])
            m.quad("1WALL_ws_poller", "ws_holz", [[*P[k], za - 0.2], [*P[k + 1], zb - 0.2], [*P[k + 1], zb + 0.75], [*P[k], za + 0.75]], beidseitig=False)
    stat["poller"] = n_p
    if not MARKIERUNG:
        return
    # Parkstände (ANNAHME): Südstreifen quer (Pfeil nach Norden), Westrand quer zur Kante; 2,5 x 5,0 m
    n_st = 0
    reihen = [((479927.5, 5477849.0), (479946.0, 5477850.5), 1.0), ((479916.3, 5477861.5), (479914.4, 5477879.5), -1.0)]
    for a, b, sgn in reihen:
        a, b = np.array(a), np.array(b)
        t = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-t[1], t[0]]) * sgn
        L = np.linalg.norm(b - a)
        for f in np.arange(0, L + 0.01, 2.5):
            p = a + t * f
            seg = [p, p + nrm * 5.0]
            if not pv.buffer(-0.2).contains(shapely.LineString(seg)):
                continue
            _rand(m, B, seg, "ws_markierung", "ws_weiss", 0.12, 0.0, z_off=0.025, schritt=1.0)
            n_st += 1
    stat["markierungsstriche"] = n_st


def _wege_flaeche():
    """Geplante Fahrbahnen am Gipfel (für Prüfungen/Randsteine): Am Weißen Stein, Gipfelstücke, Turmfahrweg (3 m)."""
    import weisser_stein_osm as O
    parts = [shapely.LineString(O.WEGE[i]["xy"]).buffer(GIPFEL_W / 2) for i in (621416856, 506411989)]
    return shapely.union_all(parts)


def _raus(p, F, d=0.9):
    """Nächster Punkt außerhalb der Fahrfläche F mit mindestens d Abstand (Suche auf Ringen um p)."""
    p = np.asarray(p, float)
    if F.is_empty or F.distance(shapely.Point(p)) >= d and not F.contains(shapely.Point(p)):
        return p
    for r in np.arange(0.25, 15.0, 0.25):
        w = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        C = p + r * np.stack([np.cos(w), np.sin(w)], 1)
        ok = [c for c in C if not F.contains(shapely.Point(c)) and F.distance(shapely.Point(c)) >= d]
        if ok:
            return np.asarray(ok[0])
    return p


def _vorplatz(m, B):
    """Pflasterfläche um den Turm (Optik), Ringbreite TURM_VORPLATZ."""
    g = _turm_poly().buffer(TURM_VORPLATZ, join_style="mitre").difference(_turm_poly())
    P = np.asarray(g.exterior.coords)[:-1]
    H = np.asarray(g.interiors[0].coords)[:-1]
    import mapbox_earcut as earcut
    V = np.vstack([P, H])
    I = earcut.triangulate_float64(V, np.array([len(P), len(V)], np.uint32)).reshape(-1, 3)
    Z = np.array([B.z(*p) + 0.04 for p in V])
    for t in I:
        m.tri("ws_vorplatz", "ws_kies", [[*V[i], Z[i]] for i in t], [V[i] / 2 for i in t], beidseitig=False)


def _ausstattung(m, B, stat, F):
    # Biergarten: Kiesfläche + 4 x 4 Garnituren (Raster 4,5 x 6 m), 4 Schirme – Lage OSM/Luftbild, Anzahl GESCHÄTZT
    bg = shapely.Polygon(BIERGARTEN)
    sperr = shapely.union_all([shapely.Polygon(_flaeche(k)).buffer(0.6) for k in ("teich", "schuppen", "gaststaette")])
    flaeche = bg.difference(sperr)
    xs = np.arange(flaeche.bounds[0], flaeche.bounds[2], 1.0)
    ys = np.arange(flaeche.bounds[1], flaeche.bounds[3], 1.0)
    for x in xs:
        for y in ys:
            cell = shapely.box(x, y, x + 1, y + 1).intersection(flaeche)
            if cell.is_empty or cell.area < 0.05:
                continue
            for g in getattr(cell, "geoms", [cell]):
                if g.geom_type != "Polygon":
                    continue
                pts = np.asarray(g.exterior.coords)[:-1]
                zz = [B.z(*p) + 0.03 for p in pts]
                for k in range(1, len(pts) - 1):
                    m.tri("ws_terrasse", "ws_kies", [[*pts[0], zz[0]], [*pts[k], zz[k]], [*pts[k + 1], zz[k + 1]]],
                          [pts[0] / 2, pts[k] / 2, pts[k + 1] / 2], beidseitig=False)
    n_g = 0
    for x in (479979.0, 479983.5, 479988.0, 479992.5):
        for y in (5477877.0, 5477883.0, 5477889.0, 5477895.0):
            p = np.array([x, y])
            fp = shapely.Point(p).buffer(1.3)
            if not flaeche.contains(fp):
                continue
            _garnitur(m, B, p, np.array([0.0, 1.0]))
            n_g += 1
    for p in ((479981.2, 5477880.0), (479990.2, 5477880.0), (479981.2, 5477892.0), (479985.7, 5477886.0)):
        _schirm(m, B, np.array(p))
    stat["garnituren"] = n_g
    # Terrassengeländer auf der Stützmauer südlich der Gaststätte (OSM 364318373 + Zaun 364318388 hat zaeune.py)
    sm = _flaeche("stuetzmauer")
    for k in range(len(sm) - 1):
        a, b = sm[k], sm[k + 1]
        L = np.linalg.norm(b - a)
        n = max(1, int(np.ceil(L / 1.2)))
        for j in range(n + 1):
            p = a + (b - a) * j / n
            z = B.z(*p)
            m.stab("ws_gelaender", "ws_anthrazit", [*p, z - 0.1], [*p, z + 1.0], 0.04)
        za, zb = B.z(*a), B.z(*b)
        m.stab("ws_gelaender", "ws_anthrazit", [*a, za + 1.0], [*b, zb + 1.0], 0.05)
        m.stab("ws_gelaender", "ws_anthrazit", [*a, za + 0.5], [*b, zb + 0.5], 0.03)
    # Laternen (nur Optik): Parkplatzrand an der Gaststätte, Biergarten, Turmvorplatz – Lage GESCHÄTZT
    E = TURM_ECKEN
    c_t = E.mean(0)
    lat = [(479949.8, 5477852.0), (479947.2, 5477892.0), (479976.8, 5477875.0), (479976.8, 5477897.5),
           (479921.0, 5477862.0), tuple(c_t + (E[2] - c_t) / np.linalg.norm(E[2] - c_t) * 4.6)]
    stat["objekte_verschoben"] = 0
    for p in lat:
        q = _raus(p, F)
        stat["objekte_verschoben"] += int(np.hypot(*(q - np.asarray(p))) > 0.05)
        _laterne(m, B, q)
    stat["laternen"] = len(lat)
    _fahrradstaender(m, B)
    _vorplatz(m, B)
    # Wegweiser an den Wanderwegen: Oberer Darmuthweg (OSM 506411990, Westrand) und Pfad 364318412 (Süden)
    _wegweiser(m, B, _raus((479914.5, 5477884.6), F), (180.0, 20.0, 110.0))
    _wegweiser(m, B, _raus((479962.0, 5477843.0), F), (200.0, 350.0))
    # zwei Bänke am Turmfuß, Blick nach Westen (Rheinebene)
    u = (TURM_ECKEN[1] - TURM_ECKEN[0]) / np.linalg.norm(TURM_ECKEN[1] - TURM_ECKEN[0])
    for f in (-1.2, 1.2):
        p = TURM_ECKEN[[0, 3]].mean(0) + np.array([-u[1], u[0]]) * f - u * 0.9
        _bank(m, B, p, np.array([-u[1], u[0]]))


def _anbau(m, B):
    """Eingeschossiger Flachdach-Anbau (OSM-Umriss der Gaststätte minus LoD2) – Höhe 3,6 m GESCHÄTZT."""
    import lod2
    b = lod2.parse(479, 5477)
    sel = [i for i in range(len(b["centers"])) if np.hypot(*(b["centers"][i] - (479960, 5477877))) < 12]
    W = b["walls"][np.isin(b["wall_bid"], sel)].reshape(-1, 3)[:, :2]
    lp = shapely.MultiPoint(W).convex_hull
    g = shapely.Polygon(_flaeche("gaststaette")).difference(lp.buffer(0.2))
    for q in getattr(g, "geoms", [g]):
        if q.area < 8:
            continue
        q = q.simplify(0.3)
        P = np.asarray(q.exterior.coords)
        z0 = B.zmin(P) - 0.4
        z1 = B.zmax(P) + 3.6
        for k in range(len(P) - 1):
            m.wand("1WALL_ws_anbau", "ws_putz", P[k], P[k + 1], z0, z1, 3.0, 3.0, beidseitig=False)
        import mapbox_earcut as earcut
        tri = earcut.triangulate_float64(P[:-1], np.array([len(P) - 1], np.uint32)).reshape(-1, 3)
        for t in tri:
            m.tri("ws_anbau_dach", "ws_dach_flach", [[*P[i], z1] for i in t], beidseitig=True)


def _leitpfosten(m, stat, rr):
    """Leitpfosten alle 50 m beidseitig (wie signs.py: Abstand Rand 0,75 m, weiß mit schwarzem Band), außerorts."""
    from roads import road_profile
    by = {r["id"]: r for r in rr}
    ort = shapely.from_wkb((BUILD.parent / "data" / "bdlm" / "ortslage.wkb").read_bytes())
    shapely.prepare(ort)
    juncs = []
    # Einmündungen an der Bergstraße: Knoten, an denen ein anderer (nicht Bergstraßen-) Weg hängt
    berg_nodes = set(n for i in BERGSTRASSE if i in by for n in by[i]["nodes"])
    for r in rr:
        if r["id"] in BERGSTRASSE:
            continue
        for k in (0, -1):
            if r["nodes"][k] in berg_nodes:
                juncs.append(np.asarray(r["xy"])[k, :2])
    J = np.array(juncs) if juncs else np.zeros((0, 2))
    n_lp = 0
    for i in BERGSTRASSE:
        r = by.get(i)
        if r is None or r["len"] < 30 or i in (621416856, 506411989):
            continue
        xy, z = road_profile(r)
        xy = np.asarray(xy, float)[:, :2]
        st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        L = r["line"]
        for s in np.arange(25.0, r["len"] - 10, 50.0):
            p = np.array(L.interpolate(s).coords[0])
            q = np.array(L.interpolate(min(s + 1.0, L.length)).coords[0])
            t = (q - p) / max(np.linalg.norm(q - p), 1e-9)
            if shapely.contains_xy(ort, p[0], p[1]) or (len(J) and np.hypot(*(J - p).T).min() < 15):
                continue
            zz = float(np.interp(s, st, z))
            for side in (-1, 1):
                rt = np.array([t[1], -t[0]]) * side
                c = p + rt * (r["w"] / 2 + 0.75)
                nm = f"ws_leitpfosten_{int(c[0] // 500)}_{int(c[1] // 500)}"     # Netze je 500-m-Zelle (LOD)
                m.kasten(nm, "ws_weiss", c, t, 0.05, 0.06, zz - 0.3, zz + 1.0, tw=1.0)
                m.kasten(nm, "ws_anthrazit", c, t, 0.052, 0.062, zz + 0.62, zz + 0.82, tw=1.0, deckel=False)
                stat.setdefault("leitpfosten_xy", []).append(c)
                n_lp += 1
    stat["leitpfosten"] = n_lp


# ---------------------------------------------------------------- Bauen
def build(out=None, block_kn5=None, leitpfosten=True):
    import textures
    from build import to_ac
    from dds import dds_bc1
    from kn5 import KN5
    from PIL import Image
    out = out or OUT
    block_kn5 = block_kn5 or str(BUILD / "kn5" / f"block_{BLOCK[0]}_{BLOCK[1]}.kn5")
    B = Boden(block_kn5)
    stat = {"boden": B.quelle}
    m = Netz()
    import roads as R
    rr = R.load_roads()
    gipfel = shapely.box(479800, 5477780, 480060, 5477960)
    fahr = shapely.union_all([shapely.buffer(r["line"], r["w"] / 2) for r in rr if r["line"].intersects(gipfel)])
    stat["fahr"] = fahr
    if TURM:
        _turm(m, B, stat)
    if PARKPLATZ:
        _parkplatz(m, B, stat, fahr)
    if AUSSTATTUNG:
        _ausstattung(m, B, stat, shapely.union_all([fahr, paved()]))
    if ANBAU:
        _anbau(m, B)
    if LEITPFOSTEN and leitpfosten:
        _leitpfosten(m, stat, rr)
    k = KN5("weisser_stein")
    for (name, mat) in m.parts:
        if mat in k._mat_index:
            continue
        tex = dds_bc1(Image.fromarray(BILDER[mat]())) if mat in BILDER else textures.flat_dds(FARBEN[mat])
        k.add_texture(f"{mat}.dds", tex)
        spec = {"ws_metall": 0.4, "ws_lampenglas": 0.5, "ws_fenster": 0.35}.get(mat, 0.06)
        k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.3, "ksDiffuse": 0.55, "ksSpecular": spec, "ksSpecularEXP": 30.0,
                                           "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{mat}.dds"})
    lod = {"ws_turm": LOD_TURM, "ws_turm_dach": LOD_TURM, "ws_turm_galerie": LOD_HAUS, "ws_turm_fenster": LOD_HAUS,
           "1WALL_ws_turm": LOD_HAUS, "ws_anbau_dach": LOD_HAUS, "1WALL_ws_anbau": LOD_HAUS, "ws_laternen": 600.0,
           "ws_terrasse": LOD_BODEN, "ws_vorplatz": LOD_BODEN, "ws_markierung": LOD_BODEN, "ws_randstein": LOD_BODEN, "ws_leitpfosten": 300.0}
    tris = {}
    for (name, mat), (P, U, N) in sorted(m.parts.items()):
        P = np.vstack(P).reshape(-1, 3)
        U = np.vstack(U).reshape(-1, 2).astype(np.float32)
        N = np.vstack(N).reshape(-1, 3)
        I = np.arange(len(P)).reshape(-1, 3)
        NA = np.stack([N[:, 0], N[:, 2], -N[:, 1]], 1).astype(np.float32)
        coll = name[0].isdigit()
        k.add_mesh(name, to_ac(P[:, 0], P[:, 1], P[:, 2]), I, mat, normals=NA, uv=U,
                   lod_out=lod.get(name, 300.0 if name.startswith("ws_leitpfosten") else LOD_KLEIN), cast_shadows=not coll and name not in ("ws_markierung", "ws_terrasse", "ws_vorplatz"),
                   visible=True, renderable=not coll)
        tris[name] = tris.get(name, 0) + len(I)
    out.parent.mkdir(parents=True, exist_ok=True)
    k.write(out)
    stat["dreiecke"] = tris
    print(f"Weißer Stein: {sum(tris.values())} Dreiecke in {len(tris)} Netzen -> {out} ({out.stat().st_size / 1e3:.0f} kB)")
    return m, stat


if __name__ == "__main__":
    if sys.argv[1:2] == ["probe"]:
        AKTIV = True
        import weisser_stein as _self                       # Hooks in roads/build lesen das Modul-Attribut
        _self.AKTIV = True
        m, stat = build(PROBE)
        for k_, v_ in stat.items():
            if k_ not in ("fahr", "leitpfosten_xy"):
                print(" ", k_, v_)
    elif AKTIV:
        build()
    else:
        print("weisser_stein.AKTIV ist aus – nichts gebaut (Probe: python weisser_stein.py probe)")
