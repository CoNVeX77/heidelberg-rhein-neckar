"""Ampeln, Verkehrsschilder, Ortstafeln und Leitpfosten -> build/signs.kn5 (rein visuell).

Quellen: OSM-Knoten aus rail.pkl (signals, signals_crossing, give_way, stop), Ortslagen (Basis-DLM),
Ortsnamen (osm_places.py). Schilder sind selbst gezeichnet (an StVO-Zeichen 205, 206, 310 angelehnt).

python signs.py
"""
import pickle
from collections import Counter

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont

from config import BUILD, DATA, OSM_DIR
from dds import dds_bc1
from kn5 import KN5
from roads import load_roads, road_profile

SIG_HW = {"trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
          "trunk_link", "primary_link", "secondary_link", "tertiary_link", "motorway_link"}
TOWN_HW = {"trunk", "primary", "secondary", "tertiary"}
POST_HW = {"trunk", "primary", "secondary", "tertiary"}
LOD_SIGN, LOD_POST = 350.0, 220.0
CELL = 256


def _font(size):
    for f in ("arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


# ---------------------------------------------------------------- Texturen
def sign_atlas():
    """1024² mit 256er-Zellen: 0 Vorfahrt gewähren, 1 Stop, 2 Ampel, 3 Rückseite, 4 Fußgängerampel."""
    im = Image.new("RGB", (1024, 1024), (120, 124, 128))
    d = ImageDraw.Draw(im)
    # 0: Zeichen 205 (Dreieck Spitze unten)
    d.rectangle([0, 0, 255, 255], fill=(200, 30, 30))
    d.polygon([(46, 40), (210, 40), (128, 182)], fill=(245, 245, 245))
    # 1: Zeichen 206 (Achteck)
    x0 = 256
    d.rectangle([x0, 0, x0 + 255, 255], fill=(245, 245, 245))
    c, r = 128, 118
    oct_ = [(x0 + c + r * np.cos(np.radians(22.5 + 45 * k)), c + r * np.sin(np.radians(22.5 + 45 * k))) for k in range(8)]
    d.polygon(oct_, fill=(200, 30, 30))
    f = _font(72)
    tw = d.textlength("STOP", font=f)
    d.text((x0 + 128 - tw / 2, 90), "STOP", font=f, fill=(245, 245, 245))
    # 2: Ampel (schmal, 96 breit): alle Lampen dunkel.: die leuchtenden Scheiben sind eigene Netze (ampeln.py)
    x0 = 512
    d.rectangle([x0, 0, x0 + 95, 255], fill=(18, 18, 18))
    for k, col in enumerate(((70, 14, 12), (75, 56, 10), (12, 60, 28))):
        d.ellipse([x0 + 14, 12 + k * 82, x0 + 82, 80 + k * 82], fill=col)
    # 4: Fußgängerampel (rot/grün)
    x0 = 512 + 96
    d.rectangle([x0, 0, x0 + 95, 255], fill=(18, 18, 18))
    d.ellipse([x0 + 14, 30, x0 + 82, 98], fill=(70, 14, 12))
    d.ellipse([x0 + 14, 150, x0 + 82, 218], fill=(12, 60, 28))
    # 3: Rückseite (Blechgrau) ist die Grundfarbe
    # Einbahnstraßen (einbahn.py). Zelle 4: Zeichen 267 (Verbot der Einfahrt)
    y0 = 256
    d.rectangle([0, y0, 255, y0 + 255], fill=(245, 245, 245))
    d.ellipse([0, y0, 255, y0 + 255], fill=(200, 30, 30))
    d.rectangle([40, y0 + 104, 215, y0 + 151], fill=(248, 248, 248))
    # Zelle 5 (obere 86 px): Zeichen 220 – weißer Pfeil nach rechts auf Schwarz, weißer Rand
    x0 = 256
    d.rectangle([x0, y0, x0 + 255, y0 + 85], fill=(245, 245, 245))
    d.rectangle([x0 + 6, y0 + 6, x0 + 249, y0 + 79], fill=(18, 18, 18))
    d.rectangle([x0 + 24, y0 + 34, x0 + 186, y0 + 51], fill=(245, 245, 245))
    d.polygon([(x0 + 180, y0 + 18), (x0 + 236, y0 + 43), (x0 + 180, y0 + 68)], fill=(245, 245, 245))
    return im


def town_atlas(names):
    """Ortstafeln: je Name zwei Zellen 256×128 (Eingang, Ausgang durchgestrichen). -> (Bild, {name: (i_ein, i_aus)})"""
    cols, cw, ch = 16, 256, 128                # 16 Spalten -> 4096 breit, annähernd quadratisch
    rows = int(np.ceil(len(names) * 2 / cols)) or 1
    S = 1 << int(np.ceil(np.log2(max(rows * ch, cols * cw))))
    im = Image.new("RGB", (S, S), (240, 200, 30))
    d = ImageDraw.Draw(im)
    idx = {}
    for k, name in enumerate(names):
        for j in (0, 1):
            cell = 2 * k + j
            x0, y0 = (cell % cols) * cw, (cell // cols) * ch
            d.rectangle([x0, y0, x0 + cw - 1, y0 + ch - 1], fill=(246, 208, 32))
            d.rectangle([x0 + 5, y0 + 5, x0 + cw - 6, y0 + ch - 6], outline=(20, 20, 20), width=4)
            size = 44
            f = _font(size)
            while d.textlength(name, font=f) > cw - 30 and size > 14:
                size -= 2
                f = _font(size)
            tw = d.textlength(name, font=f)
            d.text((x0 + cw / 2 - tw / 2, y0 + ch / 2 - size * 0.6), name, font=f, fill=(20, 20, 20))
            if j == 1:
                d.line([(x0 + 8, y0 + ch - 10), (x0 + cw - 10, y0 + 10)], fill=(205, 30, 30), width=10)
        idx[name] = (2 * k, 2 * k + 1)
    return im, idx, (cols, cw, ch, S)


SPEEDS = (20, 30, 40, 50, 60, 70, 80, 100, 120, 130)
SPEED_END = 15                                     # Zelle für Zeichen 282 (Ende aller Streckenverbote)
SPEED_HW = SIG_HW | {"motorway"}
REPEAT_HW = {"motorway", "trunk", "primary", "secondary", "tertiary"}


def speed_atlas():
    """1024² mit 4×4 Zellen: Zeichen 274 (roter Ring, schwarze Zahl) je Wert in SPEEDS, Zelle 15 = Zeichen 282."""
    im = Image.new("RGB", (1024, 1024), (245, 245, 245))
    d = ImageDraw.Draw(im)
    for i, v in enumerate(SPEEDS):
        x0, y0 = (i % 4) * CELL, (i // 4) * CELL
        d.ellipse([x0, y0, x0 + 255, y0 + 255], fill=(205, 30, 30))
        d.ellipse([x0 + 36, y0 + 36, x0 + 219, y0 + 219], fill=(248, 248, 248))
        f = _font(118 if v < 100 else 92)
        l, t, r, b = d.textbbox((0, 0), str(v), font=f)
        d.text((x0 + 128 - (l + r) / 2, y0 + 128 - (t + b) / 2), str(v), font=f, fill=(15, 15, 15))
    x0, y0 = (SPEED_END % 4) * CELL, (SPEED_END // 4) * CELL
    d.ellipse([x0, y0, x0 + 255, y0 + 255], fill=(150, 150, 150))
    d.ellipse([x0 + 6, y0 + 6, x0 + 249, y0 + 249], fill=(248, 248, 248))
    for o in (-32, -16, 0, 16, 32):                # fünf schmale Schrägstriche von links unten nach rechts oben
        d.line([(x0 + 50 + o, y0 + 206 + o), (x0 + 206 + o, y0 + 50 + o)], fill=(25, 25, 25), width=6)
    return im


def speed_uv(i):
    x, y = (i % 4) * CELL, (i // 4) * CELL
    return x / 1024, y / 1024, (x + CELL) / 1024, (y + CELL) / 1024


def circle(rad):
    return [(rad * np.cos(np.radians(18 * k)), rad + rad * np.sin(np.radians(18 * k))) for k in range(20)]


# ---------------------------------------------------------------- Geometrie-Helfer
class Acc:
    def __init__(self):
        self.V, self.T, self.UV, self.n = [], [], [], 0

    def add(self, V, T, UV=None):
        V = np.asarray(V, float)
        self.V.append(V)
        self.T.append(np.asarray(T, int) + self.n)
        self.UV.append(np.zeros((len(V), 2)) if UV is None else np.asarray(UV, float))
        self.n += len(V)

    def flush(self, k, name, mat, to_ac, lod, group):
        if not self.V:
            return 0
        V, T, UV = np.vstack(self.V), np.vstack(self.T), np.vstack(self.UV)
        k.add_mesh(name, to_ac(V[:, 0], V[:, 1], V[:, 2]), T, mat, uv=UV.astype(np.float32), lod_out=lod,
                   cast_shadows=False, group=group)
        return len(T)


def box(acc, c, t, r, hl, hw, z0, z1):
    """Quader um c (xy), Achsen t (längs, halbe Länge hl) und r (quer, hw), Höhe z0..z1; alle Seiten außen."""
    c, t, r = np.asarray(c, float), np.asarray(t, float), np.asarray(r, float)
    P = [np.r_[c + t * a * hl + r * b * hw, z] for z in (z0, z1) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    T = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
         (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    P = np.array(P)
    T = np.array(T)
    cen = P.mean(0)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    flip = (fn * (P[T].mean(1) - cen)).sum(1) < 0
    T[flip] = T[flip][:, ::-1]
    acc.add(P, T)


def plate(acc_front, acc_back, c, t, r, z, shape, uv_rect, back_uv):
    """Schildfläche: Vorderseite zeigt gegen die Fahrtrichtung t. shape: Liste (a, b) in Metern (rechts, hoch)."""
    c, t, r = np.asarray(c, float), np.asarray(t, float), np.asarray(r, float)
    a = np.array([s[0] for s in shape])
    b = np.array([s[1] for s in shape])
    P = np.column_stack([c[0] + r[0] * a - t[0] * 0.02, c[1] + r[1] * a - t[1] * 0.02, z + b])
    u0, v0, u1, v1 = uv_rect
    ua = (a - a.min()) / max(np.ptp(a), 1e-9)
    vb = (b.max() - b) / max(np.ptp(b), 1e-9)
    UV = np.column_stack([u0 + ua * (u1 - u0), v0 + vb * (v1 - v0)])
    n = len(shape)
    T = np.array([(0, i, i + 1) for i in range(1, n - 1)])
    fn = np.cross(P[T[0, 1]] - P[T[0, 0]], P[T[0, 2]] - P[T[0, 0]])
    if fn[0] * -t[0] + fn[1] * -t[1] < 0:
        T = T[:, ::-1]
    acc_front.add(P, T, UV)
    Pb = P.copy()
    Pb[:, 0] += t[0] * 0.04
    Pb[:, 1] += t[1] * 0.04
    bu0, bv0, bu1, bv1 = back_uv
    UVb = np.column_stack([bu0 + (1 - ua) * (bu1 - bu0), bv0 + vb * (bv1 - bv0)])
    acc_back.add(Pb, T[:, ::-1], UVb)


# alle Schilder rund 1,4-fach
GROSS = 1.4
TRI = [(-0.45 * GROSS, 0.78 * GROSS), (0.45 * GROSS, 0.78 * GROSS), (0.0, 0.0)]
OCT_R = 0.45 * GROSS
OCT = [(OCT_R * np.cos(np.radians(22.5 + 45 * k)), OCT_R + OCT_R * np.sin(np.radians(22.5 + 45 * k))) for k in range(8)]
RECT_TOWN = [(-0.85, 0.0), (0.85, 0.0), (0.85, 1.0), (-0.85, 1.0)]
RECT_SIG = [(-0.15, 0.0), (0.15, 0.0), (0.15, 0.8), (-0.15, 0.8)]


def cell_uv(i):
    x, y = (i % 4) * CELL, (i // 4) * CELL
    return x / 1024, y / 1024, (x + CELL) / 1024, (y + CELL) / 1024


UV_GIVE, UV_STOP, UV_BACK = cell_uv(0), cell_uv(1), (0.80, 0.80, 0.82, 0.82)
UV_SIG = (512 / 1024, 0.0, 608 / 1024, 0.25)
UV_267 = cell_uv(4)                                          # Einbahnstraßen (einbahn.py)
UV_220 = (256 / 1024, 256 / 1024, 512 / 1024, 342 / 1024)
UV_220_RUECK = (UV_220[2], UV_220[1], UV_220[0], UV_220[3])  # Rückseite nicht gespiegelt -> Pfeil zeigt dieselbe Richtung
Z220_H = 0.37
RECT_220 = [(-0.555, 0.0), (0.555, 0.0), (0.555, Z220_H), (-0.555, Z220_H)]
UV_PED = (608 / 1024, 0.0, 704 / 1024, 0.25)


# ---------------------------------------------------------------- Platzierung
def _way_frame(r, s):
    L = r["line"]
    s = float(np.clip(s, 0.5, max(0.5, L.length - 0.5)))
    a, b = L.interpolate(max(0, s - 0.5)), L.interpolate(min(L.length, s + 0.5))
    t = np.array([b.x - a.x, b.y - a.y])
    t /= max(np.linalg.norm(t), 1e-9)
    p = L.interpolate(s)
    return np.array([p.x, p.y]), t


def _z(r, cache, s):
    if r["id"] not in cache:
        xy, z = road_profile(r)
        cache[r["id"]] = (np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))], z)
    st, z = cache[r["id"]]
    return float(np.interp(s, st, z))


def main():
    import bridges
    import chains
    import tunnels
    from build import to_ac
    roads = load_roads()
    bridges.init_ground_ends(roads)
    chains.build(roads, use_cache=True)
    tunnels.init(roads)
    tree = shapely.STRtree([r["line"] for r in roads])
    deg = Counter(n for r in roads for n in (r["nodes"][0], r["nodes"][-1]))
    jxy = np.array([r["xy"][i] for r in roads for i, n in ((0, r["nodes"][0]), (-1, r["nodes"][-1])) if deg[n] >= 3])
    from scipy.spatial import cKDTree
    jtree = cKDTree(jxy)
    nodes = pickle.load(open(OSM_DIR / "rail.pkl", "rb"))["nodes"]
    ort = shapely.from_wkb((DATA / "bdlm" / "ortslage.wkb").read_bytes())
    shapely.prepare(ort)
    zc = {}

    front, back, metal, dark, white, black = Acc(), Acc(), Acc(), Acc(), Acc(), Acc()
    town_front = Acc()
    cnt = Counter()
    used = set()

    def free_spot(q):
        """Standort nicht auf einer (anderen) Fahrbahn."""
        pt = shapely.Point(*q)
        return not any(roads[i]["line"].distance(pt) < roads[i]["w"] / 2 - 0.1 and not roads[i]["bridge"]
                       for i in tree.query(pt, predicate="dwithin", distance=12))

    def approaches(n, need_junction):
        """-> [(Weg, Station, Fahrtrichtung)] der Zufahrten auf Knoten n."""
        pt = shapely.Point(n["x"], n["y"])
        dn = jtree.query([n["x"], n["y"]])[0]
        out = []
        for i in tree.query(pt, predicate="dwithin", distance=1.2):
            r = roads[i]
            if r["hw"] not in SIG_HW or r["bridge"] or r["tunnel"]:
                continue
            s = r["line"].project(pt)
            for sgn in (1, -1):
                if r["oneway"] in ("yes", "1") and sgn < 0:
                    continue
                if r["oneway"] == "-1" and sgn > 0:
                    continue
                s_up = s - sgn * 3.0                       # 3 m vor dem Knoten (stromaufwärts)
                if not (1.0 < s_up < r["line"].length - 1.0):
                    continue
                ahead = r["line"].interpolate(float(np.clip(s + sgn * 18.0, 0, r["line"].length)))
                behind = r["line"].interpolate(float(np.clip(s - sgn * 18.0, 0, r["line"].length)))
                da = jtree.query([ahead.x, ahead.y])[0]
                db = jtree.query([behind.x, behind.y])[0]
                if need_junction:                          # Schild gilt nur Richtung nächster Kreuzung
                    if not (da < db and da < 45):
                        continue
                elif dn > 2.0 and db < da and db < 45:     # Ampel auf der Zufahrt: nicht für die Ausfahrt-Richtung
                    continue
                out.append((r, s_up, sgn))
        return out

    # Lampen je Phasengruppe als eigene Netze,
    # ampeln.lua schaltet deren Leuchtstärke. Gruppe aus der Fahrtrichtung der Zufahrt gegen die Hauptachse der Kreuzung.
    import ampeln
    amp_info = ampeln.gruppen([n for n in nodes if n["kind"] in ("signals", "signals_crossing")],
                              lambda n: [(_way_frame(r, s)[1] * sgn, r["w"]) for r, s, sgn in approaches(n, False)])
    amp_acc, amp_weg = {}, Acc()

    # nav_signs.py
    import sys as _sys
    import nav_signs
    NAV = nav_signs.Nav(_sys.modules[__name__], roads, tree, ort, zc, free_spot, front, back, metal, cnt)
    NAV.roundabouts()

    for n in nodes:
        kind = n["kind"]
        if kind not in ("signals", "signals_crossing", "give_way", "stop"):
            continue
        for r, s, sgn in approaches(n, need_junction=kind in ("give_way", "stop")):
            p, t = _way_frame(r, s)
            t = t * sgn
            right = np.array([t[1], -t[0]])
            q = p + right * (r["w"] / 2 + 0.7)
            key = (int(q[0] // 3), int(q[1] // 3), kind)
            if key in used or not free_spot(q):
                continue
            if kind == "give_way" and NAV.near_entry(q):       # Kreisverkehr-Zufahrt hat schon ihr Schild
                continue
            used.add(key)
            z = _z(r, zc, s) + 0.06
            if kind in ("signals", "signals_crossing"):
                box(metal, q, t, right, 0.06, 0.06, z - 0.6, z + 3.3)
                box(dark, q - t * 0.12, t, right, 0.11, 0.16, z + 2.35, z + 3.2)
                plate(front, back, q - t * 0.24, t, right, z + 2.37, RECT_SIG, UV_SIG, UV_BACK)
                ag, ak = ampeln.gruppe(amp_info.get(n["id"]), t)
                for lampe, bz in ampeln.KFZ_B.items():      # 2 cm vor der Tafel
                    plate(amp_acc.setdefault((ag, ak, lampe), Acc()), amp_weg, q - t * 0.26, t, right, z + 2.37,
                          ampeln.scheibe(bz, ampeln.KFZ_R), (0.1, 0.1, 0.9, 0.9), UV_BACK)
                if kind == "signals_crossing":             # Fußgängersignal quer zur Fahrbahn
                    plate(front, back, q + right * 0.14, -right, t, z + 2.0, [(a * 0.8, b * 0.6) for a, b in RECT_SIG],
                          UV_PED, UV_BACK)
                    for lampe, bz in ampeln.FUSS_B.items():
                        plate(amp_acc.setdefault((ag, ak, lampe), Acc()), amp_weg, q + right * 0.16, -right, t, z + 2.0,
                              ampeln.scheibe(bz, ampeln.FUSS_R), (0.1, 0.1, 0.9, 0.9), UV_BACK)
                cnt["Ampeln"] += 1
            else:
                box(metal, q + t * 0.07, t, right, 0.035, 0.035, z - 0.6, z + 2.0 + (0.78 * GROSS if kind == "give_way" else 2 * OCT_R))
                shape, uv = (TRI, UV_GIVE) if kind == "give_way" else (OCT, UV_STOP)
                plate(front, back, q, t, right, z + 2.0, shape, uv, UV_BACK)
                cnt["Vorfahrt gewähren" if kind == "give_way" else "Stop"] += 1

    # Vorfahrt gewähren an jeder Einmündung einer Nebenstraße in eine
    # klassifizierte Straße (ab Kreisstraße), auch wenn OSM dort kein Schild führt. Nicht an Ampeln/Kreisverkehren.
    RANG = {"living_street": 0, "residential": 1, "unclassified": 1, "tertiary_link": 2, "tertiary": 2,
            "secondary_link": 3, "secondary": 3, "primary_link": 4, "primary": 4, "trunk_link": 4, "trunk": 5}
    amp_xy = np.array([[n["x"], n["y"]] for n in nodes if n["kind"] in ("signals", "signals_crossing")] or [[0.0, 0.0]])
    amp_tree = cKDTree(amp_xy)
    durch = {}                                                # Knoten -> höchster Rang einer dort durchlaufenden Straße
    enden = {}
    for i, r in enumerate(roads):
        if r["hw"] not in RANG or r["junction"] == "roundabout":
            continue
        for j, nid in enumerate(r["nodes"]):
            if 0 < j < len(r["nodes"]) - 1:
                durch[nid] = max(durch.get(nid, -1), RANG[r["hw"]])
            else:
                enden.setdefault(nid, []).append(RANG[r["hw"]])
    for i, r in enumerate(roads):
        if r["hw"] not in RANG or RANG[r["hw"]] > 2 or r["bridge"] or r["tunnel"] or r["junction"] == "roundabout" \
                or r["line"].length < 15:
            continue
        for end in (0, -1):
            nid = r["nodes"][end]
            if (end == -1 and r["oneway"] == "-1") or (end == 0 and r["oneway"] in ("yes", "1")):
                continue                                      # hier fährt niemand auf den Knoten zu
            # Vorfahrtstraße: läuft durch, oder zwei höherrangige Enden (an diesem Knoten geteilter Weg)
            haupt = max(durch.get(nid, -1), sorted(enden.get(nid, []))[-2] if len(enden.get(nid, [])) >= 3 else -1)
            if haupt < 2 or haupt <= RANG[r["hw"]]:
                continue
            sgn = 1 if end == -1 else -1
            L = r["line"].length
            for zur in (5.0, 7.0, 9.5):                       # hinter dem Rand der Vorfahrtstraße
                s = L - zur if end == -1 else zur
                p, t = _way_frame(r, s)
                t = t * sgn
                right = np.array([t[1], -t[0]])
                q = p + right * (r["w"] / 2 + 0.7)
                if free_spot(q):
                    break
            key = (int(q[0] // 3), int(q[1] // 3), "give_way")
            if key in used or any((int(q[0] // 3) + dx, int(q[1] // 3) + dy, kd) in used for dx in (-1, 0, 1)
                                  for dy in (-1, 0, 1) for kd in ("give_way", "stop")):
                continue
            if amp_tree.query(q)[0] < 30 or NAV.near_entry(q) or not free_spot(q):
                continue
            used.add(key)
            z = _z(r, zc, s) + 0.06
            box(metal, q + t * 0.07, t, right, 0.035, 0.035, z - 0.6, z + 2.0 + 0.78 * GROSS)
            plate(front, back, q, t, right, z + 2.0, TRI, UV_GIVE, UV_BACK)
            cnt["Vorfahrt gewähren (Einmündung)"] += 1

    # Ortstafeln: Hauptstraßen kreuzen die Ortslagengrenze
    p_pl = OSM_DIR / "places.pkl"
    places = [q for q in (pickle.load(open(p_pl, "rb")) if p_pl.exists() else [])
              if q[1] in ("city", "town", "village", "suburb")]
    NAV.wegweiser(places)                                  # Pfeilwegweiser mit Ortsnamen
    import runden                                          # alle aktiven Runden (runden.py); Vorgabe = nur runde.json
    for _rr in runden.aktive():
        NAV.runde(_rr["datei"], _rr["tafel"], _rr["farbe"])  # Beschilderung der großen Runde
    pxy = np.array([[q[2], q[3]] for q in places]) if places else np.zeros((0, 2))
    ptree = cKDTree(pxy) if len(pxy) else None
    towns = []
    tused = set()
    bnd = ort.boundary
    for r in roads:
        if r["hw"] not in TOWN_HW or r["bridge"] or r["tunnel"] or ptree is None:
            continue
        x = r["line"].intersection(bnd)
        if x.is_empty:
            continue
        for g in getattr(x, "geoms", [x]):
            if g.geom_type != "Point":
                continue
            s = r["line"].project(g)
            if not (8 < s < r["line"].length - 8):
                continue
            a, b = r["line"].interpolate(s - 6), r["line"].interpolate(s + 6)
            ina, inb = shapely.contains_xy(ort, a.x, a.y), shapely.contains_xy(ort, b.x, b.y)
            if ina == inb:
                continue
            sgn = 1 if inb else -1                         # Fahrtrichtung ortseinwärts
            inner = b if inb else a
            d, j = ptree.query([inner.x, inner.y])
            if d > 3500:
                continue
            key = (int(g.x // 40), int(g.y // 40))
            if key in tused:
                continue
            tused.add(key)
            towns.append((r, s, sgn, places[j][0]))
    names = sorted({t[3] for t in towns})
    tim, tidx, (cols, cw, ch, S) = town_atlas(names)

    def town_uv(cell):
        x0, y0 = (cell % cols) * cw, (cell // cols) * ch
        return x0 / S, y0 / S, (x0 + cw) / S, (y0 + ch) / S
    for r, s, sgn, name in towns:
        p, t = _way_frame(r, s)
        t = t * sgn
        right = np.array([t[1], -t[0]])
        q = p + right * (r["w"] / 2 + 1.5)
        if not free_spot(q):
            continue
        z = _z(r, zc, s) + 0.05
        for o in (-0.7, 0.7):
            box(metal, q + right * o, t, right, 0.035, 0.035, z - 0.6, z + 1.56)   # beidseitig lesbar: Pfosten enden unter der Tafel
        ein, aus = tidx[name]
        # Vorderseite (ortseinwärts fahrend sichtbar) = Name, Rückseite = durchgestrichen
        plate(town_front, town_front, q, t, right, z + 1.55, RECT_TOWN, town_uv(ein), town_uv(aus))
        cnt["Ortstafeln"] += 1

    # Tempolimits (osm_maxspeed.py): Schild dort, wo sich das Limit beim Geradeausfahren ändert oder man in eine
    # langsamere Straße/Zone einbiegt. Wechsel allein durch Ortstafel/Autobahnbeginn bekommen kein Schild.
    p_ms = OSM_DIR / "maxspeed.pkl"
    ms = pickle.load(open(p_ms, "rb")) if p_ms.exists() else {}
    speed_front = Acc()
    node_roads = {}
    for i, r in enumerate(roads):
        last = len(r["nodes"]) - 1
        for j, nid in enumerate(r["nodes"]):
            node_roads.setdefault(nid, []).append((i, 0 if j == 0 else 2 if j == last else 1))
    dflt = {}

    def default(r):
        if r["id"] not in dflt:
            if r["hw"] == "motorway":
                dflt[r["id"]] = "none"
            elif r["hw"] == "living_street":
                dflt[r["id"]] = 10
            else:
                mid = r["line"].interpolate(0.5, normalized=True)
                dflt[r["id"]] = 50 if shapely.contains_xy(ort, mid.x, mid.y) else 100
        return dflt[r["id"]]

    def lim(r, sgn):
        v = ms.get(r["id"])
        return v[0 if sgn > 0 else 1] if v else None

    def eff(r, sgn):
        m = lim(r, sgn)
        return default(r) if m is None else m

    def allowed(r, sgn):
        return not ((r["oneway"] in ("yes", "1") and sgn < 0) or (r["oneway"] == "-1" and sgn > 0))

    sused = set()
    cos_straight = np.cos(np.radians(35))
    for i, r in enumerate(roads):
        L = r["line"].length
        if r["hw"] not in SPEED_HW or r["bridge"] or r["tunnel"] or L < 12 or not ms:
            continue
        for sgn in (1, -1):
            m = lim(r, sgn)
            if not allowed(r, sgn) or m is None or (m != "none" and m not in SPEEDS):
                continue
            nid = r["nodes"][0 if sgn > 0 else -1]
            s_in = 0.0 if sgn > 0 else L
            t_out = _way_frame(r, s_in + sgn * 1.0)[1] * sgn
            others, straight, best = [], None, cos_straight
            wiederholer = False
            for o_i, pos in node_roads[nid]:
                o = roads[o_i]
                if o_i == i or o["hw"] not in SPEED_HW:
                    continue
                if pos == 1:                               # durchgehende Straße, r zweigt ab
                    others.append(eff(o, 1))
                    continue
                osgn = 1 if pos == 2 else -1               # Fahrtrichtung, mit der o am Knoten ankommt
                others.append(eff(o, osgn))
                if not allowed(o, osgn):
                    continue
                t_arr = _way_frame(o, o["line"].length - 1.0 if osgn > 0 else 1.0)[1] * osgn
                c = float(t_arr @ t_out)
                if c > best:
                    best, straight = c, (eff(o, osgn), lim(o, osgn) is None, default(o))
            if not others:
                continue
            d_r = default(r)
            if straight is not None:
                e_o, o_implicit, d_o = straight
                if e_o == m and m != "none" and (m != d_r or r["hw"] == "motorway") and len(others) >= 2 and L >= 80 \
                        and r["hw"] in REPEAT_HW:
                    wiederholer = True                     # Limit nach jeder Einmündung wiederholen
                elif e_o == m or (m == d_r and o_implicit and d_o != d_r):
                    continue                               # unverändert bzw. nur Zonenwechsel (Ortstafel, Autobahn)
                if m == d_r and e_o == d_o and d_o != d_r:
                    continue
            else:
                lower = m != "none" and (d_r == "none" or m < d_r)
                if not (lower and any(x != m for x in others)):
                    continue
            big = r["hw"] in ("motorway", "trunk", "motorway_link", "trunk_link")
            if m == "none" and not big:
                continue
            s = s_in + sgn * min(10.0, L * 0.4)
            p, t = _way_frame(r, s)
            t = t * sgn
            right = np.array([t[1], -t[0]])
            q = p + right * (r["w"] / 2 + (1.5 if big else 0.7))
            key = (int(q[0] // 12), int(q[1] // 12), m)
            if key in sused or not free_spot(q):
                continue
            if wiederholer:                                # höchstens einer je 300-m-Raster und Limit
                kw = ("w", int(q[0] // 300), int(q[1] // 300), m, int(np.degrees(np.arctan2(t[1], t[0])) // 90))
                if kw in sused:
                    continue
                sused.add(kw)
                cnt["Tempolimit-Wiederholer"] += 1
            sused.add(key)
            z = _z(r, zc, s) + 0.06
            rad = 0.60 if big else 0.42
            box(metal, q + t * 0.07, t, right, 0.035, 0.035, z - 0.6, z + 2.0 + rad)
            cell = SPEED_END if m == "none" else SPEEDS.index(m)
            plate(speed_front, back, q, t, right, z + 2.0, circle(rad), speed_uv(cell), UV_BACK)
            cnt["Tempolimit"] += 1
            cnt[f"  {m}"] += 1

    # Zeichen 220 / 267
    import einbahn
    einbahn.schilder(_sys.modules[__name__], roads, tree, zc, free_spot, front, back, metal, cnt)

    # Leitpfosten an Landstraßen (außerorts), alle 50 m beidseitig
    for r in roads:
        if r["hw"] not in POST_HW or r["bridge"] or r["tunnel"] or r["len"] < 60:
            continue
        for s in np.arange(25.0, r["len"] - 20, 50.0):
            p, t = _way_frame(r, s)
            if shapely.contains_xy(ort, p[0], p[1]) or jtree.query(p)[0] < 15:
                continue
            z = _z(r, zc, s)
            for side in (-1, 1):
                rt = np.array([t[1], -t[0]]) * side
                q = p + rt * (r["w"] / 2 + 0.75)
                if not free_spot(q):
                    continue
                box(white, q, t, rt, 0.05, 0.06, z - 0.3, z + 1.0)
                box(black, q, t, rt, 0.052, 0.062, z + 0.62, z + 0.82)
                cnt["Leitpfosten"] += 1

    k = KN5("signs")
    import ost_kante                     # nichts über den Rand der Ost-Erweiterung hinaus
    ost_kante.kappen(k)
    k.add_texture("sign_atlas.dds", dds_bc1(sign_atlas()))
    k.add_texture("town_atlas.dds", dds_bc1(tim))
    import textures
    for name, col in (("sign_metal", (128, 132, 136)), ("sign_dark", (22, 22, 22)), ("sign_white", (236, 236, 230)),
                      ("sign_black", (20, 20, 20))):
        k.add_texture(f"{name}.dds", textures.flat_dds(col))
        k.add_material(name, "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.15,
                                            "ksSpecularEXP": 20.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": f"{name}.dds"})
    k.add_texture("speed_atlas.dds", dds_bc1(speed_atlas()))
    for name, tex in (("sign_face", "sign_atlas.dds"), ("sign_town", "town_atlas.dds"), ("sign_speed", "speed_atlas.dds")):
        k.add_material(name, "ksPerPixel", {"ksAmbient": 0.5, "ksDiffuse": 0.45, "ksSpecular": 0.08,
                                            "ksSpecularEXP": 15.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": tex})
    front.flush(k, "sign_front", "sign_face", to_ac, LOD_SIGN, "sign_front")
    back.flush(k, "sign_back", "sign_face", to_ac, LOD_SIGN, "sign_back")
    town_front.flush(k, "sign_town", "sign_town", to_ac, LOD_SIGN, "sign_town")
    speed_front.flush(k, "sign_speed", "sign_speed", to_ac, LOD_SIGN, "sign_speed")
    metal.flush(k, "sign_pole", "sign_metal", to_ac, LOD_SIGN, "sign_pole")
    dark.flush(k, "sign_head", "sign_dark", to_ac, LOD_SIGN, "sign_head")
    white.flush(k, "post_w", "sign_white", to_ac, LOD_POST, "post_w")
    black.flush(k, "post_b", "sign_black", to_ac, LOD_POST, "post_b")
    for lampe, col in ampeln.FARBE.items():                 # Ampellampen, je Gruppe ein Material
        k.add_texture(f"amp_{lampe}.dds", textures.flat_dds(col))
    for (ag, ak, lampe), acc in sorted(amp_acc.items()):
        nm = ampeln.name(ag, ak, lampe)
        k.add_material(nm, "ksPerPixel", {"ksAmbient": 0.12, "ksDiffuse": 0.12, "ksSpecular": 0.0,
                                          "ksSpecularEXP": 10.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": f"amp_{lampe}.dds"})
        acc.flush(k, nm, nm, to_ac, LOD_SIGN, nm)
    ampeln.write_lua(BUILD, sorted({(ag, ak) for ag, ak, _ in amp_acc}))
    cnt["Ampelgruppen"] = len({(ag, ak) for ag, ak, _ in amp_acc})
    NAV.write(k, to_ac, dds_bc1, LOD_SIGN, BUILD)
    out = BUILD / "signs.kn5"
    k.write(out)
    tim.convert("RGB").resize((1024, 1024)).save(BUILD / "preview_town_atlas.png")
    sign_atlas().save(BUILD / "preview_sign_atlas.png")
    speed_atlas().save(BUILD / "preview_speed_atlas.png")
    print(dict(cnt), f"{len(names)} Ortsnamen -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
