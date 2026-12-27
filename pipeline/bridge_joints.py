"""Brückenübergänge glätten.

Problem: chains.py glättet ein Profil nur INNERHALB eines Streckenzugs (zwischen zwei Kreuzungen). Am Zugende – oft
genau am Brückenkopf, weil dort eine Nebenstraße einmündet – werden nur die Höhen angeglichen, nicht das Gefälle.
Folge: Gefälleknick (Theodor-Heuss-Brücke Nordende −1,1 % -> −5,6 % auf 6 m) oder sogar eine Höhenstufe; bei hohem
Tempo wird das Auto dort leicht. Wohnstraßen und ihre Brücken laufen gar nicht über chains.py.

Lösung (nach chains, vor dem Blockbau): an jedem Knoten, an dem eine Brücke an eine Fahrstraße oder ein weiteres
Brückenstück anschließt,
  1. HÖHE: alle dort endenden Fahrwege auf eine gemeinsame Höhe ziehen (Brückendeck = Original aus dem
     Oberflächenmodell hat Vorrang), Ausgleich läuft weich über AUSLAUF Meter aus,
  2. GEFÄLLE: das durchgehende Wegepaar (gleiche Richtung) bekommt am Knoten dasselbe Gefälle; die Änderung wird
     als Ausrundung mit mindestens R_MIN Halbmesser verteilt (Wert 0 am Knoten -> Höhe am Knoten bleibt),
  3. NACHZUG: Einmündungen, an denen die Ausrundung die durchgehende Straße bewegt hat, werden nachgeführt.
Alle Korrekturen laufen entlang eines „Strahls“: vom Knoten über den Weg und – bei kurzen Wegstücken – weiter über
die geradeaus anschließenden Wege (bis RAY_LEN), damit auch 3-m-Stücke zwischen zwei Knoten sauber werden.

harmonize(ways, roads) arbeitet auf dem Profil-Wörterbuch von chains ({weg-id: (ist_brücke, xy, z, extra)}),
ergänzt fehlende Wege (Wohnstraßen) und gibt eine Statistik zurück.

python bridge_joints.py          -> Probe am aktuellen chain_profiles.pkl, schreibt NICHTS zurück
"""
from collections import defaultdict

import numpy as np

DRIVE = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
         "tertiary", "tertiary_link", "unclassified", "residential", "living_street"}
R_MIN = 1500.0          # m: kleinster Ausrundungshalbmesser, den eine Korrektur selbst erzeugen darf
L_MIN, L_MAX = 20.0, 100.0
AUSLAUF = 40.0          # m: Mindestlänge, über die ein Höhenausgleich ausläuft
FIT = 8.0               # m: Länge, über die das Endgefälle gemessen wird
THROUGH_DEG = 150.0     # ab diesem Winkel zwischen den Wegen gilt ein Paar als durchgehend
RAY_LEN = 160.0         # m: so weit reicht ein Strahl über Folgewege
DG_MAX = 0.02           # größte Gefälleänderung je Wegende (4 Prozentpunkte) – gröbere Knicke sind Datenfehler,
                        # die nicht über 90 m in die Umgebung getragen werden sollen
R_ZIEL = 1500.0         # m: Kuppen/Wannen mit kleinerem Halbmesser (10-m-Basis) im Umkreis eines Zielknotens werden
                        # über die durchgehende Linie hinweg ausgerundet (Schritt 2b)
AUSRUNDEN_ALLE = False
# Gezielt auszurundende Linien (Weg-IDs in Fahrtrichtung).
# Theodor-Heuss-Brücke: die Brücke selbst ist sanft (R > 2.300 m), eng war nur der Übergang am Südende in die Rampe der
# Bismarckstraße (R ≈ 700 m, bei 150 km/h ein Viertel leichter).
LINES = {
    "Theodor-Heuss-Brücke Süd -> Bismarckstraße": [254010816, 155204831, 1185407754, 61513843, 1030916968,
                                                  # nach der Kurvenrundung lag am Rampenende (Knoten zur
                                                  # Bismarckstraße) wieder eine enge Kuppe (R 409 m) -> Linie verlängert
                                                  597192344, 199512401],
}
DZ_MAX = 0.35           # m: größte Höhenänderung durch die Ausrundung
W_GLATT = 80.0          # m beiderseits des Knotens
SCHUTZ = 120.0          # m um einen Datenfehler-Knoten, in denen nichts angeglichen wird
STEP_MAX = 0.6          # m: größere Höhenstufen an einem Knoten sind Datenfehler (verschiedene Ebenen) -> nicht angleichen
KINK_MAX = 0.05         # darüber wird das Gefälle nicht angeglichen (nur die Höhe) und der Knoten gemeldet
MAIN_TOO = True         # auch Hauptstraßen-Knoten ohne Brücke angleichen
MAIN_HW = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
           "tertiary", "tertiary_link"}
RUNDEN = 3              # Höhe -> Gefälle -> Nachzug mehrfach, weil benachbarte Knoten sich gegenseitig verschieben


def _stations(xy):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]


def _out_dir(xy, at_start, span=12.0):
    """Einheitsvektor vom Wegende weg in den Weg hinein."""
    st = _stations(xy)
    if at_start:
        j = int(np.searchsorted(st, min(span, st[-1])))
        d = xy[min(j, len(xy) - 1)] - xy[0]
    else:
        j = int(np.searchsorted(st, max(st[-1] - span, 0.0)))
        d = xy[max(min(j, len(xy) - 2), 0)] - xy[-1]
    n = np.linalg.norm(d)
    return d / n if n > 1e-6 else np.zeros(2)


class _Ray:
    """Profil vom Knoten weg: erster Weg + geradeaus anschließende Wege. s = Abstand vom Knoten."""

    def __init__(self, road, at_start, rec, node):
        self.road, self.at_start = road, at_start
        self.bridge = bool(road["bridge"])
        self.segs = []                    # (z-Array des Wegs, Indizes in Laufrichtung, s je Index)
        self.ids = []
        self._brs = []                    # (ist Brücke, Abstand des Weganfangs vom Knoten)
        total, cur, at0, seen = 0.0, road, at_start, {road["id"]}
        self.dir = None
        while True:
            isb, xy, z, _ = rec(cur)
            st = _stations(xy)
            idx = np.arange(len(st)) if at0 else np.arange(len(st) - 1, -1, -1)
            s = (st if at0 else st[-1] - st)[idx] + total
            self.segs.append((z, idx, s))
            self.ids.append(cur["id"])
            self._brs.append((bool(cur["bridge"]), total))
            if self.dir is None:
                self.dir = _out_dir(xy, at0)
            total += float(st[-1])
            if total >= RAY_LEN:
                break
            far = cur["nodes"][-1] if at0 else cur["nodes"][0]
            back = _out_dir(xy, not at0)                      # vom fernen Knoten zurück in den aktuellen Weg
            best = None
            for c, c0 in node.get(far, ()):
                if c["id"] in seen:
                    continue
                cxy = rec(c)[1]
                ang = np.degrees(np.arccos(float(np.clip(back @ _out_dir(cxy, c0), -1, 1))))
                if ang >= THROUGH_DEG and (best is None or ang > best[0]):
                    best = (ang, c, c0)
            if best is None:
                break
            _, cur, at0 = best
            seen.add(cur["id"])
        self.len = total
        self.first_len = float(self.segs[0][2][-1])
        self.bridge_near = self.bridge or any(br and s0 <= 60.0 for br, s0 in self._brs)

    @property
    def h(self):
        z, idx, _ = self.segs[0]
        return float(z[idx[0]])

    def _sz(self, smax):
        S, Z = [], []
        for z, idx, s in self.segs:
            m = s <= smax
            S.append(s[m])
            Z.append(z[idx][m])
        return np.concatenate(S), np.concatenate(Z)

    def grade(self):
        """Steigung vom Knoten weg (m/m), Ausgleichsgerade über FIT Meter."""
        S, Z = self._sz(min(FIT, self.len))
        if len(S) < 2 or S.max() - S.min() < 1.0:
            return 0.0
        return float(np.polyfit(S, Z, 1)[0])

    def _add(self, fn):
        for z, idx, s in self.segs:
            z[idx] += fn(s)

    def shift(self, dz, length):
        """Höhe am Knoten um dz ändern, weich auslaufend (Gefälle am Knoten bleibt gleich)."""
        def fn(s):
            u = np.clip(s / max(length, 1e-6), 0, 1)
            return dz * (1 - u * u * (3 - 2 * u))
        self._add(fn)

    def bend(self, dg, length):
        """Über FIT gemessenes Gefälle am Knoten um dg ändern, Höhe am Knoten bleibt; läuft nach `length` aus."""
        def shape(s):
            u = np.clip(s / max(length, 1e-6), 0, 1)
            return s * (1 - u) ** 2
        ss = np.linspace(0, min(FIT, self.len), 9)
        c = float(np.polyfit(ss, shape(ss), 1)[0])
        k = dg / float(np.clip(c, 0.35, 1.0))
        self._add(lambda s: k * shape(s))


def _kruemmung(z):
    """Krümmung (1/m) eines 1-m-Profils auf 10-m-Basis; Index i gehört zur Station i + 10."""
    gr = (z[10:] - z[:-10]) / 10.0
    return (gr[10:] - gr[:-10]) / 10.0


def smooth_through(a, b):
    """Schritt 2b: enge Kuppe/Wanne auf der durchgehenden Linie a <- Knoten -> b ausrunden. -> True, wenn geändert."""
    from scipy import ndimage
    La, Lb = min(W_GLATT, a.len), min(W_GLATT, b.len)
    if La < 15 or Lb < 15:
        return False
    Sa, Za = a._sz(La)
    Sb, Zb = b._sz(Lb)
    S, Z = np.r_[-Sa[::-1], Sb], np.r_[Za[::-1], Zb]
    o = np.argsort(S, kind="stable")
    S, Z = S[o], Z[o]
    g = np.arange(-np.floor(La), np.floor(Lb) + 0.5, 1.0)
    z = np.interp(g, S, Z)
    if len(z) < 45:
        return False
    k = _kruemmung(z)
    gc = g[10:10 + len(k)]
    core = np.abs(gc) <= 50.0
    if not core.any() or np.abs(k[core]).max() <= 1.0 / R_ZIEL:
        return False
    fall = 25.0
    w = np.clip((La + g) / fall, 0, 1) * np.clip((Lb - g) / fall, 0, 1)
    w = w * w * (3 - 2 * w)
    best = None
    for sigma in (8.0, 12.0, 17.0, 23.0):
        pad = int(3 * sigma) + 1
        k0, k1 = (z[4] - z[0]) / 4.0, (z[-1] - z[-5]) / 4.0
        zp = np.r_[z[0] - k0 * np.arange(pad, 0, -1), z, z[-1] + k1 * np.arange(1, pad + 1)]
        zs = ndimage.gaussian_filter1d(zp, sigma, mode="nearest")[pad:pad + len(z)]
        zn = z + (zs - z) * w
        best = zn
        if np.abs(_kruemmung(zn)[core]).max() <= 1.0 / R_ZIEL:
            break
    dz = best - z
    if np.abs(dz).max() < 0.003:
        return False
    if np.abs(dz).max() > DZ_MAX:                     # nie mehr als DZ_MAX verschieben; maßstäblich, damit es glatt bleibt
        dz *= DZ_MAX / np.abs(dz).max()
    a._add(lambda s_: np.interp(-s_, g, dz, left=0.0, right=0.0))
    b._add(lambda s_: np.interp(s_, g, dz, left=0.0, right=0.0))
    return True


def smooth_line(ids, rec, node, byid, r_ziel=None, dz_max=0.6):
    """Eine feste Wegefolge als EINE Linie ausrunden (einmalig, nicht iterativ). -> (R vorher, R nachher, max dz)"""
    from scipy import ndimage
    r_ziel = r_ziel or R_ZIEL
    rs = [byid[i] for i in ids if i in byid]
    if len(rs) < 2:
        return None
    # Laufrichtung je Weg aus den gemeinsamen Knoten
    fwd = []
    for k, r in enumerate(rs):
        if k + 1 < len(rs):
            nxt = rs[k + 1]
            shared = {r["nodes"][0], r["nodes"][-1]} & {nxt["nodes"][0], nxt["nodes"][-1]}
            if not shared:
                return None
            fwd.append(r["nodes"][-1] in shared)
        else:
            prev = rs[k - 1]
            shared = {r["nodes"][0], r["nodes"][-1]} & {prev["nodes"][0], prev["nodes"][-1]}
            fwd.append(r["nodes"][0] in shared)
    S, Z, parts, s0 = [], [], [], 0.0
    for r, f in zip(rs, fwd):
        isb, xy, z, _ = rec(r)
        st = _stations(xy)
        sl = st if f else st[-1] - st
        parts.append((z, sl + s0))
        S.append(sl + s0)
        Z.append(z.copy())
        s0 += float(st[-1])
    S, Z = np.concatenate(S), np.concatenate(Z)
    o = np.argsort(S, kind="stable")
    g = np.arange(0.0, np.floor(s0) + 0.5, 1.0)
    z = np.interp(g, S[o], Z[o])
    fall = 20.0
    w = np.clip(g / fall, 0, 1) * np.clip((g[-1] - g) / fall, 0, 1)
    w = w * w * (3 - 2 * w)
    gc = g[10:10 + len(_kruemmung(z))]
    inner = (gc >= fall) & (gc <= g[-1] - fall)          # Maßstab ist das Innere; die Enden bleiben, wie sie sind
    if not inner.any():
        return None
    k0 = np.abs(_kruemmung(z)[inner]).max()
    zn = z
    for sigma in (8.0, 12.0, 16.0, 20.0, 25.0, 30.0, 36.0):
        pad = int(3 * sigma) + 1
        a0, a1 = (z[6] - z[0]) / 6.0, (z[-1] - z[-7]) / 6.0
        zp = np.r_[z[0] - a0 * np.arange(pad, 0, -1), z, z[-1] + a1 * np.arange(1, pad + 1)]
        zs = ndimage.gaussian_filter1d(zp, sigma, mode="nearest")[pad:pad + len(z)]
        zn = z + (zs - z) * w
        if np.abs(_kruemmung(zn)[inner]).max() <= 1.0 / r_ziel:
            break
    dz = zn - z
    if np.abs(dz).max() > dz_max:
        dz *= dz_max / np.abs(dz).max()
    for zarr, sl in parts:
        zarr += np.interp(sl, g, dz)
    # Einmündungen entlang der Linie nachführen
    line_ids = {r["id"] for r in rs}
    n_side = 0
    for r in rs:
        for nid, i_end in ((r["nodes"][0], 0), (r["nodes"][-1], -1)):
            h0 = float(rec(r)[2][i_end])
            for c, c0 in node.get(nid, ()):
                if c["id"] in line_ids:
                    continue
                h = float(rec(c)[2][0 if c0 else -1])
                if abs(h - h0) > 0.005:
                    e = _Ray(c, c0, rec, node)
                    e.shift(h0 - h, min(max(AUSLAUF, float(np.sqrt(6.0 * abs(h0 - h) * R_MIN))), 0.9 * e.len))
                    n_side += 1
    k1 = np.abs(_kruemmung(z + dz)[inner]).max()
    return 1.0 / max(k0, 1e-9), 1.0 / max(k1, 1e-9), float(np.abs(dz).max()), n_side


def harmonize(ways, roads, verbose=False):
    """ways: {id: (isb, xy, z, extra)} von chains – z wird durch geglättete Kopien ersetzt, fehlende Wege ergänzt."""
    import bridges
    import roads as R
    drive = [r for r in roads if r["hw"] in DRIVE and not r["tunnel"] and len(r["xy"]) >= 2]
    node = defaultdict(list)
    for r in drive:
        node[r["nodes"][0]].append((r, True))
        if r["nodes"][-1] != r["nodes"][0]:
            node[r["nodes"][-1]].append((r, False))
    # Ziele: alle Knoten mit Brücke; zusätzlich (MAIN_TOO) Knoten, an denen zwei Hauptstraßen-Wege (chains.CHAIN_HW)
    # aufeinandertreffen – dort enden Streckenzüge ebenfalls mit Gefälleknick (z. B. Bismarckstraße hinter der Brücke).
    main = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
            "tertiary", "tertiary_link"}
    targets = {nid: lst for nid, lst in node.items() if len(lst) >= 2 and (
        any(r["bridge"] for r, _ in lst) or (MAIN_TOO and sum(r["hw"] in main for r, _ in lst) >= 2))}
    own = set()

    def rec(r):
        wid = r["id"]
        if wid not in ways:
            if r["bridge"]:
                s, xy, z, zg = bridges.profile(r)
                ways[wid] = (True, np.asarray(xy, float), np.array(z, float), np.asarray(zg, float))
            else:
                xy, z = R.road_profile(r)
                ways[wid] = (False, np.asarray(xy, float), np.array(z, float), None)
        elif wid not in own:
            isb, xy, z, extra = ways[wid]
            ways[wid] = (isb, np.asarray(xy, float), np.array(z, float), extra)       # eigene, beschreibbare Kopie
        own.add(wid)
        return ways[wid]

    def rays(nid):
        out = [_Ray(r, at0, rec, node) for r, at0 in node[nid]]
        return [e for e in out if e.first_len >= 0.5]

    stat = dict(knoten=0, hoehe=0, gefaelle=0, nachzug=0, max_stufe=0.0, max_knick=0.0)
    byid = {r["id"]: r for r in drive}
    # Datenfehler vorab aussondern: Knoten mit Höhenstufe > STEP_MAX und alles im Umkreis von SCHUTZ Metern bleibt, wie
    # es ist (sonst zieht der Ausgleich an den Nachbarknoten die Umgebung um Meter mit – Römerstraße am Hbf: 1,8 m).
    skip, bad_xy = set(), []
    nxy = {}
    for r in drive:
        nxy[r["nodes"][0]] = r["xy"][0]
        nxy[r["nodes"][-1]] = r["xy"][-1]
    for nid in targets:
        ends = rays(nid)
        if len(ends) < 2:
            continue
        hb = [e.h for e in ends if e.bridge] or [e.h for e in ends if e.road["hw"] in MAIN_HW] or [e.h for e in ends]
        d = max(abs(e.h - float(np.mean(hb))) for e in ends)
        if d > STEP_MAX:
            skip.add(nid)
            bad_xy.append(np.asarray(nxy[nid], float))
            stat.setdefault("uebersprungen", []).append((nid, round(d, 2)))
    if bad_xy:
        B = np.array(bad_xy)
        for nid in targets:
            if nid not in skip and np.min(np.hypot(*(B - np.asarray(nxy[nid], float)).T)) < SCHUTZ:
                skip.add(nid)
    stat["geschuetzt"] = len(skip)
    for runde in range(RUNDEN + 1):
        _round(runde, targets, rays, rec, node, byid, stat, verbose, only_height=(runde == RUNDEN), skip=skip)
    stat["linien"] = {}
    for name, ids in LINES.items():
        res = smooth_line(ids, rec, node, byid)
        if res is not None:
            stat["linien"][name] = dict(R_vorher=round(res[0]), R_nachher=round(res[1]), max_dz=round(res[2], 2), einmuendungen=res[3])
    return stat


def _round(runde, targets, rays, rec, node, byid, stat, verbose, only_height, skip):
    # 1. gemeinsame Höhe
    for nid in targets:
        ends = rays(nid)
        if len(ends) < 2:
            continue
        hb = [e.h for e in ends if e.bridge]
        if not hb:                                  # Hauptstraßenknoten ohne Brücke: Höhe der Hauptstraßen-Enden
            hb = [e.h for e in ends if e.road["hw"] in MAIN_HW] or [e.h for e in ends]
        h = float(np.mean(hb))
        if runde == 0:
            stat["max_stufe"] = max(stat["max_stufe"], max(abs(e.h - h) for e in ends))
        if nid in skip or max(abs(e.h - h) for e in ends) > STEP_MAX:
            continue
        for e in ends:
            dz = h - e.h
            if abs(dz) > 0.005:
                e.shift(dz, min(max(AUSLAUF, float(np.sqrt(6.0 * abs(dz) * R_MIN))), 0.9 * e.len))
                stat["hoehe"] += 1
        stat["knoten"] += runde == 0
    if only_height:
        return
    # 2. gemeinsames Gefälle des durchgehenden Paars (je Knoten EIN Paar: das geradeste; die Linie, die von einer
    #    Brücke kommt, hat an Gabelungen Vorrang – z. B. Brückenabfahrt vor Sofienstraße in die Bismarckstraße).
    #    Ein Versuch mit mehreren Paaren je Knoten hat Höhen um Meter verschoben und ist verworfen.
    moved = set()
    for nid in targets:
        if nid in skip:
            continue
        ends = rays(nid)
        best = None
        for i in range(len(ends)):
            for j in range(i + 1, len(ends)):
                a, b = ends[i], ends[j]
                if not (a.bridge or b.bridge or (a.road["hw"] in MAIN_HW and b.road["hw"] in MAIN_HW)):
                    continue
                ang = np.degrees(np.arccos(float(np.clip(a.dir @ b.dir, -1, 1))))
                if ang < THROUGH_DEG:
                    continue
                score = (ang + (15 if a.bridge_near or b.bridge_near else 0)
                         + (10 if a.road["hw"] == b.road["hw"] else 0) + (10 if a.bridge and b.bridge else 0))
                if best is None or score > best[0]:
                    best = (score, a, b)
        if best is None:
            continue
        _, a, b = best
        ga, gb = a.grade(), b.grade()
        kink = ga + gb                                   # 0 = glatt
        if runde == 0:
            stat["max_knick"] = max(stat["max_knick"], abs(kink) * 100)
        if abs(kink) > KINK_MAX:                         # gröbere Knicke: Datenfehler (z. B. 3-m-Brückenstück, Fähranleger)
            continue
        if abs(kink) >= 0.002:
            wa, wb = (2.0 if a.bridge else 1.0), (2.0 if b.bridge else 1.0)
            G = (-ga * wa + gb * wb) / (wa + wb)         # gemeinsame Steigung in Richtung a -> b
            for e, want in ((a, -G), (b, G)):
                dg = float(np.clip(want - e.grade(), -DG_MAX, DG_MAX))
                # Die Form s·(1−s/L)² hat am Knoten die Krümmung 4·dg/L -> für Halbmesser >= R_MIN: L >= 4·dg·R_MIN
                L = float(np.clip(4.0 * R_MIN * abs(dg), L_MIN, L_MAX))
                e.bend(dg, min(L, 0.9 * e.len))
                moved.update(e.ids)
            stat["gefaelle"] += 1
        # 2b (smooth_through: Kuppen über jeden Knoten hinweg ausrunden) ist ABGESCHALTET: überlappende Fenster
        # benachbarter Knoten schaukelten sich über die Runden auf (Höhenänderungen bis 2,9 m, 667 Wege > 0,5 m).
        # Einzelne enge Kuppen stattdessen gezielt über LINES/smooth_line ausrunden.
        if AUSRUNDEN_ALLE and smooth_through(a, b):
            moved.update(a.ids + b.ids)
            stat["ausgerundet"] = stat.get("ausgerundet", 0) + 1
    # 3. Einmündungen an bewegten Wegen nachführen (Höhe der durchgehenden Straße gilt)
    todo = set()
    for wid in moved:
        todo.update(byid[wid]["nodes"][i] for i in (0, -1))
    for nid in todo:
        lst = node.get(nid, ())
        if len(lst) < 2:
            continue
        hs = [(float(rec(r)[2][0 if at0 else -1]), r, at0) for r, at0 in lst]
        ref = [h for h, r, _ in hs if r["id"] in moved]
        if not ref:
            continue
        h0 = float(np.mean(ref))
        for h, r, at0 in hs:
            if r["id"] in moved or abs(h - h0) <= 0.005:
                continue
            e = _Ray(r, at0, rec, node)
            e.shift(h0 - h, min(max(AUSLAUF, float(np.sqrt(6.0 * abs(h0 - h) * R_MIN))), 0.9 * e.len))
            stat["nachzug"] += 1


def node_heights(ways, roads):
    """{Knoten: mittlere Endhöhe der Wege im Wörterbuch} – für chains.NODEH nach dem Angleichen."""
    acc = defaultdict(list)
    for r in roads:
        rec = ways.get(r["id"])
        if rec is None or len(rec[2]) == 0:
            continue
        acc[r["nodes"][0]].append(float(rec[2][0]))
        acc[r["nodes"][-1]].append(float(rec[2][-1]))
    return {nid: float(np.mean(v)) for nid, v in acc.items()}


def joint_stats(ways, roads):
    """Kontrolle: Stufe (m) und Knick (Prozentpunkte über FIT m) an allen durchgehenden Brückenübergängen."""
    drive = [r for r in roads if r["hw"] in DRIVE and not r["tunnel"] and r["id"] in ways]
    node = defaultdict(list)
    for r in drive:
        node[r["nodes"][0]].append((r, True))
        if r["nodes"][-1] != r["nodes"][0]:
            node[r["nodes"][-1]].append((r, False))
    rec = lambda r: ways[r["id"]]
    out = []
    for nid, lst in node.items():
        if len(lst) < 2 or not any(r["bridge"] for r, _ in lst):
            continue
        ends = [_Ray(r, at0, rec, node) for r, at0 in lst]
        ends = [e for e in ends if e.first_len >= 0.5]
        for i in range(len(ends)):
            for j in range(i + 1, len(ends)):
                a, b = ends[i], ends[j]
                if not (a.bridge or b.bridge):
                    continue
                ang = np.degrees(np.arccos(float(np.clip(a.dir @ b.dir, -1, 1))))
                if ang < THROUGH_DEG:
                    continue
                p = ways[a.road["id"]][1][0 if a.at_start else -1]
                out.append((abs(a.h - b.h), abs(a.grade() + b.grade()) * 100, p, a.road, b.road))
    return out


def all_steps(ways, roads):
    """Höhenstufen an ALLEN Knoten zwischen Wegen im Wörterbuch (Kontrolle des Nachzugs)."""
    drive = [r for r in roads if r["hw"] in DRIVE and not r["tunnel"] and r["id"] in ways]
    node = defaultdict(list)
    for r in drive:
        node[r["nodes"][0]].append(float(ways[r["id"]][2][0]))
        node[r["nodes"][-1]].append(float(ways[r["id"]][2][-1]))
    return np.array([max(v) - min(v) for v in node.values() if len(v) >= 2])


if __name__ == "__main__":
    import copy
    import pickle

    import bridges
    import chains
    import roads as R
    import tunnels
    roads = R.load_roads()
    bridges.init_ground_ends(roads)
    chains.build(roads, use_cache=True)
    tunnels.init(roads)
    d = pickle.load(open(chains.CACHE, "rb"))
    ways = copy.deepcopy(d["ways"])
    st = harmonize(ways, roads)
    byid = {r["id"]: r for r in roads}
    w0 = copy.deepcopy(d["ways"])
    for wid in ways:                                          # Vorher-Werte auf demselben Wegebestand
        if wid not in w0:
            r = byid[wid]
            if r["bridge"]:
                s, xy, z, zg = bridges.profile(r)
                w0[wid] = (True, np.asarray(xy, float), np.array(z, float), zg)
            else:
                xy, z = R.road_profile(r)
                w0[wid] = (False, np.asarray(xy, float), np.array(z, float), None)
    for label, W in (("vorher", w0), ("nachher", ways)):
        js = joint_stats(W, roads)
        stp = np.array([j[0] for j in js])
        kn = np.array([j[1] for j in js])
        al = all_steps(W, roads)
        print(f"{label}: {len(js)} durchgehende Brückenübergänge | Stufe > 2 cm: {int((stp > 0.02).sum())}, > 10 cm: {int((stp > 0.1).sum())}, max {stp.max() * 100:.1f} cm"
              f" | Knick > 1 Pp: {int((kn > 1).sum())}, > 2: {int((kn > 2).sum())}, > 4: {int((kn > 4).sum())}, max {kn.max():.1f} Pp"
              f" | Stufen an allen Knoten > 2 cm: {int((al > 0.02).sum())}")
    js = sorted(joint_stats(ways, roads), key=lambda j: -j[1])
    print("größte verbleibende Knicke:")
    for stp_, kn_, p_, ra, rb in js[:12]:
        print(f"   {kn_:5.1f} Pp  E{p_[0]:.0f} N{p_[1]:.0f}  {(ra['name'] or ra['ref'] or ra['hw'])[:22]:22s} {ra['hw']:12s} {'B' if ra['bridge'] else 'S'} {ra['line'].length:5.0f} m -> {'B' if rb['bridge'] else 'S'} {rb['line'].length:5.0f} m ({rb['hw']})")
    ch = [(float(np.abs(np.asarray(ways[w][2]) - np.asarray(w0[w][2])).max()), w) for w in ways]
    ch = [c for c in ch if c[0] > 0.01]
    print("Statistik:", st, "| geänderte Wege:", len(ch), "| größte Höhenänderung:", round(max(c[0] for c in ch), 2), "m",
          "| Änderung > 0,5 m:", sum(c[0] > 0.5 for c in ch))
    if "--liste" in __import__("sys").argv:
        import shapely
        print("größte Höhenänderungen:")
        for c, w in sorted(ch, reverse=True)[:14]:
            r = byid[w]
            i = int(np.argmax(np.abs(np.asarray(ways[w][2]) - np.asarray(w0[w][2]))))
            pxy = ways[w][1][i]
            print(f"   {c:5.2f} m  E{pxy[0]:.0f} N{pxy[1]:.0f}  {(r['name'] or r['ref'] or r['hw'])[:24]:24s} {r['hw']:12s} {'Brücke' if r['bridge'] else 'Straße'} {r['line'].length:5.0f} m")
        hist = np.array([c for c, _ in ch])
        print("Verteilung der Änderungen (m):", {f"<{b}": int((hist < b).sum()) for b in (0.05, 0.1, 0.2, 0.5, 1.0, 5.0)})
