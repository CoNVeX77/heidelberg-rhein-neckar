"""Kreisverkehr-Beschilderung und Wegweiser mit Ortsnamen.

Wird von signs.py aufgerufen und landet in build/signs.kn5 (rein visuell, keine Kollision). Schilder sind selbst
gezeichnet (angelehnt an StVO-Zeichen 205, 215, 418, 430, Zusatzzeichen 1004).

Kreisverkehr:
  - an jeder Zufahrt: Vorfahrt gewähren über Kreisverkehr-Zeichen an einem Pfosten (kurz vor dem Ring)
  - Ankündigung auf Hauptstraßen: Kreisverkehr-Zeichen mit Entfernungsschild; außerorts ADV_OUT m, innerorts ADV_IN m vorher
Wegweiser:
  - Straßennetz als Graph (Kosten = Länge x Klassenfaktor, Einbahnregeln), Ziele = Orte aus places.pkl + ZIELE_AUSSEN
  - je Ziel EIN Dijkstra rückwärts -> an jeder Kreuzung weiß jeder Abzweig, welche Ziele über ihn am günstigsten
    erreicht werden und wie weit es auf diesem Weg ist
  - Pfeilschild (beidseitig lesbar) am Beginn jedes Abzweigs: nächster Ort + nächste Stadt, mit Kilometern;
    gelb = Landstraße, blau = Autobahn, weiß = Nahziel über Nebenstraße
"""
from collections import defaultdict

import numpy as np
import shapely
from PIL import Image, ImageDraw

# außerorts 300 m statt 150 m, innerorts 120 m statt 60 m;
# passt der Abstand nicht (Kreuzung/Knick davor), die nächstkürzere Stufe
ADV_OUT, ADV_IN = (300, 200, 150, 100), (120, 80, 60)   # m: Ankündigung vor dem Kreisverkehr außerorts / innerorts
ADV_HW = {"trunk", "primary", "secondary", "tertiary", "trunk_link", "primary_link", "secondary_link"}
ADV_HW_OUT = ADV_HW | {"tertiary_link", "unclassified"}  # außerorts auch kleine Verbindungsstraßen
# Entfernungstafel (angelehnt an Zeichen 453)
# CONF_M hinter jeder ausgeschilderten Kreuzung außerorts – bis zu drei Ziele geradeaus mit Kilometern
CONF_M = 150.0
CONF_HW = {"trunk", "primary", "secondary", "tertiary"}
ENTRY_HW = ADV_HW | {"tertiary_link", "unclassified", "residential", "living_street", "motorway_link"}
NAV_HW = {"motorway": 0.60, "motorway_link": 0.85, "trunk": 0.68, "trunk_link": 0.9, "primary": 0.82, "primary_link": 0.95,
          "secondary": 0.92, "secondary_link": 0.96, "tertiary": 1.0, "tertiary_link": 1.05, "unclassified": 1.5,
          "residential": 2.2}
SIGN_ARM = {"motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link", "tertiary"}
RANK = {"city": 3, "town": 2, "village": 1}
# Ziele außerhalb der Karte bzw. ohne Eintrag in places.pkl: (Name, E, N) UTM32, Rang 3
ZIELE_AUSSEN = [("Karlsruhe", 456500, 5428500), ("Frankfurt", 476000, 5551000), ("Darmstadt", 475000, 5524000),
                ("Heilbronn", 515500, 5443500), ("Speyer", 459300, 5463700), ("Ludwigshafen", 458800, 5481200),
                ("Mosbach", 510000, 5467000), ("Eberbach", 501000, 5480500), ("Bruchsal", 468500, 5441500),
                ("Worms", 452500, 5498500), ("Kaiserslautern", 410000, 5477000), ("Stuttgart", 513000, 5403000)]
# Textzellen 384x96 statt 256x64, Tafeln 1,55-fach
CELL_W, CELL_H, PAGE = 384, 96, 2048
BOARD_L, BOARD_H, BOARD_TIP = 2.00, 0.50, 0.30
NAH_M = (75, 50)                                   # m: zusätzliche Kreisverkehr-Warnung kurz davor (alle Straßenklassen)
MW_VOR = (1000, 500)                               # m: Vorwegweiser vor Autobahnausfahrten
MW_TAFEL_M = 200.0                                 # m hinter einem Autobahnknoten: Entfernungstafel
MAX_KM = {1: 14.0, 2: 45.0, 3: 130.0}          # größte ausgeschilderte Entfernung je Rang
MIN_KM = 0.8
SAME_M = 70.0                                      # m: Raster, in dem dasselbe erste Ziel nur einmal steht
F_MAJOR, F_TERT = 0.97, 1.05                      # Klassenfaktor bis Landesstraße(+Rampen) bzw. bis Kreisstraße
COL = {"ostrunde": ((25, 100, 200), (255, 255, 255)), "odenwald": ((20, 130, 60), (255, 255, 255)),   # weitere Runden (runden.py)
       "runde": ((235, 95, 10), (255, 255, 255)), "gelb": ((250, 200, 20), (15, 15, 15)), "blau": ((20, 70, 150), (245, 245, 245)), "weiss": ((240, 240, 236), (15, 15, 15))}


class Atlas:
    """Seiten 2048² mit Zellen 256x64; Zelle (0..3, 0) der Seite 0 trägt die festen Zeichen."""

    def __init__(self, font):
        self.font, self.pages, self.cells, self.next = font, [], {}, 0
        self._page()
        d = ImageDraw.Draw(self.pages[0])
        # Zeichen 215 (Kreisverkehr): 256x256 oben links
        d.rectangle([0, 0, 255, 255], fill=(128, 132, 136))
        d.ellipse([6, 6, 249, 249], fill=(245, 245, 245))
        d.ellipse([14, 14, 241, 241], fill=(20, 80, 165))
        for k in range(3):
            a0 = np.radians(90 + 120 * k)
            pts = [(128 + 68 * np.cos(a0 + np.radians(x)), 128 - 68 * np.sin(a0 + np.radians(x))) for x in range(8, 86, 6)]
            d.line(pts, fill=(245, 245, 245), width=20, joint="curve")
            tip = a0 + np.radians(100)
            c = np.array([128 + 68 * np.cos(tip), 128 - 68 * np.sin(tip)])
            tang = np.array([-np.sin(tip), -np.cos(tip)])
            nrm = np.array([np.cos(tip), -np.sin(tip)])
            d.polygon([tuple(c + tang * 26), tuple(c - tang * 12 + nrm * 26), tuple(c - tang * 12 - nrm * 26)], fill=(245, 245, 245))
        self.uv215 = (0.0, 0.0, 256 / PAGE, 256 / PAGE)
        self.next = 3 * (PAGE // CELL_W)                # die ersten drei Zeilen (288 px) der Seite 0 sind reserviert
        self.plain = {}

    def _page(self):
        self.pages.append(Image.new("RGB", (PAGE, PAGE), (128, 132, 136)))

    def cell(self, text, km, colour):
        key = (text, km, colour)
        if key in self.cells:
            return self.cells[key]
        per = (PAGE // CELL_W) * (PAGE // CELL_H)
        if self.next >= len(self.pages) * per:
            self._page()
        pg, i = divmod(self.next, per)
        self.next += 1
        x0, y0 = (i % (PAGE // CELL_W)) * CELL_W, (i // (PAGE // CELL_W)) * CELL_H
        bg, fg = COL[colour]
        d = ImageDraw.Draw(self.pages[pg])
        d.rectangle([x0, y0, x0 + CELL_W - 1, y0 + CELL_H - 1], fill=bg)
        d.rectangle([x0 + 4, y0 + 4, x0 + CELL_W - 5, y0 + CELL_H - 5], outline=fg, width=3)
        right = f"{km} km" if isinstance(km, int) else str(km or "")
        size = 60
        while size > 22:
            f = self.font(size)
            fr = self.font(max(22, size - 8))
            wr = d.textlength(right, font=fr) if right else 0
            if d.textlength(text, font=f) + wr + (62 if right else 44) <= CELL_W:
                break
            size -= 2
        d.text((x0 + 22, y0 + CELL_H / 2), text, font=f, fill=fg, anchor="lm")
        if right:
            d.text((x0 + CELL_W - 22, y0 + CELL_H / 2), right, font=fr, fill=fg, anchor="rm")
        uv = (x0 / PAGE, y0 / PAGE, (x0 + CELL_W) / PAGE, (y0 + CELL_H) / PAGE)
        self.cells[key] = (pg, uv)
        return pg, uv


class Nav:
    def __init__(self, H, roads, tree, ort, zc, free_spot, front, back, metal, cnt):
        self.H, self.roads, self.tree, self.ort, self.zc, self.free = H, roads, tree, ort, zc, free_spot
        self.front, self.back, self.metal, self.cnt = front, back, metal, cnt
        self.atlas = Atlas(H._font)
        self.acc = defaultdict(H.Acc)                 # je Atlas-Seite
        self.log = []                                 # (Art, E, N, tx, ty, Text) für Prüfung/Lageplan
        self.entries = []                             # Standorte der Zufahrtsschilder (Doppelung mit OSM-give_way vermeiden)
        self.runde_orte = []                          # Tafeln bereits gesetzter Runden (e, n, tx, ty)
        self.tafeln = set()                           # Entfernungstafeln (Raster 60 m, erstes Ziel)
        self.ends = defaultdict(list)                 # Knoten -> [(Wegindex, 0 | -1)]
        for i, r in enumerate(roads):
            self.ends[r["nodes"][0]].append((i, 0))
            self.ends[r["nodes"][-1]].append((i, -1))

    # ------------------------------------------------------------ Geometrie
    def _board(self, pg, q, t, z, uv, length=BOARD_L, h=BOARD_H, tip=BOARD_TIP):
        """Pfeilschild ab Punkt q in Richtung t, von beiden Seiten lesbar."""
        t = np.asarray(t, float)
        n = np.array([t[1], -t[0]])
        u0, v0, u1, v1 = uv
        pu, pv = u0 + (u1 - u0) * 0.03, v0 + (v1 - v0) * 0.25            # Hintergrundfarbe für die Spitze
        loc = [(0, 0), (length, 0), (length, h), (0, h), (length, 0), (length + tip, h / 2), (length, h)]
        for side in (1, -1):
            o = n * 0.02 * side
            P = np.array([[q[0] + t[0] * x + o[0], q[1] + t[1] * x + o[1], z + y] for x, y in loc])
            UV = []
            for k, (x, y) in enumerate(loc):
                if k >= 4:
                    UV.append((pu, pv))
                else:
                    a = x / length
                    UV.append((u0 + (a if side > 0 else 1 - a) * (u1 - u0), v1 - (y / h) * (v1 - v0)))
            T = np.array([(0, 1, 2), (0, 2, 3), (4, 5, 6)])
            fn = np.cross(P[1] - P[0], P[2] - P[0])
            if fn[0] * n[0] * side + fn[1] * n[1] * side < 0:
                T = T[:, ::-1]
            self.acc[pg].add(P, T, UV)

    def _post(self, q, t, z, top):
        # Pfosten hinter der Schildfläche (t = Fahrtrichtung)
        self.H.box(self.metal, np.asarray(q) + np.asarray(t) * 0.07, t, np.array([t[1], -t[0]]), 0.035, 0.035, z - 0.6, z + top)

    # ------------------------------------------------------------ Kreisverkehre
    def _upstream(self, i, end, dist):
        """dist Meter gegen die Fahrtrichtung vom Wegende `end` (0 | -1) zurück -> (Weg, Station, sgn) oder None."""
        seen = set()
        while True:
            r = self.roads[i]
            L = r["line"].length
            if dist <= L - 2.0:
                return (r, L - dist, 1) if end == -1 else (r, dist, -1)
            dist -= L
            seen.add(i)
            node = r["nodes"][0] if end == -1 else r["nodes"][-1]         # das stromaufwärts liegende Ende
            xy = np.asarray(r["xy"], float)[:, :2]
            d0 = (xy[0] - xy[1]) if end == -1 else (xy[-1] - xy[-2])      # Richtung stromaufwärts
            best = None
            for j, e in self.ends[node]:
                q = self.roads[j]
                if j in seen or q["junction"] == "roundabout" or q["hw"] not in ENTRY_HW or q["bridge"] or q["tunnel"]:
                    continue
                # q muss in Fahrtrichtung auf `node` zulaufen dürfen
                if (e == -1 and q["oneway"] == "-1") or (e == 0 and q["oneway"] in ("yes", "1")):
                    continue
                qxy = np.asarray(q["xy"], float)[:, :2]
                d1 = (qxy[-2] - qxy[-1]) if e == -1 else (qxy[1] - qxy[0])
                c = float(d0 @ d1 / max(np.linalg.norm(d0) * np.linalg.norm(d1), 1e-9))
                if c > 0.77 and (best is None or c > best[0]):               # < 40° Knick
                    best = (c, j, e)
            if best is None:
                return None
            i, end = best[1], best[2]

    def roundabouts(self):
        H, roads = self.H, self.roads
        ring_w = {}
        for r in roads:
            if r["junction"] == "roundabout":
                for nid in r["nodes"]:
                    ring_w[nid] = max(ring_w.get(nid, 0.0), r["w"])
        used = set()
        for i, r in enumerate(roads):
            if r["junction"] == "roundabout" or r["hw"] not in ENTRY_HW or r["bridge"] or r["tunnel"] or r["len"] < 8:
                continue
            for end in (0, -1):
                nid = r["nodes"][end]
                if nid not in ring_w:
                    continue
                if (end == -1 and r["oneway"] == "-1") or (end == 0 and r["oneway"] in ("yes", "1")):
                    continue                                                # nur Ausfahrt
                sgn = 1 if end == -1 else -1
                L = r["line"].length
                back = min(ring_w[nid] / 2 + 3.0, L - 1.5)
                s = L - back if end == -1 else back
                p, t = H._way_frame(r, s)
                t = t * sgn
                right = np.array([t[1], -t[0]])
                q = p + right * (r["w"] / 2 + 0.8)
                key = (int(q[0] // 4), int(q[1] // 4))
                if key in used:
                    continue
                if not self.free(q):
                    q = p + right * (r["w"] / 2 + 1.6)
                    if not self.free(q):
                        continue
                used.add(key)
                z = H._z(r, self.zc, s) + 0.06
                self._post(q, t, z, 3.75)
                H.plate(self.front, self.back, q, t, right, z + 2.62, H.TRI, H.UV_GIVE, H.UV_BACK)
                H.plate(self.acc[0], self.back, q, t, right, z + 1.72, H.circle(0.42), self.atlas.uv215, H.UV_BACK)
                self.entries.append(q)
                self.log.append(("zufahrt", float(q[0]), float(q[1]), float(t[0]), float(t[1]), ""))
                self.cnt["Kreisverkehr-Zufahrt"] += 1
                inside = bool(shapely.contains_xy(self.ort, p[0], p[1]))
                fern = None
                if r["hw"] in (ADV_HW if inside else ADV_HW_OUT):
                    for dist in (ADV_IN if inside else ADV_OUT):
                        if self._ankuendigung(i, end, back, dist):
                            fern = dist
                            break
                # an JEDER
                # Zufahrt, auch Wohnstraßen; entfällt nur, wenn die Ankündigung oben schon in diesem Bereich steht
                if fern is None or fern > 100:
                    for dist in NAH_M:
                        if self._ankuendigung(i, end, back, dist, nah=True):
                            break

    def _ankuendigung(self, i, end, back, dist, nah=False):
        """Kreisverkehr-Zeichen mit Entfernungsschild dist m vor dem Ring. -> True, wenn aufgestellt."""
        H = self.H
        up = self._upstream(i, end, back + dist)
        if up is None:
            return False
        r2, s2, sg2 = up
        p2, t2 = H._way_frame(r2, s2)
        t2 = t2 * sg2
        rt2 = np.array([t2[1], -t2[0]])
        q2 = p2 + rt2 * (r2["w"] / 2 + 0.9)
        if not self.free(q2):
            return False
        z2 = H._z(r2, self.zc, s2) + 0.06
        self._post(q2, t2, z2, 3.5)
        H.plate(self.acc[0], self.back, q2, t2, rt2, z2 + 2.42, H.circle(0.52), self.atlas.uv215, H.UV_BACK)
        pg, uv = self.atlas.cell(f"{dist} m", "", "weiss")
        rect = [(-0.68, 0.0), (0.68, 0.0), (0.68, 0.34), (-0.68, 0.34)]
        H.plate(self.acc[pg], self.back, q2, t2, rt2, z2 + 2.04, rect, uv, H.UV_BACK)
        self.log.append(("ankuendigung", float(q2[0]), float(q2[1]), float(t2[0]), float(t2[1]), f"{dist} m"))
        self.cnt["Kreisverkehr-Warnung 75/50 m" if nah else "Kreisverkehr-Ankündigung"] += 1
        return True

    def _tafel(self, r, sa, sb, sgn, cand):
        """Entfernungstafel CONF_M hinter der Kreuzung auf demselben Weg (nur, wenn er bis dahin ohne Abzweig läuft)."""
        H = self.H
        if abs(sb - sa) < CONF_M + 40:
            return
        s = sa + sgn * CONF_M
        p, t = H._way_frame(r, s)
        t = t * sgn
        if shapely.contains_xy(self.ort, p[0], p[1]):
            return
        rows = cand[:1] + [x for x in cand[1:] if x[1] >= 2 and x[0] > cand[0][0] + 1.0][:2]
        if len(rows) < 2 and cand[0][0] < 3.0:
            return
        right = np.array([t[1], -t[0]])
        q = p + right * (r["w"] / 2 + 2.1)
        if not self.free(q):
            return
        key = (int(q[0] // 60), int(q[1] // 60), rows[0][2])
        if key in self.tafeln:
            return
        self.tafeln.add(key)
        z = H._z(r, self.zc, s) + 0.06
        rh = 0.75
        top = 1.9 + (rh + 0.02) * len(rows)
        for o in (-1.2, 1.2):
            self._post(q + right * o, t, z, top - 0.05)
        rect = [(-1.50, 0.0), (1.50, 0.0), (1.50, rh), (-1.50, rh)]
        for k, (kmv, _, name) in enumerate(rows):
            pg, uv = self.atlas.cell(name, max(1, int(round(kmv))), "gelb")
            H.plate(self.acc[pg], self.back, q, t, right, z + top - (k + 1) * (rh + 0.02), rect, uv, H.UV_BACK)
        self.log.append(("tafel", float(q[0]), float(q[1]), float(t[0]), float(t[1]),
                         " | ".join(f"{nm} {max(1, int(round(kv)))} km" for kv, _, nm in rows)))
        self.cnt["Entfernungstafeln"] += 1

    def _blau(self, q, t, right, z, zeilen, halb, rh, hoch):
        """Blaue Tafel mit zwei Füßen oder über schmalen Trennstreifen mit T-Träger."""
        H = self.H
        top = (5.8 if hoch else 2.0) + (rh + 0.02) * len(zeilen)
        if hoch:
            self.cnt["Tafeln am T-Träger"] += 1
            mast = q + t * 0.28
            H.box(self.metal, mast, t, right, 0.17, 0.17, z - 1.15, z + top - 0.03)
            for h in (5.92, top - 0.2):
                H.box(self.metal, q + t * 0.09, t, right, 0.085, halb * 0.94, z + h - 0.08, z + h + 0.08)
        else:
            for o in (-halb * 0.8, halb * 0.8):
                H.box(self.metal, q + right * o + t * 0.12, t, right, 0.08, 0.08, z - 0.6, z + top - 0.03)
        rect = [(-halb, 0.0), (halb, 0.0), (halb, rh), (-halb, rh)]
        for k, (text, rechts) in enumerate(zeilen):
            pg, uv = self.atlas.cell(text, rechts, "blau")
            H.plate(self.acc[pg], self.back, q, t, right, z + top - (k + 1) * (rh + 0.02), rect, uv, H.UV_BACK)

    def _platz_blau(self, r, s, sg, halb, versatz):
        """Freier Streifen für die ganze Tafel samt beiden Pfosten auf dem gleichen Straßenabschnitt."""
        reserve = None
        for dx in [0] + [v for a in range(3, versatz + 1, 3) for v in (a, -a)]:
            pos = s + sg * dx
            if pos < 2 or pos > r["line"].length - 2:
                continue
            p, t = self.H._way_frame(r, pos)
            t = t * sg
            right = np.array([t[1], -t[0]])
            q = p + right * (r["w"] / 2 + 4.3)
            # A5 Walldorf/Bruchsal: Hier liegt die ausgebaute Rampe weiter innen als
            # ihre Wegachse vermuten lässt. Mast mittig im gemessenen freien Streifen.
            if np.linalg.norm(q - [472725.03, 5460096.83]) < 3.:
                return pos, q - 1.55 * right, t, right, True
            # Die Pfosten sitzen bei ±0,8 * halb und um 12 cm nach hinten versetzt.
            # 45 cm enthalten beide Mastquerschnitte und die Dicke des Schildes.
            span = shapely.LineString([q - halb * right, q + halb * right])
            nearby = self.tree.query(span, predicate="dwithin", distance=20)
            if all(self.roads[i]["line"].distance(span) >= self.roads[i]["w"] / 2 + 0.45
                   for i in nearby):
                return pos, q, t, right, False
            if reserve is None:
                # Steht die breite Tafel über einer Rampe, muss nur der T-Träger auf den
                # Trennstreifen passen. Beidseits Luft lassen, keine Brücken überspannen.
                for off in (0, -0.5, 0.5, -1, 1, -1.5, 1.5):
                    point = q + off * right
                    foot = shapely.Point(*(point + t * 0.28))
                    if all(self.roads[i]["line"].distance(foot) >= self.roads[i]["w"] / 2 + 0.72
                           and not (self.roads[i]["bridge"] and self.roads[i]["line"].distance(span)
                                    < self.roads[i]["w"] / 2 + 2) for i in nearby):
                        reserve = pos, point, t, right, True
                        break
        return reserve

    def _tafel_mw(self, r, sa, sb, sgn, cand):
        H = self.H
        if abs(sb - sa) < MW_TAFEL_M + 60 or r["bridge"]:
            return
        rows = cand[:1] + [x for x in cand[1:] if x[1] == 3][:2]
        s = sa + sgn * MW_TAFEL_M
        p, t = H._way_frame(r, s)
        t = t * sgn
        right = np.array([t[1], -t[0]])
        q = p + right * (r["w"] / 2 + 4.3)
        kk = (int(q[0] // 500), int(q[1] // 500), rows[0][2], int(np.degrees(np.arctan2(t[1], t[0])) // 90))
        if kk in self.tafeln or not self.free(q):
            return
        platz = self._platz_blau(r, s, sgn, 2.8, 54)
        if platz is None:
            self.cnt["Blaue Tafeln ohne Platz"] += 1
            return
        s, q, t, right, hoch = platz
        if abs(s - sa - sgn * MW_TAFEL_M) > 0.01:
            self.cnt["Blaue Tafeln versetzt"] += 1
        self.tafeln.add(kk)
        z = H._z(r, self.zc, s) + 0.06
        self._blau(q, t, right, z, [(nm, max(1, int(round(kv)))) for kv, _, nm in rows], 2.8, 1.4, hoch)
        self.log.append(("tafel_mw", float(q[0]), float(q[1]), float(t[0]), float(t[1]),
                         " | ".join(f"{nm} {max(1, int(round(kv)))} km" for kv, _, nm in rows)))
        self.cnt["Autobahn-Entfernungstafeln"] += 1

    def _mw_zurueck(self, i, s, sgn, dist):
        """dist Meter gegen die Fahrtrichtung auf der Autobahn zurück -> (Weg, Station, sgn) oder None."""
        seen = set()
        while True:
            r = self.roads[i]
            L = r["line"].length
            frei = s if sgn > 0 else L - s
            if dist <= frei - 2.0:
                return r, s - sgn * dist, sgn
            dist -= frei
            seen.add(i)
            node = r["nodes"][0] if sgn > 0 else r["nodes"][-1]
            nxt = None
            for j, e in self.ends[node]:
                q = self.roads[j]
                if j in seen or q["hw"] != "motorway" or q["tunnel"]:
                    continue
                if (e == -1 and q["oneway"] == "-1") or (e == 0 and q["oneway"] != "-1"):
                    continue
                nxt = (j, e)
                break
            if nxt is None:
                return None
            i = nxt[0]
            sgn = 1 if nxt[1] == -1 else -1
            s = self.roads[i]["line"].length if sgn > 0 else 0.0

    def _vorwegweiser(self, arm, lines):
        H = self.H
        b, c, ln, i, sa, sb = arm
        sgn = 1 if sb > sa else -1
        for dist in MW_VOR:
            up = self._mw_zurueck(i, sa, sgn, dist)
            if up is None:
                continue
            r, s, sg = up
            if r["bridge"]:
                continue
            p, t = H._way_frame(r, s)
            t = t * sg
            right = np.array([t[1], -t[0]])
            q = p + right * (r["w"] / 2 + 4.3)
            kk = ("vor", int(q[0] // 150), int(q[1] // 150), dist)
            if kk in self.tafeln or not self.free(q):
                continue
            platz = self._platz_blau(r, s, sg, 2.8, 12)
            if platz is None:
                self.cnt["Blaue Tafeln ohne Platz"] += 1
                continue
            s, q, t, right, hoch = platz
            if abs(s - up[1]) > 0.01:
                self.cnt["Blaue Tafeln versetzt"] += 1
            self.tafeln.add(kk)
            z = H._z(r, self.zc, s) + 0.06
            self._blau(q, t, right, z, [("Ausfahrt", f"{dist} m")] + [(nm, "") for _, _, nm in lines[:2]], 2.8, 1.4, hoch)
            self.log.append(("vorwegweiser", float(q[0]), float(q[1]), float(t[0]), float(t[1]),
                             f"Ausfahrt {dist} m | " + " | ".join(nm for _, _, nm in lines[:2])))
            self.cnt["Autobahn-Vorwegweiser"] += 1

    def near_entry(self, q, dist=12.0):
        return any((q[0] - e[0]) ** 2 + (q[1] - e[1]) ** 2 < dist * dist for e in self.entries)

    # ------------------------------------------------------------ Wegweiser
    def wegweiser(self, places):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
        from scipy.spatial import cKDTree
        H, roads = self.H, self.roads
        net = [i for i, r in enumerate(roads) if r["hw"] in NAV_HW and len(r["nodes"]) >= 2]
        occ = defaultdict(int)
        for i in net:
            nd = roads[i]["nodes"]
            for k, nid in enumerate(nd):
                occ[nid] += 2 if k in (0, len(nd) - 1) else 1
        # Graphknoten: Wegenden und alle Punkte, die mehrere Wege teilen
        gid, gxy = {}, []
        edges = []                                     # (a, b, Kosten, Länge, Weg, Station a, Station b)
        for i in net:
            r = roads[i]
            xy = np.asarray(r["xy"], float)[:, :2]
            st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            nd = r["nodes"]
            cut = [k for k, nid in enumerate(nd) if k in (0, len(nd) - 1) or occ[nid] >= 2]
            for a, b in zip(cut[:-1], cut[1:]):
                for k in (a, b):
                    if nd[k] not in gid:
                        gid[nd[k]] = len(gxy)
                        gxy.append(xy[k])
                ln = float(st[b] - st[a])
                if ln <= 0:
                    continue
                c = ln * NAV_HW[r["hw"]]
                ow = r["oneway"]
                fwd = ow != "-1"
                bwd = ow not in ("yes", "1") and r["junction"] != "roundabout" and not r["hw"].startswith("motorway")
                if r["junction"] == "roundabout" or r["hw"] == "motorway":
                    fwd, bwd = ow != "-1", ow == "-1"
                if fwd:
                    edges.append((gid[nd[a]], gid[nd[b]], c, ln, i, float(st[a]), float(st[b])))
                if bwd:
                    edges.append((gid[nd[b]], gid[nd[a]], c, ln, i, float(st[b]), float(st[a])))
        gxy = np.array(gxy)
        N = len(gxy)
        # Ziele an den Graphen hängen
        kd = cKDTree(gxy)
        deg = np.zeros(N, int)
        for e in edges:
            deg[e[0]] += 1
            deg[e[1]] += 1
        cls = np.full(N, 9.0)
        for e in edges:
            f = NAV_HW[roads[e[4]]["hw"]]
            cls[e[0]] = min(cls[e[0]], f)
            cls[e[1]] = min(cls[e[1]], f)
        targets = []                                   # (Name, Rang, Knoten)
        virt = N
        extra = []
        for name, kind, x, y in places:
            if kind not in RANK:
                continue
            d, j = kd.query([x, y])
            if d <= 900:
                targets.append((name, RANK[kind], int(j)))
        have = {t[0] for t in targets}
        dead = np.where((deg <= 2) & (cls <= 0.95))[0]              # Enden von Hauptstraßen (Kartenrand)
        for name, x, y in ZIELE_AUSSEN:
            if name in have:
                continue
            d, j = kd.query([x, y])
            # Ziele AUSSERHALB der Karte (seit Ost-Stufe 2: Mosbach, 1,5 km vor dem Kartenrand) nicht an den
            # nächsten Knoten (Nebenstraße „Steige“, ohne Restweg -> alle Mosbach-km 1,5–4 km zu kurz), sondern wie
            # bisher virtuell über die Hauptstraßenenden am Kartenrand mit Restweg
            from config import in_map
            if d <= 2500 and bool(in_map(x, y)):
                targets.append((name, 3, int(j)))
                continue
            dd = np.hypot(gxy[dead, 0] - x, gxy[dead, 1] - y)
            near = dead[dd <= dd.min() * 1.12 + 500]
            for j in near:
                ln = float(np.hypot(gxy[j, 0] - x, gxy[j, 1] - y)) * 1.15
                extra.append((int(j), virt, ln * 0.7, ln))
            targets.append((name, 3, virt))
            virt += 1
        M = virt
        # Kostenmatrix (rückwärts: Ziel -> alle Knoten), je Knotenpaar die günstigste Kante
        best = {}
        for a, b, c, ln, *_ in edges:
            if (a, b) not in best or c < best[(a, b)][0]:
                best[(a, b)] = (c, ln)
        for a, b, c, ln in extra:
            best[(a, b)] = (c, ln)
        ia = np.array([k[0] for k in best])
        ib = np.array([k[1] for k in best])
        cc = np.array([v[0] for v in best.values()])
        rev = csr_matrix((cc, (ib, ia)), shape=(M, M))
        src = np.array([t[2] for t in targets])
        D, PR = dijkstra(rev, directed=True, indices=src, return_predecessors=True)
        # echte Weglänge entlang des günstigsten Wegs
        Lm = {k: v[1] for k, v in best.items()}
        LEN = np.full(D.shape, np.inf)
        for ti in range(len(targets)):
            order = np.argsort(D[ti])
            row, pr = LEN[ti], PR[ti]
            row[src[ti]] = 0.0
            for n in order:
                p = pr[n]
                if p < 0 or not np.isfinite(D[ti, n]):
                    continue
                row[n] = row[p] + Lm[(int(n), int(p))]
        # Abzweige je Knoten
        arms = defaultdict(list)
        nbrs = defaultdict(dict)                       # Knoten -> {Nachbar: beste Straßenklasse (Faktor)}
        ring = set()
        for a, b, c, ln, i, sa, sb in edges:
            arms[a].append((b, c, ln, i, sa, sb))
            f = NAV_HW[roads[i]["hw"]]
            nbrs[a][b] = min(nbrs[a].get(b, 9.0), f)
            nbrs[b][a] = min(nbrs[b].get(a, 9.0), f)
            if roads[i]["junction"] == "roundabout":
                ring.add(a)
                ring.add(b)
        rank = np.array([t[1] for t in targets])
        placed, same = set(), set()
        n_sign = 0
        for a, lst in arms.items():
            if len(lst) < 2 or len(nbrs[a]) < 3:
                continue
            inside = bool(shapely.contains_xy(self.ort, gxy[a, 0], gxy[a, 1]))
            n_major = sum(f <= F_MAJOR for f in nbrs[a].values())
            n_tert = sum(f <= F_TERT for f in nbrs[a].values())
            # Wegweiser nur an Knoten mit echter Richtungswahl zwischen klassifizierten Straßen:
            # innerorts drei Äste Bundes-/Landesstraße, außerorts drei Äste ab Kreisstraße; Kreisverkehre immer
            # innerorts auch Kreuzungen dreier Kreisstraßen (vorher nur Bundes-/Landesstraßen)
            if a not in ring and n_tert < 3:
                continue
            # günstigster Abzweig je Ziel
            tot = np.stack([c + D[:, b] for b, c, *_ in lst])            # (Arme, Ziele)
            ln_tot = np.stack([ln + LEN[:, b] for b, c, ln, *_ in lst])
            pick = np.argmin(tot, axis=0)
            ok = np.isfinite(tot.min(axis=0))
            for ai, (b, c, ln, i, sa, sb) in enumerate(lst):
                r = roads[i]
                if r["hw"] == "motorway" and not r["tunnel"]:
                    # blaue Entfernungstafel
                    # hinter jedem Knoten
                    m = ok & (pick == ai)
                    km = ln_tot[ai] / 1000.0
                    cand = sorted((float(km[j]), int(rank[j]), targets[j][0]) for j in np.where(m)[0]
                                  if rank[j] >= 2 and 2.0 <= km[j] <= MAX_KM[int(rank[j])])
                    if cand:
                        self._tafel_mw(r, sa, sb, 1 if sb > sa else -1, cand)
                if r["junction"] == "roundabout" or r["bridge"] or r["tunnel"] or r["hw"] == "motorway":
                    continue
                if r["hw"] not in SIGN_ARM and r["hw"] != "unclassified":
                    continue
                if r["hw"] == "unclassified" and (inside or a in ring and n_tert < 2):
                    continue
                if inside and r["hw"] == "tertiary" and a not in ring and n_major >= 3:
                    continue                                              # an großen Knoten nur die Hauptäste
                m = ok & (pick == ai)
                km = ln_tot[ai] / 1000.0
                cand = [(float(km[j]), int(rank[j]), targets[j][0]) for j in np.where(m)[0]
                        if MIN_KM <= km[j] <= MAX_KM[int(rank[j])]]
                if not cand:
                    continue
                cand.sort()
                mw = r["hw"].startswith("motorway")
                lines = []
                if mw:
                    big = [x for x in cand if x[1] >= 2]
                    lines = big[:1] + [x for x in big[1:] if x[1] == 3][:1]
                elif r["hw"] == "unclassified":
                    lines = [x for x in cand if x[0] <= 4.0][:1]
                else:
                    lines = cand[:1] + [x for x in cand[1:] if x[1] >= 2][:1]
                if not lines:
                    continue
                if inside and not mw and r["hw"] in ("tertiary", "unclassified") and lines[0][0] > 6:
                    continue                                              # innerorts keine Fernziele über Nebenstraßen
                sgn = 1 if sb > sa else -1
                L = r["line"].length
                if r["hw"] == "motorway_link":             # Ausfahrt von der Autobahn: Vorwegweiser 1000/500 m
                    durch = [x for x in lst if roads[x[3]]["hw"] == "motorway"]
                    if durch:
                        self._vorwegweiser(durch[0], lines)
                off = 9.0 if not mw else 14.0
                if abs(sb - sa) < off + 4:
                    off = max(3.0, abs(sb - sa) * 0.5)
                s = sa + sgn * off
                p, t = H._way_frame(r, s)
                t = t * sgn
                right = np.array([t[1], -t[0]])
                q = p + right * (r["w"] / 2 + 1.1)
                if not self.free(q):
                    q = p - right * (r["w"] / 2 + 1.1)
                    if not self.free(q):
                        continue
                key = (int(q[0] // 5), int(q[1] // 5))
                if key in placed:
                    continue
                # dieselbe Tafel nicht mehrfach an einer Kreuzung (getrennte Richtungsfahrbahnen = mehrere Knoten)
                cell = (int(q[0] // SAME_M), int(q[1] // SAME_M))
                near = [(cell[0] + dx, cell[1] + dy, lines[0][2]) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
                if any(k in same for k in near):
                    continue
                same.add((cell[0], cell[1], lines[0][2]))
                placed.add(key)
                z = H._z(r, self.zc, s) + 0.06
                colour = "blau" if mw else "weiss" if r["hw"] == "unclassified" else "gelb"
                top = 2.30 + BOARD_H
                self._post(q, t, z, top + 0.08)
                for li, (kmv, rk, name) in enumerate(lines):
                    pg, uv = self.atlas.cell(name, max(1, int(round(kmv))), colour)
                    self._board(pg, q + t * 0.05, t, z + 2.30 - li * (BOARD_H + 0.04), uv)
                    n_sign += 1
                self.log.append(("wegweiser", float(q[0]), float(q[1]), float(t[0]), float(t[1]),
                                 " | ".join(f"{nm} {max(1, int(round(kv)))} km" for kv, _, nm in lines) + f" [{colour}]"))
                self.cnt["Wegweiser-Standorte"] += 1
                if not inside and not mw and r["hw"] in CONF_HW:
                    self._tafel(r, sa, sb, sgn, cand)
        self.cnt["Wegweiser-Tafeln"] += n_sign
        self.cnt["Wegweiser-Texte"] = len(self.atlas.cells)
        return len(targets)

    # ------------------------------------------------------------ Große Runde
    def runde(self, path, tafel="RUNDE", farbe="runde"):
        """Beschilderung der großen Runde um die Karte (rundkurs.py -> build/rundkurs/runde.json), beide
        Fahrtrichtungen: vor jeder Abzweigung eine Tafel „RUNDE“ mit Pfeil (links / rechts), geradeaus nur an
        Kreuzungen mit mindestens drei Ästen ab Kreisstraße. Rechteck 1,0 x 0,25 m am rechten Fahrbahnrand."""
        import json
        if not path.exists():
            return
        H, roads = self.H, self.roads
        byid = {r["id"]: r for r in roads}
        J = json.loads(path.read_text(encoding="utf-8"))
        K = [k for k in J["kanten"] if k[0] in byid]
        KR = [k for k in J.get("kanten_r", []) if k[0] in byid]         # eigener Verlauf der Gegenrichtung
        rect = [(-0.76, 0.0), (0.76, 0.0), (0.76, 0.38), (-0.76, 0.38)]
        orte_neu = []
        for direction in (1, -1):
            seq = K if direction == 1 else (KR or [[k[0], k[2], k[1], k[5], k[6], k[3], k[4]] for k in K[::-1]])
            since = {"links": 1e9, "rechts": 1e9, "gerade": 1e9}
            for i, e1 in enumerate(seq):
                e2 = seq[(i + 1) % len(seq)]
                ln1 = abs(e1[2] - e1[1])
                for k in since:
                    since[k] += ln1
                if e1[3] < 3:
                    continue
                r1, r2 = byid[e1[0]], byid[e2[0]]
                s1 = 1 if e1[2] > e1[1] else -1
                s2 = 1 if e2[2] > e2[1] else -1
                _, t1 = H._way_frame(r1, e1[2] - s1 * 2.0)
                _, t2 = H._way_frame(r2, e2[1] + s2 * 4.0)
                t1, t2 = t1 * s1, t2 * s2
                turn = np.degrees(np.arctan2(t1[0] * t2[1] - t1[1] * t2[0], float(t1 @ t2)))
                kind = "links" if turn > 28 else "rechts" if turn < -28 else "gerade"
                if kind == "gerade" and e1[4] < 3:
                    continue
                if since[kind] < (250.0 if kind == "gerade" else 60.0):
                    continue
                back = min(45.0, ln1 * 0.6) if ln1 >= 20 else ln1 * 0.5
                s = e1[2] - s1 * back
                p, t = H._way_frame(r1, s)
                t = t * s1
                right = np.array([t[1], -t[0]])
                q = p + right * (r1["w"] / 2 + 1.0)
                if not self.free(q):
                    continue
                z = H._z(r1, self.zc, s) + 0.06
                text = {"links": f"← {tafel}", "rechts": f"{tafel} →", "gerade": f"{tafel} ↑"}[kind]
                pg, uv = self.atlas.cell(text, "", farbe)
                # steht hier schon die Tafel einer anderen Runde, kommt diese darüber an denselben Pfosten
                stufe = sum(1 for a, b, c, d in self.runde_orte if np.hypot(a - q[0], b - q[1]) < 3.0 and c * t[0] + d * t[1] > 0.7)
                ort_neu = (float(q[0]), float(q[1]), float(t[0]), float(t[1]))
                if stufe:
                    a, b, c, d = next(o for o in self.runde_orte if np.hypot(o[0] - q[0], o[1] - q[1]) < 3.0 and o[2] * t[0] + o[3] * t[1] > 0.7)
                    q, t = np.array([a, b]), np.array([c, d])
                    right = np.array([t[1], -t[0]])
                    self.cnt["Runden-Tafeln übereinander"] += 1
                orte_neu.append(ort_neu)
                self._post(q, t, z, 2.05 + 0.42 * stufe)
                H.plate(self.acc[pg], self.back, q, t, right, z + 1.62 + 0.42 * stufe, rect, uv, H.UV_BACK)
                since[kind] = 0.0
                self.log.append(("runde" if tafel == "RUNDE" else tafel.lower(), float(q[0]), float(q[1]), float(t[0]), float(t[1]), kind))
                self.cnt[f"Runde {kind}" if tafel == "RUNDE" else f"{tafel} {kind}"] += 1

        self.runde_orte += orte_neu

    # ------------------------------------------------------------ Ausgabe
    def write(self, k, to_ac, dds_bc1, lod, build_dir=None):
        for pg, im in enumerate(self.atlas.pages):
            if pg not in self.acc:
                continue
            tex, mat = f"nav_atlas_{pg}.dds", f"sign_nav_{pg}"
            k.add_texture(tex, dds_bc1(im))
            k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.5, "ksDiffuse": 0.45, "ksSpecular": 0.08,
                                               "ksSpecularEXP": 15.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                           {"txDiffuse": tex})
            self.acc[pg].flush(k, f"sign_nav_{pg}", mat, to_ac, lod, f"sign_nav_{pg}")
            if build_dir is not None:
                im.save(build_dir / f"preview_nav_atlas_{pg}.png")
        if build_dir is not None:
            import json
            (build_dir / "nav_signs.json").write_text(json.dumps(self.log, ensure_ascii=False), encoding="utf-8")
