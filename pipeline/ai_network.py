"""KI-Verkehr auf dem ganzen Straßennetz -> build/traffic_pilot/fast_lane.aip

- Straßenklassen NET_HW (Autobahn bis Wohnstraße; ohne service/living_street/Feldwege)
- Wege werden an allen gemeinsamen Knoten geteilt; Abschnitte zwischen Kreuzungen werden je Fahrtrichtung zu einer
  Spur (rechte Fahrbahnhälfte, Einbahn: rechter Fahrstreifen) zusammengefasst.
- Kreuzungen: AssettoServer-Junctions in config.yml (ConnectEnd = geradeste Fortsetzung, weitere Abzweige als
  Junctions kurz vor dem Spurende, je Punkt nur eine). Keine Wenden auf demselben Weg.
- Höhe = Straßenprofil (Ketten-Cache / Brückenprofil) wie im Kartenbau; Stichprobe gegen die installierte Fahrbahn.
- Tempolimit (OSM maxspeed, sonst 50 innerorts / 100 außerorts) als Kurvenradius-Deckel (AssettoServer kennt kein
  Limit je Spline: v² = 9,81 · 0,65 · Radius).

python ai_network.py [--check N]
"""
import struct
import sys
import zipfile
from collections import defaultdict

import numpy as np
import shapely

import bridges
import chains
from build_ai_traffic import G_CORNER, speed_limits
from config import BUILD, ORIGIN_E, ORIGIN_N
from roads import load_roads, road_profile

NET_HW = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
          "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential"}
# v6: kein Verkehr innerorts, nur Land- und Bundesstraßen sowie Autobahn (linke Spur möglichst frei).
FAST_HW = {"motorway", "motorway_link", "trunk", "trunk_link"}       # Autobahn + autobahnähnliche B-Straßen samt Rampen
RURAL_HW = {"primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link"}   # nur außerorts
_ORT = None


def inside_town(xy):
    """bool je Punkt: innerhalb der Ortslage (BDLM)."""
    global _ORT
    if _ORT is None:
        from config import OSM_DIR
        _ORT = shapely.from_wkb((OSM_DIR.parent / "bdlm" / "ortslage.wkb").read_bytes())
        shapely.prepare(_ORT)
    xy = np.asarray(xy, float).reshape(-1, 2)
    return shapely.contains_xy(_ORT, xy[:, 0], xy[:, 1])


MIN_TWO_WAY_W = 5.0      # v26: wieder 5,0 (6,0 ließ Spuren an jeder schmaleren Ortsdurchfahrt enden). v7: 5,0 (3-3,5 m Kreisstraßen raus). v10
                         # Gegenverkehr erst ab 6 m Fahrbahnbreite.
TIGHT_R = 45.0           # v10: Gegenverkehrsstraßen ohne KI in engen Kurven/Kehren (Radius < 45 m) ...
TIGHT_PAD = 50.0         # ... samt 50 m davor und dahinter. AssettoServer kann die Dichte nicht örtlich regeln,
                         # deshalb endet die Spur vor der Engstelle und beginnt danach neu.


def tight_nodes(r):
    """bool je Knoten: enge Kurve (Radius < TIGHT_R über ~15 m Bogen) oder näher als TIGHT_PAD an einer."""
    xy = np.asarray(r["xy"], float)
    n = len(xy)
    out = np.zeros(n, bool)
    line = r["line"]
    if n < 3 or line.length < 30:
        return out
    st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    s = np.arange(0, line.length + 1e-6, 5.0)
    P = np.array([line.interpolate(v).coords[0] for v in s])
    if len(P) < 7:
        return out
    a, b, c = P[:-6], P[3:-3], P[6:]
    ab, bc, ca = (np.linalg.norm(v, axis=1) for v in (b - a, c - b, a - c))
    area = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / 2
    rad = ab * bc * ca / np.maximum(4 * area, 1e-6)
    bad = s[3:-3][rad < TIGHT_R]
    if len(bad):
        out = np.abs(st[:, None] - bad[None, :]).min(1) <= TIGHT_PAD
    return out
MAP_MARGIN = 20.0        # v7: Spuren enden so weit vor dem Kartenrand


_ORTE_KI = None


def orte_ki():
    """Wohnstraßen, die trotz Klasse ins KI-Netz gehören
    (data/osm/ki_orte.pkl, Weg-IDs). Nur Routen ohne Sackgasse und >= 5 m breit: B 37 – In der Aue – Am Schlierbachhang –
    Wolfsbrunnensteige – Schleife Schloss-Wolfsbrunnenweg/Jettaweg/Klingelhüttenweg/Rombachweg (Auswahl: build/perf/recherche/schlierbach_ki4.py)."""
    global _ORTE_KI
    if _ORTE_KI is None:
        import pickle
        from config import OSM_DIR
        p = OSM_DIR / "ki_orte.pkl"
        _ORTE_KI = set(pickle.load(open(p, "rb"))) if p.exists() else set()
    return _ORTE_KI


def wanted(r):
    if r["hw"] in FAST_HW or r["id"] in orte_ki():
        return True
    oneway = r["oneway"] in ("yes", "1", "-1") or r["junction"] == "roundabout"
    return r["hw"] in RURAL_HW and (oneway or r["w"] >= MIN_TWO_WAY_W)


NODATA_OHNE_KI = False    # v11 (Ersatzgelände geo.fill_at, 29.11.): Zonen ohne DGM sind wieder befahrbar; True = wie v8-v10 sperren


def outside_map(xy):
    """bool je Punkt: außerhalb des gebauten Kartengebiets (v7: vorher liefen 30 km Spur über den Rand hinaus)."""
    from config import in_map
    import geo
    xy = np.asarray(xy, float).reshape(-1, 2)
    edge = ~in_map(xy[:, 0], xy[:, 1], MAP_MARGIN)       # Rechteck + aktive Erweiterungsblöcke (Bonfeld/A 6, config)
    # v8: auch ohne Geländedaten (Hessen/RLP) kein Verkehr – Straße und Gelände passen dort nicht zusammen
    # (L 535 Nordrand, L 3410/L 3119); 40 m Abstand zur Datenlücke.
    nodata = np.zeros(len(xy), bool)
    for dx, dy in ((0, 0), (40, 0), (-40, 0), (0, 40), (0, -40)):
        nodata |= np.isnan(geo.sample(xy[:, 0] + dx, xy[:, 1] + dy, nan=True))
    return edge | (nodata if NODATA_OHNE_KI else False)


STEP = 3.0
MIN_RUN = 400.0            # v20: jede Spur muss mindestens so weit führen (m), sonst entfällt sie
RUN_CAP = 5000.0
MAX_TURN_DEG = 35.0        # v19: größter Knick einer Spurverbindung (Ausfahrten, Gabelungen); darüber endet die Spur
COS_MAX_TURN = float(np.cos(np.radians(MAX_TURN_DEG)))
COS_CHAIN = float(np.cos(np.radians(100.0)))
CHAIN_TURN_DEG = 100.0      # v19: im Spurverlauf (ein Zu-, ein Abgang) wird erst bei einer Kehrtwende getrennt
STRAIGHT_MIN = 0.94        # v18: Übergänge nur bis ~20° Knick seitlich angleichen (cos)
# v26
# In v25 endeten
# 586 von 1.943 Spuren mitten in der Karte – vor engen Kurven (v10), am Ortsrand (v6), vor Kreisverkehren (v19), an
# Abzweigen über 35° (v19). Am Spurende fährt ein AssettoServer-Wagen geradeaus weiter oder bleibt stehen. Deshalb:
THROUGH_TOWNS = True       # Spuren laufen auf den klassifizierten Straßen durch die Orte (False = wie v6-v25)
THROUGH_CURVES = True      # keine Unterbrechung an engen Kurven; das Tempo regelt der Kurvenradius (False = v10)
ROUNDABOUTS = True         # Kreisverkehre gehören zum Netz (Bogen statt Gerade über die Insel; False = v19)
COS_RB = float(np.cos(np.radians(100.0)))        # Ein-/Ausfahrt am Kreisverkehr: Knick bis 100°
COS_FALLBACK = float(np.cos(np.radians(100.0)))  # hat eine Spur sonst KEINE Fortsetzung, darf die geradeste bis 100° abbiegen
SLOW_COS = float(np.cos(np.radians(25.0)))       # Verbindungen mit mehr Knick werden langsam gefahren:
SLOW_R = (12.0, 7.0)                             # Radius-Deckel bis / über 60° Knick (= etwa 31 / 24 km/h)
UTURN_AT_EDGE = True       # am Kartenrand wendet die Spur in einem engen Bogen auf die Gegenspur (statt zu enden)
PARALLEL_MIN = 0.9986      # v18: bis ~3° gelten zwei Spuren als parallel
SHIFT_MAX = 4.5            # m: größter seitlicher Versatz, der ausgeglichen wird
LANE_W = 3.5
MIN_LEN = 4.0             # v26: 12 m verwarf Kreisverkehr-Bögen und kurze Verbindungsstücke an Inseln -> offene Spurenden


MULTI_HW = {"motorway", "trunk", "primary", "secondary"}     # hier bekommt die KI eine zweite Spur (v5)


def lane_offsets(r):
    """v7: wie _lane_offsets, aber jede Spur so weit innen, dass ein Wagen (halbe Breite + Reserve 1,25 m) auf der
    Fahrbahn bleibt."""
    lim = max(0.0, r["w"] / 2 - 1.25)
    return [min(o, lim) for o in _lane_offsets(r)]


def _lane_offsets(r):
    """Rechtsversatz der Fahrstreifenmitten je Richtung (rechter Streifen zuerst) - gleiche Aufteilung wie
    markings.line_specs. v5: vorher w/2-1,75 -> auf der Autobahn war das der Standstreifen."""
    w, hw = r["w"], r["hw"]
    base = hw.replace("_link", "")
    oneway = r["oneway"] in ("yes", "1", "-1") or base == "motorway" or r["junction"] == "roundabout"
    if base == "motorway" and hw.endswith("_link"):
        n = max(1, round((w - 1.5) / 3.75))
        lw = (w - 0.6) / n
        return [(w - 0.6) / 2 - (k + 0.5) * lw for k in range(n)]
    if base == "motorway":
        n = r.get("fsz") or max(1, round((w - 3.0) / 3.75))
        lw = min(3.75, (w - 1.5) / n)                 # v7: passen die Streifen nicht in die Breite (A 6: 3 Streifen
        right = n * lw + 0.75 - w / 2                 # bei w = 11 m), schmaler rechnen statt auf den Rand zu fahren
        return [right - (k + 0.5) * lw for k in range(n)]
    if oneway:
        n = r.get("fsz") or max(1, round(w / 3.3))
        n = min(n, max(1, int(w // 2.75)))
        lw = w / n
        return [w / 2 - (k + 0.5) * lw for k in range(n)]
    n = r.get("fsz") or max(2, round(w / 3.2))
    n = min(n, max(2, int(w // 2.75)))
    if n >= 4:
        lw, m = w / n, n // 2
        return [(m - k - 0.5) * lw for k in range(m)]
    return [w / 4]


def two_lanes(r):
    """v6: zweite KI-Spur nur ab drei Fahrstreifen je Richtung -> der linke Streifen bleibt frei."""
    return (r["hw"] in MULTI_HW and r["junction"] != "roundabout" and len(lane_offsets(r)) >= 3)


# v25
# # AssettoServer wählt beim Erzeugen eines Wagens zufällig eine der Spuren, die an der Stelle nebeneinander liegen –
# eine Gewichtung je Spur gibt es nicht. Seltener wird eine Spur deshalb dadurch, dass sie nur auf einem Teil der
# Abschnitte (Stück zwischen zwei Anschlüssen/Knoten) existiert; an ihrem Ende fädelt der Wagen nach rechts ein.
FAST_MAIN = {"motorway", "trunk"}     # Autobahn + autobahnähnliche Bundesstraßen (ohne Rampen)
MID_SHARE = 1.0                       # Anteil der Abschnitte mit mittlerer Spur (ab 3 Fahrstreifen je Richtung).
                                      # 0,65 -> 1,0; zweistreifig bleibt links bei LEFT_SHARE
LEFT_SHARE = 0.10                     # Anteil der zweistreifigen Abschnitte mit linker Spur (Überholspur)
LEFT3_SHARE = 0.25                    # ab 3 Fahrstreifen: Kandidaten für die linke Spur; es bleibt nur, was im
                                      # Folgeabschnitt auf eine mittlere/linke Spur trifft (siehe unten) – rund ein Zehntel
LEFT_MIN_LEN = 300.0                  # m: so lang muss ein Abschnitt für eine linke Spur mindestens sein


def _share(wid):
    """Fester Zufallswert 0..1 je Weg (gleicher Bau -> gleiche Auswahl)."""
    return ((int(wid) * 2654435761) % 4294967296) / 4294967296.0


def extra_lanes(rs, length):
    """Zusätzliche KI-Spuren eines Abschnitts (Liste der Fahrstreifen-Nummern, 0 = rechts)."""
    if any(r["junction"] == "roundabout" for r in rs):
        return []
    n = min(len(lane_offsets(r)) for r in rs)
    if n < 2:
        return []
    if all(r["hw"] in FAST_MAIN for r in rs):
        h = _share(rs[0]["id"])
        if n >= 3:
            return ([1] if h < MID_SHARE else []) + ([2] if h < LEFT3_SHARE and length >= LEFT_MIN_LEN else [])
        return [1] if h < LEFT_SHARE and length >= LEFT_MIN_LEN else []
    return [1] if all(two_lanes(r) for r in rs) else []          # übrige mehrstreifige Straßen wie bisher


def profile_z(r):
    """(Stationen, Höhe) entlang des Wegs wie im Kartenbau."""
    if r["bridge"]:
        s, xy, z, _ = bridges.profile(r)
    else:
        xy, z = road_profile(r)
    st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    return xy, st, np.asarray(z, float)


def segments(roads):
    """Wege an gemeinsamen Knoten teilen -> Liste (way, i0, i1)."""
    use = defaultdict(int)
    for r in roads:
        for nd in set(r["nodes"]):
            use[nd] += 1
    segs = []
    for r in roads:
        xy = np.asarray(r["xy"], float)
        ins = inside_town(xy) if (r["hw"] not in FAST_HW and not THROUGH_TOWNS) else np.zeros(len(xy), bool)
        ins = ins | outside_map(xy)                                                             # v7: Kartenrand wie Ortsrand
        if not THROUGH_CURVES and r["hw"] not in FAST_HW and not (r["oneway"] in ("yes", "1", "-1") or r["junction"] == "roundabout"):
            ins = ins | tight_nodes(r)                                                          # v10: Engstellen mit Gegenverkehr
        cs = set(i for i in range(1, len(r["nodes"]) - 1) if use[r["nodes"][i]] >= 2)
        for i in range(1, len(r["nodes"])):                    # v6/v7: am Orts-/Kartenrand am letzten Knoten DAVOR teilen,
            if ins[i] != ins[i - 1]:                           # das Randstück selbst entfällt (>= 0,5 gesperrt)
                cs.update(j for j in (i - 1, i) if 0 < j < len(r["nodes"]) - 1)
        cut = [0] + sorted(cs) + [len(r["nodes"]) - 1]
        for a, b in zip(cut[:-1], cut[1:]):
            if b > a:
                if ins[a:b + 1].mean() >= 0.5:
                    continue                                                                    # v6/v7: innerorts / außerhalb der Karte
                segs.append((r, a, b))
    return segs


def build_lanes(roads):
    segs = segments(roads)
    # gerichtete Abschnitte
    dsegs = []
    for r, a, b in segs:
        ow = r["oneway"]
        if ow != "-1":
            dsegs.append((r, a, b, True))
        if ow not in ("yes", "1") and not r["hw"].startswith("motorway") and r["junction"] != "roundabout":   # v5: Kreisel nur in Fahrtrichtung
            dsegs.append((r, a, b, False))
    start_of = defaultdict(list)
    end_of = defaultdict(list)
    for k, (r, a, b, f) in enumerate(dsegs):
        n0, n1 = (r["nodes"][a], r["nodes"][b]) if f else (r["nodes"][b], r["nodes"][a])
        start_of[n0].append(k)
        end_of[n1].append(k)

    def nodes_of(k):
        r, a, b, f = dsegs[k]
        return (r["nodes"][a], r["nodes"][b]) if f else (r["nodes"][b], r["nodes"][a])

    # Ketten: durch Knoten mit genau 1 Ein- und 1 Ausgang (ohne Wende) verbinden
    def _dirs(k):
        """(Richtung am Anfang, Richtung am Ende) des gerichteten Abschnitts k, je über ~8 m."""
        r, a, b, f = dsegs[k]
        xy = np.asarray(r["xy"], float)[a:b + 1, :2]
        if not f:
            xy = xy[::-1]
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        i0 = min(int(np.searchsorted(d, 8.0)), len(xy) - 1) or 1
        i1 = max(int(np.searchsorted(d, d[-1] - 8.0)) - 1, 0)
        if i1 >= len(xy) - 1:
            i1 = len(xy) - 2
        t0, t1 = xy[i0] - xy[0], xy[-1] - xy[i1]
        return t0 / max(np.linalg.norm(t0), 1e-9), t1 / max(np.linalg.norm(t1), 1e-9)

    dcache = {}

    def sharp(k, j):
        """Kehrtwende zwischen Abschnitt k und Folgeabschnitt j (v19)?"""
        for q in (k, j):
            if q not in dcache:
                dcache[q] = _dirs(q)
        return float(dcache[k][1] @ dcache[j][0]) < COS_CHAIN

    def succ(k):
        n1 = nodes_of(k)[1]
        out = [j for j in start_of[n1] if not (dsegs[j][0] is dsegs[k][0] and dsegs[j][3] != dsegs[k][3])
               and not sharp(k, j)]
        return out

    def pred(k):
        n0 = nodes_of(k)[0]
        return [j for j in end_of[n0] if not (dsegs[j][0] is dsegs[k][0] and dsegs[j][3] != dsegs[k][3])
                and not sharp(j, k)]

    used = set()
    lanes = []
    for k in range(len(dsegs)):
        if k in used:
            continue
        # rückwärts zum Kettenanfang
        head = k
        seen = {k}
        while True:
            p = pred(head)
            if len(p) == 1 and len(succ(p[0])) == 1 and p[0] not in seen and p[0] not in used:
                head = p[0]
                seen.add(head)
            else:
                break
        chain = [head]
        used.add(head)
        while True:
            s = succ(chain[-1])
            if len(s) == 1 and len(pred(s[0])) == 1 and s[0] not in used:
                chain.append(s[0])
                used.add(s[0])
            else:
                break
        lanes.append(chain)
    return dsegs, lanes, start_of, nodes_of


def lane_geometry(dsegs, chain, cache, lk=0):
    pts, zs, offs, ways, fwds = [], [], [], [], []
    for k in chain:
        r, a, b, f = dsegs[k]
        if r["id"] not in cache:
            cache[r["id"]] = profile_z(r)
        pxy, st, pz = cache[r["id"]]
        line = r["line"]
        s0 = line.project(shapely.Point(*r["xy"][a]))
        s1 = line.project(shapely.Point(*r["xy"][b]))
        if s1 - s0 < 0.5:
            continue
        ss = np.linspace(s0, s1, max(2, int(np.ceil((s1 - s0) / STEP)) + 1))
        if not f:
            ss = ss[::-1]
        xy = np.array([line.interpolate(v).coords[0] for v in ss])
        z = np.interp(ss, st, pz)
        if pts:
            xy, z = xy[1:], z[1:]
        pts.append(xy)
        zs.append(z)
        offs.append(np.full(len(xy), lane_offsets(r)[lk]))
        ways += [r] * len(xy)
        fwds += [f] * len(xy)
    if not pts:
        return None
    xy, z, off = np.vstack(pts), np.concatenate(zs), np.concatenate(offs)
    if len(xy) < 3:
        return None
    from scipy.ndimage import uniform_filter1d
    t = np.gradient(uniform_filter1d(xy, 3, axis=0, mode="nearest"), axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    off = uniform_filter1d(off, 21, mode="nearest")     # v18: Spurwechsel im Wegverlauf über ~60 m statt ~27 m
    lane = xy + np.column_stack([t[:, 1], -t[:, 0]]) * off[:, None]
    return lane, z, ways, fwds


def radius(pts):
    hz = pts[:, [0, 2]]
    n = len(hz)
    rad = np.full(n, 1000.0)
    if n >= 11:
        left, right = hz[5:-5] - hz[:-10], hz[10:] - hz[5:-5]
        cross = left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0]
        r = np.prod([np.linalg.norm(v, axis=1) for v in (left, right, left + right)], axis=0)
        rad = np.pad(np.minimum(10000, r / (2 * np.maximum(abs(cross), 1e-8))), 5, mode="edge")
    return rad


def main():
    # v19: Kreisverkehre nicht mehr im KI-Netz – Ein- und Ausfahren wären Abbiegungen von 60-90°; die Spuren
    # enden jetzt an der Zufahrt und beginnen hinter dem Kreisel neu.
    import zeitstrecke                           # L 596 Ziegelhausen–Wilhelmsfeld
    ohne = zeitstrecke.wege_ohne_ki()
    roads = [r for r in load_roads() if (r["hw"] in NET_HW or r["id"] in orte_ki()) and wanted(r) and (ROUNDABOUTS or r["junction"] != "roundabout")
             and r["id"] not in ohne]
    allr = load_roads()
    import hd_b36                                # B-36-Brücke Mannheim, Höhe wie im fertigen Modell
    hd_b36.hoehen()
    bridges.init_ground_ends(allr)
    chains.build(allr, use_cache=True)
    import tunnels
    tunnels.init(allr)                           # v7: Tunnelwege auf Röhrenhöhe (vorher Geländehöhe über dem Tunnel)
    dsegs, lanes, start_of, nodes_of = build_lanes(roads)
    cache = {}
    out = []                                     # (name, payload, chain, n_points)
    first_of = {}                                # dseg-Index -> (Spline-Name), für Junction-Ziele
    total = total2 = 0.0
    second_of, third_of = {}, {}
    extra_of = {1: second_of, 2: third_of}       # v25: Fahrstreifen-Nummer -> {erster Abschnitt: Spline-Name}
    km_extra = {1: 0.0, 2: 0.0}
    geo = {}
    for li, chain in enumerate(lanes):
        g = lane_geometry(dsegs, chain, cache)
        if g is None:
            continue
        lane, z, ways, fwds = g
        L = float(np.linalg.norm(np.diff(lane, axis=0), axis=1).sum())
        if L < MIN_LEN:
            continue
        name = f"n{li:05d}"
        geo[name] = (lane, z, ways, fwds, chain, 0)
        first_of[chain[0]] = name
        total += L
        for lk in extra_lanes([dsegs[q][0] for q in chain], L):          # weitere Spuren links daneben (v25)
            g2 = lane_geometry(dsegs, chain, cache, lk)
            if g2 is not None:
                nm = f"{'ml'[lk - 1]}{li:05d}"
                geo[nm] = (g2[0], g2[1], g2[2], g2[3], chain, lk)
                extra_of[lk][chain[0]] = nm
                l2 = float(np.linalg.norm(np.diff(g2[0], axis=0), axis=1).sum())
                total2 += l2
                km_extra[lk] += l2 / 1000.0
    print(f"{len(geo)} Spuren, {total / 1000:.0f} km rechte Spur + {total2 / 1000:.0f} km weitere Spuren "
          f"(Spur 1: {km_extra[1]:.0f} km, Spur 2: {km_extra[2]:.0f} km)", flush=True)
    # v18
    # Folgespuren begannen seitlich versetzt (993 von 3.138 Fortsetzungen > 1 m).
    # Jetzt beginnt jede Spur dort, wo ihr geradester Vorgänger endet bzw. abzweigt (nur bis ~20° Knick), und wird
    # über 28-70 m von dessen gerader Verlängerung auf ihren eigenen Verlauf übergeblendet; die übrigen Vorgänger
    # laufen an ihrem Ende ebenso auf diesen Anfang zu.
    def _outs(name):
        lane, z, ways, fwds, chain, lk = geo[name]
        last = chain[-1]
        n_end = nodes_of(last)[1]
        r_last, _, _, f_last = dsegs[last]
        outs = [j for j in start_of[n_end] if j in first_of and not (dsegs[j][0] is r_last and dsegs[j][3] != f_last)]
        if not outs:
            return [], []
        t_end = lane[-1] - lane[max(0, len(lane) - 4)]
        t_end /= max(np.linalg.norm(t_end), 1e-9)

        def straight(j):
            l2 = geo[first_of[j]][0]
            t2 = l2[min(3, len(l2) - 1)] - l2[0]
            return float(t_end @ (t2 / max(np.linalg.norm(t2), 1e-9)))
        outs.sort(key=lambda j: -straight(j))
        # v19
        # nur Fortsetzungen/Abzweige bis MAX_TURN_DEG; sonst endet die Spur (Auto verschwindet dort).
        rb = r_last["junction"] == "roundabout"
        ok = [j for j in outs
              if straight(j) >= (COS_RB if ROUNDABOUTS and (rb or dsegs[j][0]["junction"] == "roundabout") else COS_MAX_TURN)]
        if not ok and outs and straight(outs[0]) >= COS_FALLBACK:      # v26: lieber langsam abbiegen als am Spurende stehen
            ok = [outs[0]]
        outs = ok
        return outs, [straight(j) for j in outs]

    # v20 (Replay 30.11. 20:49: Verkehrsautos erschienen auf 24-48 m kurzen Spurstücken ohne Fortsetzung, fuhren ans
    # Ende, verschwanden und erschienen sofort wieder am Anfang desselben Stücks = ständiges „Wenden“ vor dem
    # Spieler): Spuren mit weniger als MIN_RUN m freier Strecke voraus (eigene Länge + längste Fortsetzung) entfallen,
    # wiederholt, bis jede verbleibende Spur mindestens so weit führt.
    n_cut, km_cut = 0, 0.0
    while True:
        base = [n for n in geo if geo[n][5] == 0]
        ln = {n: float(np.linalg.norm(np.diff(geo[n][0], axis=0), axis=1).sum()) for n in base}
        sc = {n: [first_of[j] for j in _outs(n)[0][:4]] for n in base}
        run = dict(ln)
        for _ in range(400):
            ch = False
            for n in base:
                v = min(RUN_CAP, ln[n] + max([run[q] for q in sc[n]], default=0.0))
                if v > run[n] + 0.5:
                    run[n] = v
                    ch = True
            if not ch:
                break
        drop = [n for n in base if run[n] < MIN_RUN]
        if not drop:
            break
        for n in drop:
            c0 = geo[n][4][0]
            km_cut += ln[n] / 1000.0
            del geo[n]
            first_of.pop(c0, None)
            for d_ in extra_of.values():
                m2 = d_.pop(c0, None)
                if m2:
                    geo.pop(m2, None)
            n_cut += 1
    print(f"kurze Sackgassen entfernt: {n_cut} Spuren, {km_cut:.0f} km; es bleiben {len(geo)} Spuren", flush=True)

    def _cont(j, lk):
        """Zielspur im Folgeabschnitt j: derselbe Fahrstreifen, sonst der nächste rechts davon."""
        for q in range(lk, 0, -1):
            if j in extra_of[q]:
                return extra_of[q][j]
        return first_of[j]
    # v25: Eine linke Spur (Fahrstreifen 2) darf nur enden, wo der Folgeabschnitt eine mittlere oder linke Spur hat –
    # sonst spränge der Wagen am Ende 7,5 m nach rechts (ausgeglichen wird nur bis SHIFT_MAX).
    n_l = 0
    while True:
        bad = [c0 for c0, nm in third_of.items()
               if (lambda o: bool(o) and o[0] not in third_of and o[0] not in second_of)(_outs(nm)[0])]
        if not bad:
            break
        for c0 in bad:
            geo.pop(third_of.pop(c0), None)
            n_l += 1
    lens = {q: sum(float(np.linalg.norm(np.diff(geo[nm][0], axis=0), axis=1).sum()) for nm in d_.values()) / 1000.0
            for q, d_ in extra_of.items()}
    print(f"weitere Spuren nach dem Kürzen: Spur 1 {len(second_of)} Stücke / {lens[1]:.0f} km, "
          f"Spur 2 {len(third_of)} Stücke / {lens[2]:.0f} km ({n_l} linke Stücke ohne Anschluss entfernt)", flush=True)

    OUTS, conn, preds = {}, {}, defaultdict(list)
    for name in geo:
        lane, z, ways, fwds, chain, lk = geo[name]
        outs, st = _outs(name)
        OUTS[name] = outs
        if not outs:
            continue
        tgt = _cont(outs[0], lk)
        conn[name] = tgt
        preds[tgt].append((1, st[0], name, len(lane) - 1))
        if not lk:
            alts = outs[1:4]
            if alts and len(lane) > 2 * len(alts) + 2:
                for q, j in enumerate(alts):
                    preds[first_of[j]].append((0, st[1 + q], name, len(lane) - 3 - 2 * q))
    def _blend(lane, anchor, direction, at_start, gap):
        """Spur auf den ersten (bzw. letzten) L Metern von der geraden Verlängerung der Nachbarspur auf ihren
        eigenen Verlauf überblenden. So bleibt ein Abbieger auf der Ausfahrt erst auf der Hauptfahrbahn und
        schwenkt dann auf die Rampe; ein reiner Spurversatz wird zum sanften Spurwechsel."""
        seg = np.linalg.norm(np.diff(lane, axis=0), axis=1)
        d = np.r_[0, np.cumsum(seg)] if at_start else np.r_[np.cumsum(seg[::-1])[::-1], 0]
        tot = float(seg.sum())
        if tot < 15.0:
            return False
        own = _dir(lane, at_start)
        if float(own @ direction) > PARALLEL_MIN:        # fast parallel: seitlich versetzen, Verlauf (Kurve) behalten
            L = min(max(gap * 20.0, 30.0), 90.0, tot * 0.8)
            u = np.clip(d / L, 0, 1)
            g = anchor - (lane[0] if at_start else lane[-1])
            lane += g[None, :] * (1 - u * u * (3 - 2 * u))[:, None]
            return True
        L = min(max(gap * 10.0, 25.0), 45.0, tot * 0.8)   # Ausfahrt/Einfahrt: von der Verlängerung überblenden
        u = np.clip(d / L, 0, 1)
        w = (u * u * (3 - 2 * u))[:, None]
        ext = anchor[None, :] + direction[None, :] * (d if at_start else -d)[:, None]
        lane[:] = (1 - w) * ext + w * lane
        return True

    def _dir(lane, at_start):
        t = (lane[min(3, len(lane) - 1)] - lane[0]) if at_start else (lane[-1] - lane[max(0, len(lane) - 4)])
        return t / max(np.linalg.norm(t), 1e-9)

    n_start = n_end_fix = 0
    SHIFTS = {}
    orig0 = {n: (g[0][0].copy(), _dir(g[0], True)) for n, g in geo.items()}       # Spuranfänge vor dem Angleichen
    for tgt, lst in preds.items():                       # Spuranfang an den geradesten Vorgänger legen
        kind, stg, src, idx = max(lst)
        la = geo[src][0]
        ta = la[idx] - la[max(0, idx - 3)]
        ta = ta / max(np.linalg.norm(ta), 1e-9)
        if float(ta @ _dir(geo[tgt][0], True)) < STRAIGHT_MIN:
            continue
        gap = float(np.linalg.norm(la[idx] - geo[tgt][0][0]))
        if 0.25 < gap < SHIFT_MAX and _blend(geo[tgt][0], la[idx].copy(), ta, True, gap):
            n_start += 1
            SHIFTS[tgt + ".ai"] = SHIFTS.get(tgt + ".ai", []) + [("anfang", src, round(gap, 2))]
    for name, tgt in conn.items():                       # übrige Fortsetzungen: Spurende auf den Zielanfang führen
        la, lb = geo[name][0], geo[tgt][0]
        tb = _dir(lb, True)
        if float(_dir(la, False) @ tb) < STRAIGHT_MIN:
            continue
        gap = float(np.linalg.norm(lb[0] - la[-1]))
        if 0.25 < gap < SHIFT_MAX and _blend(la, lb[0].copy(), tb, False, gap):
            n_end_fix += 1
            SHIFTS[name + ".ai"] = SHIFTS.get(name + ".ai", []) + [("ende", tgt, round(gap, 2))]
    print(f"Übergänge stetig gemacht: {n_start} Spuranfänge, {n_end_fix} Spurenden", flush=True)
    import json as _json
    (BUILD / "ai_uebergaenge.json").write_text(_json.dumps(SHIFTS), encoding="utf-8")
    # v26: Verbindungen mit Knick langsam fahren (Radius-Deckel am Ende der Zulaufspur und am Anfang der Zielspur)
    slow_end, slow_start = {}, {}

    def _slow(src, tgt):
        c = float(_dir(geo[src][0], False) @ _dir(geo[tgt][0], True))
        if c < SLOW_COS:
            r_ = SLOW_R[1] if c < 0.5 else SLOW_R[0]
            slow_end[src] = min(slow_end.get(src, 1e9), r_)
            slow_start[tgt] = min(slow_start.get(tgt, 1e9), r_)
    for name, tgt in conn.items():
        _slow(name, tgt)
    for name, outs in OUTS.items():
        if geo[name][5] == 0:
            for j in outs[1:4]:
                _slow(name, first_of[j])
    # v26: Wendebogen am Kartenrand – Spur ohne Fortsetzung, deren Gegenspur am selben Knoten beginnt und die am
    # Kartenrand endet, läuft über einen Halbkreis auf die Gegenspur (enger Bogen = Schritttempo).
    uturn = {}
    if UTURN_AT_EDGE:
        for name, (lane, z, ways, fwds, chain, lk) in geo.items():
            if lk or OUTS.get(name):
                continue
            last = chain[-1]
            n_end = nodes_of(last)[1]
            r_last, _, _, f_last = dsegs[last]
            opp = [j for j in start_of[n_end] if j in first_of and dsegs[j][0] is r_last and dsegs[j][3] != f_last]
            if not opp:
                continue
            t = _dir(lane, False)
            if not bool(outside_map(lane[-1] + t * 60.0)[0]):
                continue                                             # kein Kartenrand: Ende bleibt (kein Wenden mitten im Netz)
            tgt = first_of[opp[0]]
            a, b_ = lane[-1], geo[tgt][0][0]
            c = (a + b_) / 2
            rho = float(np.linalg.norm(b_ - a)) / 2
            if rho < 0.8 or rho > 9.0:
                continue
            a0 = np.arctan2(a[1] - c[1], a[0] - c[0])
            best = None
            for sg in (1.0, -1.0):                                   # Drehsinn, bei dem die Tangente am Anfang in Fahrtrichtung zeigt
                tan = sg * np.array([-np.sin(a0), np.cos(a0)])
                if best is None or float(tan @ t) > best[0]:
                    best = (float(tan @ t), sg)
            ang = a0 + best[1] * np.linspace(0, np.pi, 11)[1:-1]
            arc = np.column_stack([c[0] + rho * np.cos(ang), c[1] + rho * np.sin(ang)])
            za = np.linspace(z[-1], geo[tgt][1][0], 11)[1:-1]
            uturn[name] = (f"u{name[1:]}", arc, za, tgt, max(rho, 3.0))
            slow_end[name] = min(slow_end.get(name, 1e9), 6.0)
            slow_start[tgt] = min(slow_start.get(tgt, 1e9), 6.0)
    n_ends = sum(1 for n_ in geo if n_ not in conn and n_ not in uturn)
    print(f"v26: langsam gefahrene Verbindungen {len(slow_end)}, Wendebögen am Kartenrand {len(uturn)}, "
          f"Spuren ohne Fortsetzung {n_ends} von {len(geo)}", flush=True)
    yaml = ["Author: Heidelberg", "Version: 30", "Splines:"]   # v30 = Ost-Stufe 1 (Neckartal Eberbach)
    payloads = []
    n_pts = 0
    n_junc = 0
    for name, (lane, z, ways, fwds, chain, lk) in geo.items():
        pts = np.column_stack([lane[:, 0] - ORIGIN_E, z - 100.0, ORIGIN_N - lane[:, 1]])
        vl = speed_limits(ways, fwds, lane)
        rad = np.minimum(radius(pts), (vl / 3.6) ** 2 / G_CORNER)
        if name in slow_end:                                         # v26: vor der Abbiegung abbremsen
            k_ = min(len(rad), 8)
            rad[-k_:] = np.minimum(rad[-k_:], slow_end[name])
        if name in slow_start:
            k_ = min(len(rad), 6)
            rad[:k_] = np.minimum(rad[:k_], slow_start[name])
        rec = np.column_stack((pts, rad, np.zeros(len(pts)))).astype("<f4")
        payloads.append((f"{name}.ai", struct.pack("<ii", -1, len(pts)) + rec.tobytes()))
        n_pts += len(pts)
        # Fortsetzungen am Spurende
        last = chain[-1]
        n_end = nodes_of(last)[1]
        r_last, _, _, f_last = dsegs[last]
        outs = OUTS[name]                                # v18: Reihenfolge vor dem Angleichen festgelegt
        yaml.append(f"- Name: {name}.ai")
        if name in uturn:                                            # v26: Wendebogen als eigene kurze Spur
            un, arc, za, tgt_u, rr = uturn[name]
            up = np.column_stack([arc[:, 0] - ORIGIN_E, za - 100.0, ORIGIN_N - arc[:, 1]])
            urec = np.column_stack((up, np.full(len(up), rr), np.zeros(len(up)))).astype("<f4")
            payloads.append((f"{un}.ai", struct.pack("<ii", -1, len(up)) + urec.tobytes()))
            n_pts += len(up)
            yaml.append(f"  ConnectEnd: {un}.ai@0")
            yaml += [f"- Name: {un}.ai", f"  ConnectEnd: {tgt_u}.ai@0"]
            continue
        if outs:
            if lk:                                                       # zweite Spur: geradeaus, sonst einfädeln
                yaml.append(f"  ConnectEnd: {conn[name]}.ai@0")
                continue
            yaml.append(f"  ConnectEnd: {first_of[outs[0]]}.ai@0")
            alts = outs[1:4]
            if alts and len(lane) > 2 * len(alts) + 2:
                yaml.append("  Junctions:")
                for q, j in enumerate(alts):
                    yaml += [f"  - Start: {len(lane) - 3 - 2 * q}", f"    End: {first_of[j]}.ai@0",
                             f"    Probability: {0.5 / len(alts) + 0.15:.2f}"]
                    n_junc += 1
    out_p = BUILD / "traffic_pilot" / "fast_lane.aip"
    tmp = out_p.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for n, p in payloads:
            zf.writestr(n, p)
        zf.writestr("config.yml", "\n".join(yaml) + "\n")
    tmp.replace(out_p)
    print(f"{len(payloads)} Splines, {n_pts} Punkte, {n_junc} Abzweige -> {out_p} ({out_p.stat().st_size / 1e6:.1f} MB)")
    import ai_nordschleife                           # Tunnelzufahrt zur Nordschleife (Runde bleibt frei)
    ai_nordschleife.ergaenzen(out_p)
    if "--check" in sys.argv:
        check(geo, int(sys.argv[sys.argv.index("--check") + 1]))


def check(geo, n):
    """Stichprobe: Spline-Höhe gegen installierte Fahrbahn (build_ai_traffic.heights)."""
    from build_ai_traffic import heights
    rng = np.random.default_rng(1)
    names = list(geo)
    pts, zs = [], []
    for _ in range(n):
        lane, z, *_ = geo[names[rng.integers(len(names))]]
        i = rng.integers(len(lane))
        pts.append(lane[i])
        zs.append(z[i])
    pts, zs = np.array(pts), np.array(zs)
    h = heights(pts, zs)
    d = (zs - 100) - h
    ok = np.isfinite(d)
    print(f"Höhenprüfung {n} Punkte: ohne Fahrbahn {int((~ok).sum())}, |Δ| median {np.median(np.abs(d[ok])):.3f} m, "
          f"95 % {np.percentile(np.abs(d[ok]), 95):.3f} m, >0,3 m: {int((np.abs(d[ok]) > 0.3).sum())}")


if __name__ == "__main__":
    main()
