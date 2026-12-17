"""Breite getrennter Richtungsfahrbahnen aus dem Abstand zur Gegenfahrbahn.

Befund (Bonfeld-Sitzung 30.11., Replay B 36; hier am Luftbild nachgemessen, E466920 N5473357): Das Basis-DLM gibt bei
autobahnähnlichen Bundesstraßen je Richtungsfahrbahn 10–11 m an (B 36, B 39, B 37, B 535, B 38a …), im Luftbild sind
es rund 8,4 m Asphalt und 3 m Mittelstreifen. Die beiden Fahrbahnen stießen dadurch fast aneinander (Achsabstand
11,7 m bei 11,0 m Breite), die Mittelleitplanke stand 0,3–0,6 m neben dem Asphalt, Fahrstreifen waren bis 5,5 m breit.

Regel: Hat ein Einbahnweg (Bundes-/Landes-/Kreisstraße, keine Rampe) links von sich eine gegenläufige Fahrbahn,
bleibt zwischen beiden ein Mittelstreifen von MEDIAN m: Breite = Achsabstand − MEDIAN, aber nie unter
Spurzahl × LANE_MIN + EDGE und nie breiter als bisher. Aufruf am Ende von roads.load_roads.

    python median_width.py        Übersicht (ändert nichts)
"""
import numpy as np
import shapely

OFF = False
BASES = {"trunk", "primary", "secondary", "tertiary"}
MEDIAN = 3.0          # m Mittelstreifen zwischen den Fahrbahnrändern
LANE_MIN = 3.25       # m je Fahrstreifen als Untergrenze
EDGE = 1.0            # m Randstreifen beider Seiten zusammen
SEARCH = 22.0         # m: so weit links wird die Gegenfahrbahn gesucht
STEP = 15.0           # m Abstand der Messpunkte
MIN_SHARE = 0.6       # Anteil der Messpunkte, die eine Gegenfahrbahn haben müssen
MIN_GAIN = 0.8        # m: kleinere Korrekturen bleiben
SINGLE_MIN = 5.5      # m: Untergrenze je Richtungsfahrbahn


INFO = {}             # Weg-ID -> (alte Breite, neue Breite, Achsabstand)


def _cand(r):
    return (r["oneway"] in ("yes", "1", "-1") and r["hw"] in BASES and r.get("junction") != "roundabout"
            and not r.get("tunnel") and r["line"].length >= 30)


def _lanes(r):
    for key in ("lanes", "fsz"):
        try:
            n = int(str(r.get(key) or 0).split(";")[0])
        except ValueError:
            n = 0
        if n:
            return n
    return 2


def clamp(roads, apply=True):
    """Setzt r["w"] der betroffenen Wege neu; liefert INFO."""
    INFO.clear()
    if OFF:
        return INFO
    cand = [r for r in roads if _cand(r)]
    if not cand:
        return INFO
    tree = shapely.STRtree([r["line"] for r in cand])
    new = {}
    for r in cand:
        ln = r["line"]
        sv = np.arange(STEP / 2, ln.length, STEP)
        if r["oneway"] == "-1":
            sgn = -1.0
        else:
            sgn = 1.0
        ds = []
        for s in sv:
            p = ln.interpolate(s)
            a, b = ln.interpolate(max(0.0, s - 2)), ln.interpolate(min(ln.length, s + 2))
            t = np.array([b.x - a.x, b.y - a.y]) * sgn
            nt = np.linalg.norm(t)
            if nt < 1e-6:
                continue
            t /= nt
            left = np.array([-t[1], t[0]])
            best = None
            for j in tree.query(p, predicate="dwithin", distance=SEARCH):
                o = cand[j]
                if o is r:
                    continue
                so = o["line"].project(p)
                q = o["line"].interpolate(so)
                v = np.array([q.x - p.x, q.y - p.y])
                d = float(np.linalg.norm(v))
                if d < 3.0 or v @ left < 0.8 * d:              # nur quer nach links
                    continue
                a2 = o["line"].interpolate(max(0.0, so - 2))
                b2 = o["line"].interpolate(min(o["line"].length, so + 2))
                to = np.array([b2.x - a2.x, b2.y - a2.y]) * (-1.0 if o["oneway"] == "-1" else 1.0)
                if np.linalg.norm(to) < 1e-6 or (to / np.linalg.norm(to)) @ t > -0.9:   # gegenläufig
                    continue
                if best is None or d < best:
                    best = d
            if best is not None:
                ds.append(best)
        if len(sv) == 0 or len(ds) < MIN_SHARE * len(sv):
            continue
        d = float(np.percentile(ds, 30))
        w_min = max(_lanes(r) * LANE_MIN + EDGE, SINGLE_MIN)
        w_new = max(w_min, d - MEDIAN)
        if r["w"] - w_new >= MIN_GAIN:
            new[r["id"]] = (r["w"], round(w_new, 2), d)
    INFO.update(new)
    if apply:
        for r in cand:
            if r["id"] in new:
                r["w"] = new[r["id"]][1]
    return INFO


if __name__ == "__main__":
    import collections
    import roads as R
    R.MEDIAN_CLAMP = False
    rl = R.load_roads()
    info = clamp(rl, apply=False)
    by = {r["id"]: r for r in rl}
    km = collections.Counter()
    ex = {}
    for i, (w0, w1, d) in info.items():
        r = by[i]
        key = (r.get("ref") or r["hw"])
        km[key] += r["line"].length / 1000
        ex.setdefault(key, []).append((w0, w1, d))
    print(f"{len(info)} Wege, {sum(km.values()):.1f} km")
    for k, v in km.most_common(30):
        a = np.array(ex[k])
        print(f"{v:6.1f} km  {k:<12} Breite {a[:, 0].mean():.1f} -> {a[:, 1].mean():.1f} (min {a[:, 1].min():.1f}), "
              f"Achsabstand {a[:, 2].mean():.1f}")


# ---------------------------------------------------------------------------------------------------------------------.
# Messung build/perf/a6_sinsheim: Bei E 482–487 liegen die OSM-Achsen der beiden Richtungsfahrbahnen
# 11,6–14,2 m auseinander, jede Fahrbahn ist 14,5 m breit -> Überlappung bis 2,9 m, kein Mittelstreifen, keine
# Mittelleitplanke (MEDIAN_MIN 0,7), Querrampe im linken Fahrstreifen bis 18 %. Verengen reicht nicht (3 Spuren +
# Standstreifen), deshalb werden beide Achsen nach außen versetzt, bis Rand-zu-Rand MW_MEDIAN bleibt.
#   - nur hw == "motorway" (keine Rampen), gegenläufige Fahrbahn links, beide nicht im Tunnel
#   - Versatz je Achse = (MW_MEDIAN − Lücke) / 2, Hüllkurve mit weichem Ein-/Auslauf über MW_RAMP m (längs)
#   - Knoten der versetzten Wege wandern mit; andere Wege (Rampen, Rastanlagen-Gassen, Brücken …), die an einem
#     versetzten Knoten hängen, nehmen den Versatz am Knoten voll mit und blenden ihn über MW_FADE m aus
#   - SHIFTS: Weg-ID -> (Stationen, Versatzvektoren) für chains._install (Profilstationen alter Caches mitführen)
# Aus: MW_SEPARATE = False (alter Stand exakt).
MW_SEPARATE = True
MW_MEDIAN = 1.5        # m Rand-zu-Rand zwischen gegenläufigen Autobahn-Fahrbahnen (Mittelleitplanke braucht >= 0,7)
MW_SEARCH = 40.0       # m: Suchradius Gegenfahrbahn (Achse)
MW_STEP = 5.0          # m Abtastung der Lücke
MW_RAMP = 100.0        # m weicher Ein-/Auslauf des Versatzes längs
MW_MAX = 3.5           # m: mehr Versatz je Achse nicht (Ausnahme -> Meldung)
MW_PASSES = 2          # Durchgänge (der zweite schließt Restlücken an Stößen/Kurven)
MW_FADE = 40.0         # m: Anschlusswege blenden den Knotenversatz über diese Länge aus (höchstens halbe Weglänge)
MW_INFO = {}           # Weg-ID -> max. Versatz (m)
SHIFTS = {}            # Weg-ID -> (alte Koordinaten (n,2), Versatz (n,2)) – nur geänderte Wege
MW_LOG = []


def _tangent(xy, sgn):
    t = np.gradient(xy, axis=0) * sgn
    n = np.linalg.norm(t, axis=1, keepdims=True)
    return t / np.maximum(n, 1e-9)


def _stations(xy):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]


def _smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def separate(roads):
    """Versetzt gegenläufige Autobahn-Richtungsfahrbahnen auseinander (siehe oben). Ändert r["xy"], r["line"],
    r["len"] der betroffenen und angeschlossenen Wege; liefert MW_INFO. SHIFTS: Summe aller Durchgänge."""
    MW_INFO.clear(); SHIFTS.clear(); MW_LOG.clear()
    if not MW_SEPARATE:
        return MW_INFO
    for _ in range(MW_PASSES):
        sh, info = _separate_once(roads)
        if not sh:
            break
        for wid, (old, vec) in sh.items():
            if wid in SHIFTS:
                SHIFTS[wid] = (SHIFTS[wid][0], SHIFTS[wid][1] + vec)
            else:
                SHIFTS[wid] = (old, vec)
        for wid, v in info.items():
            MW_INFO[wid] = MW_INFO.get(wid, 0.0) + v
    return MW_INFO


def _separate_once(roads):
    from scipy.spatial import cKDTree
    MW_INFO, SHIFTS = {}, {}
    mw = [r for r in roads if r["hw"] == "motorway" and not r.get("tunnel") and r["line"].length >= 2]
    if len(mw) < 2:
        return SHIFTS, MW_INFO
    lines = [r["line"] for r in mw]
    tree = shapely.STRtree(lines)
    # 1) Lücke abtasten: Punkt, Fahrtrichtung, nötiger Versatz nach rechts (außen)
    P, H, Q = [], [], []
    for i, r in enumerate(mw):
        ln = r["line"]
        sgn = -1.0 if r["oneway"] == "-1" else 1.0
        for s in np.r_[np.arange(0.0, ln.length, MW_STEP), ln.length]:
            p = ln.interpolate(s)
            a, b = ln.interpolate(max(0.0, s - 2)), ln.interpolate(min(ln.length, s + 2))
            t = np.array([b.x - a.x, b.y - a.y]) * sgn
            nt = np.linalg.norm(t)
            if nt < 1e-6:
                continue
            t /= nt
            left = np.array([-t[1], t[0]])
            need = 0.0
            for j in tree.query(p, predicate="dwithin", distance=MW_SEARCH):
                if j == i:
                    continue
                o = mw[j]
                so = o["line"].project(p)
                q = o["line"].interpolate(so)
                v = np.array([q.x - p.x, q.y - p.y])
                d = float(np.linalg.norm(v))
                if d > 0.5 and v @ left < 0.5 * d:            # nur links (oder deckungsgleich)
                    continue
                a2 = o["line"].interpolate(max(0.0, so - 2)); b2 = o["line"].interpolate(min(o["line"].length, so + 2))
                to = np.array([b2.x - a2.x, b2.y - a2.y]) * (-1.0 if o["oneway"] == "-1" else 1.0)
                if np.linalg.norm(to) < 1e-6 or (to / np.linalg.norm(to)) @ t > -0.9:   # nur gegenläufig
                    continue
                gap = d - (r["w"] + o["w"]) / 2
                need = max(need, (MW_MEDIAN - gap) / 2)
            P.append((p.x, p.y)); H.append(t); Q.append(need)
    P, H, Q = np.array(P), np.array(H), np.array(Q)
    hot = Q > 1e-3
    if not hot.any():
        return SHIFTS, MW_INFO
    big = Q > MW_MAX
    for k in np.flatnonzero(big)[:20]:
        MW_LOG.append(f"Versatz {Q[k]:.2f} m > MW_MAX bei E{P[k,0]:.0f} N{P[k,1]:.0f} -> auf {MW_MAX} m begrenzt")
    Q = np.minimum(Q, MW_MAX)
    Ph, Hh, Qh = P[hot], H[hot], Q[hot]
    kd = cKDTree(Ph)

    # 2) Versatz je Stützpunkt: Hüllkurve über Abtastpunkte derselben Fahrbahn (gleiche Richtung, quer < 2 m)
    def field(xy, tang):
        out = np.zeros(len(xy))
        for k, cand in enumerate(kd.query_ball_point(xy, MW_RAMP)):
            if not cand:
                continue
            c = np.asarray(cand)
            dv = Ph[c] - xy[k]
            along = np.abs(dv @ tang[k])
            lat = np.abs(dv @ np.array([-tang[k, 1], tang[k, 0]]))
            same = (Hh[c] @ tang[k] > 0.9) & (lat < 2.0 + along ** 2 / 1400.0)   # Kurven bis R ~700 m
            if not same.any():
                continue
            out[k] = float(np.max(Qh[c[same]] * _smoothstep(1.0 - along[same] / MW_RAMP)))
        return out

    moved = {}                                              # Knoten-ID -> Versatzvektor
    for r in mw:
        xy = np.asarray(r["xy"], float)
        sgn = -1.0 if r["oneway"] == "-1" else 1.0
        tang = _tangent(xy[:, :2], sgn)
        sh = field(xy[:, :2], tang)
        if sh.max() < 1e-3:
            continue
        right = np.c_[tang[:, 1], -tang[:, 0]]
        vec = right * sh[:, None]
        SHIFTS[r["id"]] = (xy[:, :2].copy(), vec)
        MW_INFO[r["id"]] = float(sh.max())
        for nid, v in zip(r["nodes"], vec):
            if nid in moved:
                moved[nid] = 0.5 * (moved[nid] + v)        # Stoß zweier versetzter Wege: Mittel
            else:
                moved[nid] = v
    if not moved:
        return SHIFTS, MW_INFO
    # 3) versetzte Wege: Knotenvektoren (gemittelt an Stößen) anwenden
    for r in mw:
        if r["id"] not in SHIFTS:
            continue
        old, vec = SHIFTS[r["id"]]
        vec = np.array([moved.get(n, v) for n, v in zip(r["nodes"], vec)])
        SHIFTS[r["id"]] = (old, vec)
    # 4) alle anderen Wege an versetzten Knoten: Knotenversatz voll, über MW_FADE ausblenden
    for r in roads:
        if r["id"] in SHIFTS:
            continue
        nodes = r["nodes"]
        hit = [(k, moved[n]) for k, n in enumerate(nodes) if n in moved]
        if not hit:
            continue
        xy = np.asarray(r["xy"], float)
        st = _stations(xy[:, :2])
        fade = min(MW_FADE, 0.5 * st[-1]) if len(hit) > 1 else min(MW_FADE, 0.9 * st[-1])
        vec = np.zeros((len(xy), 2))
        for k, v in hit:
            w = _smoothstep(1.0 - np.abs(st - st[k]) / max(fade, 1e-6))
            vec += w[:, None] * v
        SHIFTS[r["id"]] = (xy[:, :2].copy(), vec)
    # 5) Geometrie schreiben
    by = {r["id"]: r for r in roads}
    for wid, (old, vec) in SHIFTS.items():
        r = by[wid]
        xy = np.asarray(r["xy"], float).copy()
        xy[:, :2] = old + vec
        r["xy"] = xy
        r["line"] = shapely.LineString(xy[:, :2])
        r["len"] = float(r["line"].length)
    return SHIFTS, MW_INFO


def shift_points(wid, pts):
    """Versatz eines geänderten Wegs an beliebigen Punkten (nächster alter Stützpunkt, linear längs) -> (n,2)."""
    if wid not in SHIFTS:
        return np.zeros((len(pts), 2))
    old, vec = SHIFTS[wid]
    ln = shapely.LineString(old)
    st = _stations(old)
    s = shapely.line_locate_point(ln, shapely.points(np.asarray(pts)[:, :2]))
    return np.c_[np.interp(s, st, vec[:, 0]), np.interp(s, st, vec[:, 1])]
