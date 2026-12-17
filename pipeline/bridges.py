"""Brückenprofile (Deckhöhe aus DOM1) und Brückengeometrie (Deck, Überbau, Brüstung, Pfeiler)."""
import numpy as np
from scipy import ndimage

from geo import Field

_PROFILE = {}
GROUND_ENDS = {}      # way-id -> (start_am_boden, ende_am_boden)
END_NODES = {}        # Knoten-ID -> (Brückenweg, am_Anfang)
_RAIL_FIX = None      # rail_bridge_fix.ensure – Gleisbrücken bekommen ihr Profil von dort
# Brücken, die im Oberflächenmodell fehlen (nach der Befliegung gebaut). Weg-ID -> Deckhöhe (Anfang, Ende)
# in m ü. NN, gerade verbunden mit leichter Kuppe. Ohne den Eintrag misst profile() dort die Fläche UNTER der Brücke.
# B 38 Mannheim, BBC-Behelfsbrücke über die Riedbahn (E463890–463945 N5483665–5483698): lag auf Gleishöhe 98,6 m,
# die Anschlüsse liegen bei 104,3 m (West) und 106,0 m (Ost).
# B 37/B 45 Hirschhorn, Neckarbrücke Ost (roads.BRIDGE_FIX): Am Tunnelportal misst das Oberflächenmodell den Hang
# über dem Portal (139,3 m), das Deck liegt dort bei 135,2 m und fällt gleichmäßig auf 133,6 m. Dritter Wert = Kuppe
# als Anteil der Länge (ohne Angabe 0,4 %).
DECK_FIX = {1475998083: (105.9, 104.6), 1475998084: (104.6, 105.9), 144573696: (135.2, 133.6, 0.0)}
# Rampenbrücken auf die Parkdecks (parkdecks.py) – Ende am Deck = Deckebene
DECK_FIX[188560358] = (115.73, 115.3, 0.0)      # Rohrbach-Süd, Abfahrt (lag mit 114,5 m 1,2 m unter dem Deck)
DECK_FIX[200414479] = (114.0, 116.8, 0.0)       # Busdeck Wiesloch-Walldorf, Auffahrt (im DOM gleichmäßig steigend)
# Walldorfer Straße, Bahnbrücke am Bahnhof Wiesloch-Walldorf – das Ostende sackte auf 117,1 m ab (unter dem
# Widerlager hat das Geländemodell ein Loch), gemessen 117,9 m an beiden Enden und 118,2 m in der Mitte.
DECK_FIX[5078579] = (117.9, 117.9)
# Auffahrt Relaisstraße auf die B 36 Mannheim-Rheinau – das Deck begann
# 0,3 m unter der daneben endenden B 36 (109,33 gegen ~109,6 m); die B-36-Fläche reichte als Stufe in die Spur
DECK_FIX[42412856] = (109.55, 109.79, 0.0)
# B-3-Brücke südlich Leimen/Rohrbach (E476636 N5465500) – Nordende
# lag auf 109,61 m, das Oberflächenmodell zeigt 110,89 m (Süd 111,12 m); davor Senke 0,7 m + Kuppe
DECK_FIX[24900903] = (110.89, 111.12, 0.0)
# A-5-Rampe über die Bahn (E473403 N5473696) – Nordende lag auf 115,5 m
# (Senke 0,7 m davor), Deck sonst 116,1 m; jetzt 116,0 -> 115,9 m mit flacher Wölbung
DECK_FIX[143862038] = (116.0, 115.9, 0.002)
# Brücke 25357725 Nordende lag auf 106,4 m statt 109,26 m (DOM
# durchgehend 109,4 -> 109,3 m), Brücke 63405622 0,4 m unter dem DOM; siehe roads._NODE_FIX
DECK_FIX[25357725] = (109.33, 109.26, 0.0)
DECK_FIX[63405622] = (109.0, 108.70, 0.0)
DECK_FIX[786357821] = (103.72, 103.69, 0.0)   # B 37/L 637-Knoten, Kante 24 cm (Kontrollfahrt)
DECK_FIX[156202537] = (111.72, 111.80, 0.0)     # Feldwegbrücke über die L 531 (feldwege.py) – DOM-Profil stieg auf 112,9
DECK_FIX[786357822] = (103.72, 103.84, 0.0)
# Speyerer Straße, Zufahrt von der Lessingstraße
# (E476757 N5472168) – das Deck der Zufahrt lag im Keil 17 cm unter dem daneben einlaufenden Hauptdeck (115,27 gegen
# 115,45 m); mit dieser Wölbung liegen beide über die ganze Überlappung auf ±2 cm gleich.
DECK_FIX[25129818] = (114.76, 115.60, 0.0048)
_DECK = {}


def init_ground_ends(ways):
    """Ein Brückenende liegt am Boden, wenn der Knoten zu einem Nicht-Brücken-Weg gehört
    oder kein anderes Brückenstück dort anschließt."""
    nonbridge, bridge_cnt = set(), {}
    for w in ways:
        if w["bridge"]:
            for n in (w["nodes"][0], w["nodes"][-1]):
                bridge_cnt[n] = bridge_cnt.get(n, 0) + 1
        else:
            nonbridge.update(w["nodes"])
            if "hw" in w and len(w["xy"]) >= 2:
                for n, at0 in ((w["nodes"][0], True), (w["nodes"][-1], False)):
                    lst = _ZUFAHRT.setdefault(n, [])      # wird auch für Gleise aufgerufen -> nicht leeren
                    if not any(o["id"] == w["id"] and a == at0 for o, a in lst):
                        lst.append((w, at0))
    for w in ways:
        if w["bridge"]:
            a, b = w["nodes"][0], w["nodes"][-1]
            GROUND_ENDS[w["id"]] = (a in nonbridge or bridge_cnt.get(a, 0) < 2,
                                    b in nonbridge or bridge_cnt.get(b, 0) < 2)
            for nid, at0 in ((a, True), (b, False)):
                if nid in nonbridge and bridge_cnt.get(nid, 0) == 1:
                    END_NODES[nid] = (w, at0)


_ZUFAHRT = {}         # Knoten -> [(Nicht-Brücken-Weg, endet dort mit seinem Anfang)]


def approach_z(w, at0, dist):
    """Höhe der einzigen Zufahrtsstraße `dist` m
    vor dem Brückenende, sonst None. Für die Übergangsplatte in build.add_bridge – sie darf nicht über eine steil
    abfallende Zufahrt hinausragen (Alte Brücke Süd: 37 cm Stufe am Brückentor)."""
    nid = w["nodes"][0 if at0 else -1]
    e = END_NODES.get(nid)
    if e is None or e[0]["id"] != w["id"]:
        return None
    cand = _ZUFAHRT.get(nid, [])
    if len(cand) != 1:
        return None
    r, r_at0 = cand[0]
    import roads as R
    try:
        xy, z = R.road_profile(r)
    except Exception:
        return None
    xy, z = np.asarray(xy, float), np.asarray(z, float)
    if not r_at0:
        xy, z = xy[::-1], z[::-1]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    if s[-1] < dist:
        return None
    return float(np.interp(dist, s, z))


def end_height(nid):
    """Deckhöhe am Brückenende (für anschließende Straßen), sonst None."""
    e = END_NODES.get(nid)
    if e is None:
        return None
    w, at0 = e
    if w.get("line") is None:
        return None
    s, xy, z, _ = profile(w)
    return float(z[0] if at0 else z[-1])


def _densify(xy, step):
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    n = max(2, int(np.ceil(d[-1] / step)) + 1)
    s = np.linspace(0, d[-1], n)
    return s, np.stack([np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])], 1)


def _normals(xy):
    t = np.gradient(xy, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.stack([-t[:, 1], t[:, 0]], 1), t


def profile(w, step=2.0):
    """-> (s, xy, z) Deckoberkante entlang des Wegs."""
    key = w["id"]
    if w.get("deck"):                           # Weg auf einem Parkdeck – Profil ist die Deckebene
        if key not in _DECK:
            import parkdecks
            _DECK[key] = parkdecks.way_profile(w, step, _densify, Field)
        return _DECK[key]
    if key in DECK_FIX:
        if key not in _DECK:
            s, xy = _densify(w["xy"], step)
            lo, hi = xy.min(0) - 25, xy.max(0) + 25
            zg = Field(lo[0], lo[1], hi[0], hi[1], smooth=1.5)(xy[:, 0], xy[:, 1])
            za, zb, *hump = DECK_FIX[key]
            t = s / max(s[-1], 1e-6)
            _DECK[key] = (s, xy, za + (zb - za) * t + (hump[0] if hump else 0.004) * s[-1] * 4 * t * (1 - t), zg)
        return _DECK[key]
    if _RAIL_FIX is not None and "hw" not in w and "kind" in w:
        _RAIL_FIX(w)                     # Gleisbrücke (Höhe der Anschlussgleise / bündig im Straßendeck)
    if key in _PROFILE:
        return _PROFILE[key]
    s, xy = _densify(w["xy"], step)
    lo, hi = xy.min(0) - 25, xy.max(0) + 25
    ground = Field(lo[0], lo[1], hi[0], hi[1], smooth=1.5)
    zg = ground(xy[:, 0], xy[:, 1])
    dom = Field(lo[0], lo[1], hi[0], hi[1], src="dom", fill=False)
    nrm, _ = _normals(xy)
    width = w.get("w", 4.0)
    samples = np.stack([dom(*(xy + nrm * o).T) for o in (-width / 3, 0.0, width / 3)])
    with np.errstate(all="ignore"):
        p = np.nanpercentile(samples, 25, axis=0)
    ok = ~np.isnan(p)
    g0, g1 = GROUND_ENDS.get(key, (True, True))
    # Ende nur dann "am Boden", wenn Oberfläche ≈ Gelände (sonst liegt es über einer Senke/Unterführung)
    if ok[0] and p[0] - zg[0] > 1.5:
        g0 = False
    if ok[-1] and p[-1] - zg[-1] > 1.5:
        g1 = False
    dom_ok = bool(ok.mean() > 0.6)
    if dom_ok:
        p = np.interp(s, s[ok], p[ok])
        k = max(3, int(30 / step) | 1)
        med = ndimage.median_filter(p, size=k, mode="nearest")
        out = (p - med > 1.0) | (p - med < -1.5)
        p[out] = med[out]
        # Aufbauten an den Enden (Brückentor, Turm, Schilderbrücke): über Verlauf der Brücke -> fortsetzen
        if s[-1] > 30:
            for end in (0, 1):
                idx = np.where((s >= 12) & (s <= 40))[0] if end == 0 else \
                    np.where((s[-1] - s >= 12) & (s[-1] - s <= 40))[0]
                if len(idx) < 3:
                    continue
                c = np.polyfit(s[idx], p[idx], 1)
                tip = s < 12 if end == 0 else (s[-1] - s) < 12
                fit = np.polyval(c, s[tip])
                if (p[tip] - fit).max() > 1.0:
                    p[tip] = np.minimum(p[tip], fit)
        z = ndimage.gaussian_filter1d(p, 10 / step, mode="nearest")
    else:
        # Rückfall: lineare Verbindung der Enden (Bodenenden = Gelände, sonst Gelände + 6 m)
        za = zg[0] if g0 else zg[0] + 6.0
        zb = zg[-1] if g1 else zg[-1] + 6.0
        t = s / max(s[-1], 1e-6)
        z = za + (zb - za) * t + 0.004 * s[-1] * 4 * t * (1 - t)
    # Bodenenden weich an die Straße anschließen.
    # Länge nach Höhenunterschied (8..40 m, höchstens die halbe Brücke) und S-förmig – vorher fest
    # 8 m linear, das zog das Deck am Brückenkopf mit bis zu 19 % Knick auf Geländehöhe.
    def _blend(dist, dz):
        # S-Kurve über L hat die Spitzenkrümmung 6·dz/L² -> für Halbmesser >= 1500 m: L >= sqrt(6·dz·1500)
        L = min(max(float(np.sqrt(6.0 * abs(dz) * 1500.0)), 8.0), max(float(s[-1]) / 2, 4.0))
        u = np.clip(dist / L, 0, 1)
        return u * u * (3 - 2 * u)
    # Mit gültigem Oberflächenmodell bleibt das Deck bis zum Ende auf seiner gemessenen Höhe (das IST die echte
    # Fahrbahn; das Geländemodell ist am Widerlager unzuverlässig). Den Anschluss der Straße an das Deck übernimmt
    # bridge_joints.harmonize (Brücke hat Vorrang). Nur geschätzte Profile (ohne DOM) werden ans Gelände geführt.
    if not dom_ok:
        if g0:
            b = _blend(s, z[0] - zg[0])
            z = zg[0] * (1 - b) + z * b
        if g1:
            b = _blend(s[-1] - s, z[-1] - zg[-1])
            z = zg[-1] * (1 - b) + z * b
    z = np.maximum(z, zg + 0.05)
    _PROFILE[key] = (s, xy, z, zg)
    return _PROFILE[key]


def z_at(w, pts):
    """Deckhöhe für beliebige Punkte nahe der Achse (Projektion auf Achse)."""
    s, xy, z, _ = profile(w)
    seg = np.diff(xy, axis=0)
    L2 = np.maximum((seg ** 2).sum(1), 1e-9)
    out = np.empty(len(pts))
    for i, p in enumerate(pts):
        t = np.clip(((p - xy[:-1]) * seg).sum(1) / L2, 0, 1)
        proj = xy[:-1] + seg * t[:, None]
        j = int(np.argmin(((proj - p) ** 2).sum(1)))
        out[i] = z[j] + (z[j + 1] - z[j]) * t[j]
    return out


def geometry(w, deck_w, parapet=1.0, avoid=None, par_block=None):
    """-> dict mit (V,T)-Paaren: deck, parapet (Kollision), structure (Optik), piers (Kollision)."""
    s, xy, z, zg = profile(w)
    nrm, tan = _normals(xy)
    L, R = xy + nrm * deck_w / 2, xy - nrm * deck_w / 2
    n = len(xy)
    span = s[-1]
    thick = float(np.clip(0.9 + 0.012 * min(span, 150), 0.9, 2.5))

    def strip(a, za, b, zb, both=False):
        V = np.vstack([np.column_stack([a, za]), np.column_stack([b, zb])])
        i = np.arange(n - 1)
        T = np.concatenate([np.stack([i, i + 1, n + i + 1], 1), np.stack([i, n + i + 1, n + i], 1)])
        if both:
            T = np.concatenate([T, T[:, ::-1]])
        return V, T

    deck_V = np.vstack([np.column_stack([L, z]), np.column_stack([R, z])])
    i = np.arange(n - 1)
    deck_T = np.concatenate([np.stack([i, n + i, n + i + 1], 1), np.stack([i, n + i + 1, i + 1], 1)])

    par = [strip(L, z, L, z + parapet, True), strip(R, z, R, z + parapet, True)]
    if par_block is not None:
        # Geländer nicht auf anschließende/benachbarte Fahrbahnen gleicher Höhe stellen
        # (seit die Kollision wirkt, standen dort Betonklötze mitten auf der Straße, z. B. A5/B535).
        cut = []
        for (V, T), edge in zip(par, (L, R)):
            bad = np.asarray(par_block(edge, z), bool)
            q = np.arange(len(T)) % (2 * (n - 1)) % (n - 1)       # Abschnitt i jedes Dreiecks
            keep = ~(bad[q] | bad[q + 1])
            cut.append((V, T[keep]))
        par = [c for c in cut if len(c[1])]
    struct = [strip(L, z - thick, L, z, True), strip(R, z - thick, R, z, True),
              strip(L, z - thick, R, z - thick, True)]
    # Pfeiler alle ~32 m, nur wo Luft darunter ist
    piers = []
    if span > 24:
        k = int(span // 32)
        for ps in np.linspace(0, span, k + 2)[1:-1]:
            j = int(np.argmin(np.abs(s - ps)))
            top = z[j] - thick
            bot = zg[j] - 1.0
            if top - zg[j] < 2.5:
                continue
            c, t, nn = xy[j], tan[j], nrm[j]
            hw, hl = max(1.2, deck_w * 0.3), 0.8
            corners = [c + nn * a * hw + t * b * hl for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            if avoid is not None:
                import shapely
                if shapely.Polygon(corners).buffer(0.5).intersects(avoid):
                    continue                    # kein Pfeiler auf Fahrbahn oder Gleis
            for q in range(4):
                a, b = corners[q], corners[(q + 1) % 4]
                piers.append((np.array([[*a, bot], [*b, bot], [*b, top], [*a, top]]),
                              np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]])))
    return dict(deck=(deck_V, deck_T), parapet=_merge(par) if par else None, structure=_merge(struct),
                piers=_merge(piers) if piers else None)


def _merge(parts):
    V, T, off = [], [], 0
    for v, t in parts:
        V.append(v)
        T.append(t + off)
        off += len(v)
    return np.vstack(V), np.vstack(T)
