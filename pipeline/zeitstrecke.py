"""Zeitstrecken auf öffentlichen Straßen (STRECKEN).

Time Attack wie im Free Roam von AC EVO – Bögen an
Start/Ziel, Kontrollpunkt-Markierungen, Strecken auf der Karte, „Zum Start“ im Menü; dazu Weißer Stein und Königstuhl.

Strecken (STRECKEN):
  l596           L 596 Ziegelhausen – Peterstal – Wilhelmsfeld (Kette über die Ref., Tore/KP unverändert seit 6.12.)
  weisser_stein  Bergstraße Dossenheim – Weißer Stein (Hauptweg / Am Weißen Stein, weisser_stein.BERGSTRASSE)
  koenigstuhl    Klingenteichstraße – Gaiberger Weg – Kohlhöferweg – Chaisenweg (K 9708/K 9710) bis vor den Königstuhl
                 (öffentliche Straße; NICHT die Rallye-Strecke auf Waldwegen aus rallye.py)

Teile:
  Tore        je Strecke ein Bogen an Start und Ziel (zwei Stützen neben dem Fahrbahnrand, Banner mit Streckenname und
              „START / ZIEL“ in mind. 4,8 m lichter Höhe, Flaggenlinie auf der Fahrbahn) und an jedem Kontrollpunkt ein
              Paar schmaler Nummerntafeln neben der Fahrbahn -> build/zeitstrecke.kn5 (ohne Kollision; make_track lädt sie
              mit den Blöcken aus BLOECKE). Stützen/Tafeln, die in einer Fahrbahn, einem Gebäude oder einer befestigten
              Fläche stünden, entfallen (Bericht).
  Zeitnahme   EIN Server-Skript build/zeitstrecke.lua für alle Strecken (Vorlage zeitstrecke_vorlage.lua + Tabelle
              STRECKEN aus _lua_daten). Nach <Server>/wwwroot kopieren.
  KI          ai_network.py lässt die Wege aus wege_ohne_ki() aus (Vereinigung aller Strecken mit ohne_ki).
  Teleports   teleports.DESTINATIONS: je Strecke zwei Ziele 60 m vor den Linien.
  Dashboard   build/zeitstrecken.json (Strecken samt Rallye: Chat-Präfix, Länge, Mindestzeit, Tore in AC-Koordinaten).

    python zeitstrecke.py        -> build/zeitstrecke.kn5 + build/zeitstrecke.lua + build/zeitstrecken.json + Bericht
    ZS_AUSGABE=build/perf/x python zeitstrecke.py   -> dieselben Dateien in den Ordner (Probelauf; relativ zu AC-Heidelberg)
"""
import os
from pathlib import Path

import numpy as np
import shapely

from config import BUILD, ORIGIN_E, ORIGIN_N

OBEN = 1727063473            # Endknoten Wilhelmsfeld (Heidelberger Straße / Altenbacher Straße)
TOR_UNTEN = 120.0            # m oberhalb des Endes der Zweirichtungsfahrbahn in Ziegelhausen
TOR_OBEN = 150.0             # m vor dem Endknoten in Wilhelmsfeld
KP_ABSTAND = 400.0           # Kontrollpunkte
KP_BREITE = 12.0             # halbe Breite der Kontrollpunkte (m), großzügig für Ausritte
LINIE_T = 0.8                # Tiefe des Flaggenstreifens (m)
HERE = Path(__file__).resolve().parent

# mehrere Strecken. wege = Weg-IDs von unten nach oben (None = L-596-Kettenläufer kette_l596);
# tor_unten/tor_oben = m ab Kettenanfang bzw. vor Kettenende; verschieben = Kontrollpunkte bis ±60 m von Einmündungen
# und engen Kurven weg (L 596: aus, damit Tore/KP exakt wie seit 6.12. bleiben); bloecke = 2-km-Blöcke (E ungerade,
# N gerade) mit Teilen der Strecke (make_track lädt zeitstrecke.kn5 mit ihnen; build() prüft die Liste nach).
STRECKEN = {
    "l596": dict(
        titel="L 596", name="L 596 Ziegelhausen – Peterstal – Wilhelmsfeld", kurz="L 596", banner="L 596  ZIEGELHAUSEN – WILHELMSFELD",
        chat="Zeitstrecke", speicher="hd_zs_", ziele=("Ziegelhausen → Wilhelmsfeld", "Wilhelmsfeld → Ziegelhausen"),
        orte=("Ziegelhausen", "Wilhelmsfeld"), ohne_ki=True, wege=None, tor_unten=TOR_UNTEN, tor_oben=TOR_OBEN, verschieben=False, min_s=150,
        bloecke=((481, 5472), (481, 5474), (481, 5476), (481, 5478))),
    # Bergstraße ab dem Ende der Talstraße (Mühltal, Dossenheim). Die letzten Häuser stehen bis s ≈ 95 m rund 24 m neben
    # der Achse (LoD2); Start bei s = 200 m. Ziel 117 m vor dem Parkplatz am Gipfel (Am Weißen Stein endet bei s = 5237).
    "weisser_stein": dict(
        titel="Weißer Stein", name="Dossenheim – Weißer Stein (Bergstraße)", kurz="Weißer Stein", banner="WEISSER STEIN",
        chat="Zeitstrecke Weißer Stein", speicher="hd_zs_ws_", ziele=("Dossenheim → Weißer Stein", "Weißer Stein → Dossenheim"),
        orte=("Dossenheim", "Weißer Stein"), ohne_ki=True, wege=[514539418, 666474172, 514539417, 28913288, 666474174, 665990218, 666471606,
                            603955532, 1305839946, 603955533, 37565400, 621416856, 506411989],
        tor_unten=200.0, tor_oben=157.0, verschieben=True, min_s=None, bloecke=((477, 5476), (477, 5478), (479, 5476), (479, 5478))),
    # Klingenteichstraße (K 9708) ab der Altstadt, Gaiberger Weg bis zum Abzweig am Speyererhof (s = 2785), Kohlhöferweg und
    # Chaisenweg (K 9710) bis zur Einmündung am Königstuhl (s = 4588). Ortslage endet bei s = 660 (BDLM); Start bei 785 m
    # zwischen den Kehren, Ziel 108 m vor der Einmündung Königstuhl/Königstuhlweg.
    "koenigstuhl": dict(
        titel="Königstuhl", name="Klingenteich – Kohlhof – Königstuhl (K 9708/K 9710)", kurz="Königstuhl", banner="KÖNIGSTUHL",
        chat="Zeitstrecke Königstuhl", speicher="hd_zs_ks_", ziele=("Klingenteich → Königstuhl", "Königstuhl → Klingenteich"),
        orte=("Klingenteich", "Königstuhl"), ohne_ki=True, wege=[180397581, 133616226, 179552477, 179383598, 22949378, 1317374613, 179383594, 22949395, 179383593,
                            1317374615, 179383595, 411268914, 179383596, 789683302, 795438340, 179383597, 857719257, 189059753,
                            813740898, 807153702, 179552476, 22949393, 180070491, 175444363, 258562268, 616928299, 189054367,
                            27763996, 189054366, 258562272, 258562273, 31146043],
        tor_unten=785.0, tor_oben=108.0, verschieben=True, min_s=None, bloecke=((477, 5472), (479, 5470), (479, 5472))),
}
BLOECKE = sorted({b for S in STRECKEN.values() for b in S["bloecke"]})


def ausgabe():
    """Zielordner – build/ oder ZS_AUSGABE (relativ zu AC-Heidelberg), damit Probeläufe nichts überschreiben."""
    a = os.environ.get("ZS_AUSGABE")
    if not a:
        return BUILD
    p = Path(a)
    p = p if p.is_absolute() else BUILD.parent / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def kette_l596(roads=None):
    """L 596 (unverändert seit 6.12.): -> (Wege von unten nach oben [(way, vorwärts)], xy (n,2) bergauf, z (n,), halbe
    Fahrbahnbreite je Punkt). Nur die Zweirichtungsfahrbahn (unten endet sie an der Einbahn-Gabel in Ziegelhausen)."""
    from collections import defaultdict
    from roads import load_roads, road_profile
    rs = roads or load_roads()
    L = [r for r in rs if "L 596" in r["ref"] and r["hw"] == "secondary"
         and 480500 < r["line"].centroid.x < 485500 and 5473000 < r["line"].centroid.y < 5481500]
    ends = defaultdict(list)
    for r in L:
        ends[r["nodes"][0]].append(r)
        ends[r["nodes"][-1]].append(r)
    seq, n, seen = [], OBEN, set()
    while True:
        c = [r for r in ends[n] if r["id"] not in seen]
        if not c:
            break
        r = c[0]
        seen.add(r["id"])
        fw = r["nodes"][0] == n
        if r["oneway"] in ("yes", "1", "-1"):
            break
        seq.append((r, fw))
        n = r["nodes"][-1] if fw else r["nodes"][0]
    XY, Z, W = [], [], []
    for r, fw in reversed(seq):                       # bergauf: Reihenfolge und Richtung umdrehen
        xy, z = road_profile(r)
        xy, z = np.asarray(xy, float), np.asarray(z, float)
        if fw:
            xy, z = xy[::-1], z[::-1]
        k = 1 if XY else 0
        XY.append(xy[k:]); Z.append(z[k:]); W.append(np.full(len(xy) - k, r["w"] / 2))
    return [(r, not fw) for r, fw in reversed(seq)], np.vstack(XY), np.concatenate(Z), np.concatenate(W)


def _kette_ids(rs, ids):
    """Kette aus festen Weg-IDs (unten -> oben). Fehlende Wege oder Lücken (Endknoten passen nicht) -> Fehler."""
    from roads import road_profile
    by = {r["id"]: r for r in rs}
    fehlt = [i for i in ids if i not in by]
    if fehlt:
        raise RuntimeError(f"Zeitstrecke: Wege fehlen in load_roads: {fehlt}")
    seq, n = [], None
    for k, i in enumerate(ids):
        r = by[i]
        if k == 0:
            nx = by[ids[1]]["nodes"]
            fw = r["nodes"][-1] in (nx[0], nx[-1])
        else:
            fw = r["nodes"][0] == n
            if not fw and r["nodes"][-1] != n:
                raise RuntimeError(f"Zeitstrecke: Lücke vor Weg {i} (Knoten {n} nicht an {r['nodes'][0]}/{r['nodes'][-1]})")
        n = r["nodes"][-1] if fw else r["nodes"][0]
        seq.append((r, fw))
    XY, Z, W = [], [], []
    for r, fw in seq:
        xy, z = road_profile(r)
        xy, z = np.asarray(xy, float), np.asarray(z, float)
        if not fw:
            xy, z = xy[::-1], z[::-1]
        if XY and np.linalg.norm(XY[-1][-1] - xy[0]) > 1.0:
            raise RuntimeError(f"Zeitstrecke: Achsen-Lücke {np.linalg.norm(XY[-1][-1] - xy[0]):.1f} m vor Weg {r['id']}")
        k = 1 if XY else 0
        XY.append(xy[k:]); Z.append(z[k:]); W.append(np.full(len(xy) - k, r["w"] / 2))
    return seq, np.vstack(XY), np.concatenate(Z), np.concatenate(W)


_KETTE = {}


def kette(roads=None, key="l596"):
    """-> (Wege von unten nach oben [(way, vorwärts)], xy (n,2) bergauf, z (n,), halbe Fahrbahnbreite je Punkt)."""
    if STRECKEN[key]["wege"] is None:
        return kette_l596(roads)
    if key not in _KETTE or roads is not None:
        from roads import load_roads
        _KETTE[key] = _kette_ids(roads or load_roads(), STRECKEN[key]["wege"])
    return _KETTE[key]


def wege_ohne_ki(roads=None):
    """Weg-IDs ohne KI-Verkehr: Vereinigung aller Strecken mit ohne_ki (L 596 samt Einbahn-Stücken am unteren Ende).
    Schnittstelle für ai_network.main() unverändert (Menge von Weg-IDs)."""
    from roads import load_roads
    rs = roads or load_roads()
    ids = set()
    for key, S in STRECKEN.items():
        if not S["ohne_ki"]:
            continue
        seq, xy, _, _ = kette(rs, key)
        ids |= {r["id"] for r, _ in seq}
        if key == "l596":
            unten = shapely.Point(xy[0])
            ids |= {r["id"] for r in rs if "L 596" in r["ref"] and r["hw"] == "secondary" and r["line"].distance(unten) < 200}
    return ids


def _station(xy, s, at):
    i = int(np.clip(np.searchsorted(s, at) - 1, 0, len(s) - 2))
    f = (at - s[i]) / max(s[i + 1] - s[i], 1e-9)
    p = xy[i] + (xy[i + 1] - xy[i]) * f
    j0, j1 = max(i - 2, 0), min(i + 3, len(xy) - 1)
    t = xy[j1] - xy[j0]
    return p, t / np.linalg.norm(t), i, f


_KNOTEN = {}


def knoten_stationen(rs, key):
    """Stationen (m) der Kette, an denen andere Straßen (load_roads), Feld-/Waldwege (tracks.pkl) oder die
    Rallye-Achse einmünden oder kreuzen -> sortierte Liste [(s, Art, ID)]."""
    if key in _KNOTEN:
        return _KNOTEN[key]
    import pickle
    seq, xy, _, _ = kette(rs, key)
    line = shapely.LineString(xy)
    eigen = {r["id"] for r, _ in seq}
    out = []

    def pruefe(lxy, art, i):
        lxy = np.asarray(lxy, float)[:, :2]
        if len(lxy) < 2:
            return
        lo, hi = xy.min(0) - 50, xy.max(0) + 50
        if (lxy[:, 0].max() < lo[0]) or (lxy[:, 0].min() > hi[0]) or (lxy[:, 1].max() < lo[1]) or (lxy[:, 1].min() > hi[1]):
            return
        o = shapely.LineString(lxy)
        if o.distance(line) > 4.0:
            return
        for e in (lxy[0], lxy[-1]):
            if line.distance(shapely.Point(e)) < 4.0:
                out.append((float(line.project(shapely.Point(e))), art, i))
        if o.crosses(line):
            ip = o.intersection(line)
            for g in getattr(ip, "geoms", [ip]):
                if not g.is_empty:
                    out.append((float(line.project(g.representative_point())), art, i))
    for r in rs:
        if r["id"] not in eigen:
            pruefe(r["xy"], r["hw"], r["id"])
    from config import OSM_DIR
    if (OSM_DIR / "tracks.pkl").exists():
        for t in pickle.load(open(OSM_DIR / "tracks.pkl", "rb")):
            pruefe(t["xy"], "track", t["id"])
    try:
        import rallye
        for k, d in rallye._daten().items():
            pruefe(d["axy"], "rallye", k)
    except Exception:  # noqa: BLE001 – ohne rallye.pkl keine Rallye-Achse
        pass
    _KNOTEN[key] = sorted(set((round(a, 1), b, c) for a, b, c in out))
    return _KNOTEN[key]


def _knick(xy, s, at, d=15.0):
    """Richtungsänderung (Grad) zwischen at-d und at+d."""
    a = _station(xy, s, max(at - d, 0.0))[1]
    b = _station(xy, s, min(at + d, s[-1]))[1]
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def _kp_breite(xy, s, p, t, at, hw0=KP_BREITE):
    """Halbe Breite eines Kontrollpunkts: höchstens hw0, aber nicht bis an einen anderen Teil der eigenen Strecke
    (Kehren) – sonst zählte die Linie dort ein zweites Mal."""
    nr = np.array([-t[1], t[0]])
    q = shapely.LineString([p - nr * hw0, p + nr * hw0])
    m = np.abs(s - at) > 40.0
    best = hw0
    for k in np.flatnonzero(m[:-1] & m[1:]):
        seg = shapely.LineString(xy[k:k + 2])
        if seg.distance(q) < 1e-6:
            best = min(best, float(shapely.Point(p).distance(seg.intersection(q))) - 1.0)
    return best


def tore(roads=None, key="l596"):
    """-> dict(laenge, tore=[unten, oben], kp=[…], xy, s, z) – je Tor: p (UTM), t (bergauf), z, hw (halbe
    Fahrbahnbreite), s; Kontrollpunkte zusätzlich kp_hw (halbe Breite der Zähllinie)."""
    S = STRECKEN[key]
    _, xy, z, w = kette(roads, key)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]

    def tor(at):
        p, t, i, f = _station(xy, s, at)
        return dict(p=p, t=t, z=float(z[i] + (z[i + 1] - z[i]) * f), hw=float(w[i]), s=float(at))
    a, b = S["tor_unten"], s[-1] - S["tor_oben"]
    n = int(round((b - a) / KP_ABSTAND))
    st = [a + (b - a) * i / n for i in range(1, n)]
    if S["verschieben"]:                                   # nicht in Einmündungen/Kehren
        from roads import load_roads
        kn = np.array([q[0] for q in knoten_stationen(roads or load_roads(), key)] or [-1e9])
        neu = []
        for at in st:
            for d in sorted(np.arange(-60.0, 61.0, 5.0), key=abs):
                c = at + d
                if np.abs(kn - c).min() >= 30.0 and _knick(xy, s, c) <= 30.0:
                    neu.append(c)
                    break
            else:
                neu.append(at)
                print(f"  {key}: Kontrollpunkt bei s={at:.0f} ohne freie Lage (±60 m)")
        st = neu
    kp = [tor(c) for c in st]
    for g in kp:
        g["kp_hw"] = KP_BREITE if not S["verschieben"] else _kp_breite(xy, s, g["p"], g["t"], g["s"])
    return dict(laenge=b - a, tore=[tor(a), tor(b)], kp=kp, xy=xy, s=s, z=z, w=w)


def _zeile(g, hw, s0):
    x, zz = g["p"][0] - ORIGIN_E, -(g["p"][1] - ORIGIN_N)
    return "{ x = %.2f, y = %.2f, z = %.2f, tx = %.4f, tz = %.4f, hw = %.1f, s = %.0f }" % (
        x, g["z"] - 100.0, zz, g["t"][0], -g["t"][1], hw, g["s"] - s0)


def _lua(d):
    """L-596-Datenblock im alten Format."""
    rows = ["local LAENGE = %.0f" % d["laenge"],
            "local UNTEN = " + _zeile(d["tore"][0], d["tore"][0]["hw"] + 4.0, d["tore"][0]["s"]),
            "local OBEN = " + _zeile(d["tore"][1], d["tore"][1]["hw"] + 4.0, d["tore"][0]["s"]),
            "local KP = {"] + ["  " + _zeile(g, KP_BREITE, d["tore"][0]["s"]) + "," for g in d["kp"]] + ["}"]
    return "\n".join(rows)


def startpunkte(d, abstand=60.0):
    """Versetzpunkte 60 m vor der Linie in Fahrtrichtung, rechte Fahrbahnhälfte -> [(p UTM, Höhe NHN,
    Richtung UTM) bergauf, (…) bergab]. Höhe = gebaute Fahrbahn (teleports.surface_height) + 0,5 m, sonst Profil + 0,5."""
    import teleports
    out = []
    for g, vz in ((d["tore"][0], -1.0), (d["tore"][1], 1.0)):
        at = g["s"] + vz * abstand
        p, t, i, f = _station(d["xy"], d["s"], at)
        fahrt = -vz * t                                        # bergauf: +t, bergab: -t
        rechts = np.array([fahrt[1], -fahrt[0]])
        hw = float(d["w"][i])
        q = p + rechts * hw / 2
        z0 = float(d["z"][i] + (d["z"][i + 1] - d["z"][i]) * f)
        h = teleports.surface_height(q, z0)
        out.append((q, (z0 if h is None else h) + 0.5, fahrt, h is not None))
    return out


def _lua_text(name, wert):
    return "'" + str(wert).replace("\\", "\\\\").replace("'", "\\'") + "'"


def lua_strecke(key, S, d, start, kp_hw=None):
    """Ein Eintrag der Lua-Tabelle STRECKEN (auch für rallye.py)."""
    s0 = d["tore"][0]["s"]
    q = lambda v: _lua_text("", v)  # noqa: E731
    rows = ["  { key = %s, name = %s, kurz = %s, chat = %s, speicher = %s, laenge = %.0f," % (
                q(key), q(S["name"]), q(S["kurz"]), q(S["chat"]), q(S["speicher"]), d["laenge"]),
            "    ziele = { %s, %s }," % (q(S["ziele"][0]), q(S["ziele"][1])),
            "    unten = " + _zeile(d["tore"][0], d["tore"][0]["hw"] + 4.0, s0) + ",",
            "    oben = " + _zeile(d["tore"][1], d["tore"][1]["hw"] + 4.0, s0) + ",",
            "    kp = {"]
    rows += ["      " + _zeile(g, g.get("kp_hw", KP_BREITE) if kp_hw is None else kp_hw, s0) + "," for g in d["kp"]]
    rows.append("    },")
    if start:
        def sp(p, h, fahrt):
            return "{ %.2f, %.2f, %.2f, %.4f, %.4f }" % (p[0] - ORIGIN_E, h - 100.0, -(p[1] - ORIGIN_N), fahrt[0], -fahrt[1])
        rows.append("    start = { %s, %s } }," % (sp(*start[0][:3]), sp(*start[1][:3])))
    else:
        rows.append("    start = nil },")
    return rows


def lua_skript(kopf, ereignis, fenster, menue, info, eintraege):
    """Server-Skript aus der Vorlage: Kopfzeilen + Datenblock (EREIGNIS, FENSTER, MENUE, INFO, STRECKEN)."""
    vor = (HERE / "zeitstrecke_vorlage.lua").read_text(encoding="utf-8")
    assert vor.count("--@DATEN@") == 1
    q = lambda v: _lua_text("", v)  # noqa: E731
    daten = "\n".join([f"local EREIGNIS = {q(ereignis)}", f"local FENSTER = {q(fenster)}", f"local MENUE = {q(menue)}",
                       f"local INFO = {q(info)}", "local STRECKEN = {"] + eintraege + ["}"])
    return kopf + vor.replace("--@DATEN@", daten)


# ---------------------------------------------------------------- Sichtbare Tore
BOGEN_LICHTE = 5.0           # m: Unterkante Banner/Traverse über dem höchsten Fahrbahnpunkt (Vorgabe ≥ 4,8 m)
BOGEN_ABSTAND = (1.0, 1.5, 2.0, 2.5, 3.0)   # m: Stütze neben dem Fahrbahnrand (erste konfliktfreie Lage)
BOGEN_STUETZE = 0.25         # m Kantenlänge der Stützen
BANNER_H = 1.2               # m
KP_ABSTAND_RAND = (1.3, 1.5, 1.2)            # m: Kontrollpunkt-Tafel neben dem Fahrbahnrand (Vorgabe 1,2–1,5 m)
KP_TAFEL = (0.36, 0.5, 1.15)  # Breite, Höhe, Unterkante über Fahrbahn (m)


def _linie(k, g, pre, gi):
    """Flaggenstreifen auf der Fahrbahn: 0,5-m-Felder quer, Höhe von der gebauten Fahrbahn + 2 cm."""
    import teleports
    from build import to_ac
    nr = np.array([-g["t"][1], g["t"][0]])
    hw = g["hw"] - 0.15
    q = np.linspace(-hw, hw, int(np.ceil(2 * hw / 0.5)) + 1)
    P, UV, I = [], [], []
    for a in (-LINIE_T / 2, LINIE_T / 2):
        for j, o in enumerate(q):
            p = g["p"] + nr * o + g["t"] * a
            h = teleports.surface_height(p, g["z"])
            P.append((p[0], p[1], (g["z"] if h is None else h) + 0.02))
            UV.append((j / 16.0, 0.0 if a < 0 else 2 / 16.0))
    m = len(q)
    for j in range(m - 1):
        I += [(j, j + 1, m + j + 1), (j, m + j + 1, m + j)]
    P = np.array(P)
    I = np.array(I)
    k.add_mesh(f"{pre}_linie_{gi}", to_ac(P[:, 0], P[:, 1], P[:, 2]), np.vstack([I, I[:, ::-1]]), f"{pre}_flagge", uv=np.array(UV, np.float32),
               normals=np.tile(np.float32([0, 1, 0]), (len(P), 1)), cast_shadows=False, lod_out=400.0)
    return 4 * (m - 1)


def _flagge(n=8):
    from PIL import Image
    a = np.zeros((n * 32, n * 32, 3), np.uint8)
    for i in range(n):
        for j in range(n):
            a[i * 32:(i + 1) * 32, j * 32:(j + 1) * 32] = 235 if (i + j) % 2 else 22
    return Image.fromarray(a)


def _tafel(titel="ZEITSTRECKE"):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (512, 256), (245, 245, 240))
    dr = ImageDraw.Draw(im)
    for i in range(16):                                   # Flaggenrand oben und unten
        for j in range(2):
            if (i + j) % 2:
                dr.rectangle([i * 32, j * 24, i * 32 + 31, j * 24 + 23], fill=(20, 20, 22))
                dr.rectangle([i * 32, 208 + j * 24, i * 32 + 31, 231 + j * 24], fill=(20, 20, 22))
    try:
        f1, f2 = ImageFont.truetype("arialbd.ttf", 74), ImageFont.truetype("arialbd.ttf", 40)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    dr.text((256, 100), titel, font=f1, anchor="mm", fill=(20, 20, 22))
    dr.text((256, 168), "START / ZIEL", font=f2, anchor="mm", fill=(170, 20, 20))
    return im


def materialien(k, pre="zs", titel="ZEITSTRECKE"):
    """Texturen/Materialien der alten Tafel-Tore."""
    from dds import dds_bc1
    k.add_texture(f"{pre}_flagge.dds", dds_bc1(_flagge()))
    k.add_texture(f"{pre}_tafel.dds", dds_bc1(_tafel(titel)))
    k.add_texture(f"{pre}_pfosten.dds", __import__("textures").flat_dds((70, 72, 76)))
    pr = {"ksAmbient": 0.35, "ksDiffuse": 0.35, "ksSpecular": 0.05, "ksSpecularEXP": 12.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}
    for m in ("flagge", "tafel", "pfosten"):
        k.add_material(f"{pre}_{m}", "ksPerPixel", pr, {"txDiffuse": f"{pre}_{m}.dds"})


def tor_meshes(k, tore_liste, pre="zs", nr0=0):
    """Flaggenstreifen + je zwei Pfosten mit Tafel je Tor
    ."""
    for gi, g in enumerate(tore_liste, nr0):
        nr = np.array([-g["t"][1], g["t"][0]])
        _linie(k, g, pre, gi)
        from build import to_ac
        # --- je Seite ein Pfosten mit Tafel (1,6 × 0,8 m, Unterkante 1,6 m), von beiden Richtungen lesbar
        for si, side in enumerate((-1.0, 1.0)):
            c = g["p"] + nr * side * (g["hw"] + 1.4)
            from geo import sample
            z0 = float(np.asarray(sample(np.array([c[0]]), np.array([c[1]])))[0])
            z0 = min(z0, g["z"]) - 0.3
            r = 0.05
            V, T = [], []
            for a in range(8):
                w = 2 * np.pi * a / 8
                for zz in (z0, g["z"] + 2.45):
                    V.append((c[0] + r * np.cos(w), c[1] + r * np.sin(w), zz))
            for a in range(8):
                b = (a + 1) % 8
                T += [(2 * a, 2 * b, 2 * b + 1), (2 * a, 2 * b + 1, 2 * a + 1)]
            V = np.array(V)
            k.add_mesh(f"{pre}_pfosten_{gi}_{si}", to_ac(V[:, 0], V[:, 1], V[:, 2]), T, f"{pre}_pfosten", lod_out=300.0)
            for fi, face in enumerate((1.0, -1.0)):                 # Vorder- und Rückseite, je richtig herum lesbar
                o = g["t"] * face * 0.06
                l, rr = c - nr * face * 0.8 + o, c + nr * face * 0.8 + o
                V = np.array([(l[0], l[1], g["z"] + 1.6), (rr[0], rr[1], g["z"] + 1.6), (rr[0], rr[1], g["z"] + 2.4), (l[0], l[1], g["z"] + 2.4)])
                # von vorn gesehen (Blick gegen face·t) liegt -nr·face links
                uv = np.float32([[0, 1], [1, 1], [1, 0], [0, 0]])
                A = to_ac(V[:, 0], V[:, 1], V[:, 2])
                nn = np.tile(np.float32([g["t"][0] * face, 0.0, -g["t"][1] * face]), (4, 1))
                k.add_mesh(f"{pre}_tafel_{gi}_{si}_{fi}", A, np.array([(0, 1, 2), (0, 2, 3), (0, 2, 1), (0, 3, 2)]), f"{pre}_tafel", uv=uv, normals=nn,
                           cast_shadows=False, lod_out=300.0)


def _banner(titel):
    """Banner 2048 × 256 (8 : 1): Flaggenrand oben/unten, Streckenname, „START / ZIEL“. Nur neutraler Text."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (2048, 256), (245, 245, 240))
    dr = ImageDraw.Draw(im)
    for i in range(64):
        for j in range(2):
            if (i + j) % 2:
                dr.rectangle([i * 32, j * 16, i * 32 + 31, j * 16 + 15], fill=(20, 20, 22))
                dr.rectangle([i * 32, 224 + j * 16, i * 32 + 31, 239 + j * 16], fill=(20, 20, 22))
    try:
        f1, f2 = ImageFont.truetype("arialbd.ttf", 104), ImageFont.truetype("arialbd.ttf", 104)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    breite = dr.textlength(titel, font=f1)
    if breite > 1250:                                     # lange Namen kleiner
        f1 = ImageFont.truetype("arialbd.ttf", int(104 * 1250 / breite)) if hasattr(f1, "path") else f1
    dr.text((700, 130), titel, font=f1, anchor="mm", fill=(20, 20, 22))
    dr.line([(1440, 56), (1440, 200)], fill=(20, 20, 22), width=6)
    dr.text((1740, 130), "START / ZIEL", font=ImageFont.truetype("arialbd.ttf", 80) if hasattr(f2, "path") else f2,
            anchor="mm", fill=(170, 20, 20))
    return im


def _kp_atlas(n=32):
    """Nummerntafeln 1…n (8 × 4 Felder à 128 px) + ein graues Feld (Index n) für die Pfosten."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (1024, 512), (70, 72, 76))
    dr = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("arialbd.ttf", 64)
    except OSError:
        f = ImageFont.load_default()
    for i in range(n - 1):
        x0, y0 = (i % 8) * 128, (i // 8) * 128
        dr.rectangle([x0 + 4, y0 + 4, x0 + 123, y0 + 123], fill=(245, 245, 240))
        for c in range(4):                                # schmaler Flaggenrand oben
            dr.rectangle([x0 + 4 + c * 30, y0 + 4 + (c % 2) * 0, x0 + 4 + c * 30 + 14, y0 + 18], fill=(20, 20, 22))
            dr.rectangle([x0 + 19 + c * 30, y0 + 18, x0 + 19 + c * 30 + 14, y0 + 32], fill=(20, 20, 22))
        dr.text((x0 + 64, y0 + 80), str(i + 1), font=f, anchor="mm", fill=(20, 20, 22))
    return im


def _atlas_uv(i):
    """UV-Rechteck (u0, v0, u1, v1) von Feld i; Feld 31 = grau (Pfosten)."""
    x0, y0 = (i % 8) * 128, (i // 8) * 128
    return (x0 + 6) / 1024, (y0 + 6) / 512, (x0 + 122) / 1024, (y0 + 122) / 512


def materialien_bogen(k, banner):
    """Texturen/Materialien der Bögen und Kontrollpunkte; banner = {key: Text}."""
    from dds import dds_bc1
    import textures
    pr = {"ksAmbient": 0.35, "ksDiffuse": 0.35, "ksSpecular": 0.05, "ksSpecularEXP": 12.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}
    k.add_texture("zs_flagge.dds", dds_bc1(_flagge()))
    k.add_texture("zs_pfosten.dds", textures.flat_dds((70, 72, 76)))
    k.add_texture("zs_kp.dds", dds_bc1(_kp_atlas()))
    for m in ("flagge", "pfosten", "kp"):
        k.add_material(f"zs_{m}", "ksPerPixel", pr, {"txDiffuse": f"zs_{m}.dds"})
    for key, text in banner.items():
        k.add_texture(f"zs_banner_{key}.dds", dds_bc1(_banner(text)))
        k.add_material(f"zs_banner_{key}", "ksPerPixel", pr, {"txDiffuse": f"zs_banner_{key}.dds"})


class Pruefung:
    """Standortprüfung für Stützen/Tafeln: nicht in einer Fahrbahn (alle Straßen aus load_roads, halbe
    Breite + 0,5 m), nicht in einem LoD2-Gebäude (konvexe Hülle der Wände), nicht auf befestigten Flächen des Weißen
    Steins (weisser_stein.paved) und nicht im Rallye-Streifen."""

    def __init__(self, rs, gebiete):
        import lod2
        self.rs = rs
        self.lines = [r["line"] for r in rs]
        self.tree = shapely.STRtree(self.lines)
        self.haeuser, self.kacheln = [], set()
        for xy in gebiete:
            for p in np.asarray(shapely.LineString(xy).buffer(60).exterior.coords):
                self.kacheln.add((int(p[0] // 1000), int(p[1] // 1000)))
            for p in xy[::25]:
                self.kacheln.add((int(p[0] // 1000), int(p[1] // 1000)))
        for ke, kn in sorted(self.kacheln):
            b = lod2.parse(ke, kn)
            if not len(b["centers"]):
                continue
            W, bid = b["walls"], b["wall_bid"]
            for g in np.unique(bid):
                self.haeuser.append(shapely.MultiPoint(W[bid == g][:, :, :2].reshape(-1, 2)).convex_hull)
        self.htree = shapely.STRtree(self.haeuser) if self.haeuser else None
        flaechen = []
        try:
            import weisser_stein
            pv = weisser_stein.paved()
            if not pv.is_empty:
                flaechen.append(("Parkplatz Weißer Stein", pv))
        except Exception:  # noqa: BLE001
            pass
        try:
            import rallye
            for kk, d in rallye._daten().items():
                flaechen.append((f"Rallye {kk}", shapely.LineString(d["axy"]).buffer(rallye.W / 2 + 0.5)))
        except Exception:  # noqa: BLE001
            pass
        self.flaechen = flaechen

    def konflikt(self, p, r=0.2):
        """-> None oder Grund (Text)."""
        pt = shapely.Point(p)
        for i in self.tree.query(pt.buffer(30.0)):
            o = self.rs[i]
            if o["line"].distance(pt) < o["w"] / 2 + 0.5 + r:
                return f"Fahrbahn {o['hw']} {o['name'] or o['id']}"
        if self.htree is not None:
            for i in self.htree.query(pt.buffer(r + 0.3)):
                if self.haeuser[i].distance(pt) < r + 0.3:
                    return "Gebäude (LoD2)"
        for nm, g in self.flaechen:
            if g.distance(pt) < r:
                return nm
        return None


class _Netz:
    """Sammelt Dreiecke mit gewünschter Außenrichtung (UTM-xy) und richtet die Wicklung danach aus: sichtbar ist in AC
    die Seite, zu der cross(b−a, c−a) in AC-Koordinaten zeigt (wie roads.ribbon / kn5.vertex_normals)."""

    def __init__(self):
        self.V, self.T, self.UV, self.N = [], [], [], []

    def quad(self, P, uv, aussen):
        n0 = len(self.V)
        self.V += [tuple(p) for p in P]
        self.UV += list(uv)
        self.T += [(n0, n0 + 1, n0 + 2), (n0, n0 + 2, n0 + 3)]
        self.N += [aussen, aussen]

    def box(self, c, a, b, z0, z1, u=(0.0, 0.0, 1.0, 1.0)):
        """Quader-Mantel (ohne Deckel) um c (UTM); a, b = halbe Kantenvektoren."""
        E = [c + a + b, c - a + b, c - a - b, c + a - b]
        for j in range(4):
            p, q = E[j], E[(j + 1) % 4]
            m = (p + q) / 2 - c
            self.quad([(p[0], p[1], z0), (q[0], q[1], z0), (q[0], q[1], z1), (p[0], p[1], z1)],
                      [(u[0], u[3]), (u[2], u[3]), (u[2], u[1]), (u[0], u[1])], m)

    def fertig(self):
        from build import to_ac
        V = np.array(self.V, float)
        A = to_ac(V[:, 0], V[:, 1], V[:, 2])
        T = np.array(self.T)
        fn = np.cross(A[T[:, 1]] - A[T[:, 0]], A[T[:, 2]] - A[T[:, 0]])
        ziel = np.array([(n[0], 0.0, -n[1]) for n in self.N])
        flip = (fn * ziel).sum(1) < 0
        T[flip] = T[flip][:, ::-1]
        return A, T, np.float32(self.UV)


def _boden(p, zref):
    from geo import sample
    z0 = float(np.asarray(sample(np.array([p[0]]), np.array([p[1]])))[0])
    return min(z0, zref) - 0.3


def bogen(k, key, g, gi, pruef, bericht):
    """Bogen über die Fahrbahn an einem Start-/Zieltor: zwei Stützen, Traverse, Banner (beidseitig lesbar).
    Konflikt einer Stütze -> nächste Lage weiter außen; geht keine, entfällt sie (Traverse kragt dann vom anderen Ende aus)."""
    import teleports
    nr = np.array([-g["t"][1], g["t"][0]])
    t = g["t"]
    # höchster Fahrbahnpunkt unter dem Bogen (gebaute Fahrbahn; sonst Profilhöhe)
    hs = [teleports.surface_height(g["p"] + nr * o, g["z"]) for o in np.linspace(-g["hw"], g["hw"], 9)]
    ok = [h for h in hs if h is not None]
    hmax = max(ok) if ok else g["z"]
    unten = hmax + BOGEN_LICHTE                            # Unterkante Banner = tiefster Punkt über der Fahrbahn
    oben = unten + BANNER_H
    seiten = {}
    for side in (-1.0, 1.0):
        for ab in BOGEN_ABSTAND:
            c = g["p"] + nr * side * (g["hw"] + ab + BOGEN_STUETZE / 2)
            grund = pruef.konflikt(c, BOGEN_STUETZE * 0.75)
            if grund is None:
                seiten[side] = (c, ab)
                break
        else:
            bericht.append(f"{key} Tor {gi}: Stütze {'links' if side < 0 else 'rechts'} entfällt ({grund})")
    if not seiten:
        bericht.append(f"{key} Tor {gi}: kein Bogen (beide Stützen im Konflikt)")
        return dict(tris=0, lichte=None, hmax=hmax, seiten=0, ohne_flaeche=len(hs) - len(ok))
    M = _Netz()
    a, b = t * BOGEN_STUETZE / 2, nr * BOGEN_STUETZE / 2
    for side, (c, ab) in seiten.items():
        M.box(c, a, b, _boden(c, g["z"]), oben + 0.25)
    # Traverse: Kastenträger über die ganze Spannweite (bei nur einer Stütze bis über den fernen Fahrbahnrand)
    l = seiten.get(-1.0, (g["p"] - nr * (g["hw"] + 0.3), 0))[0]
    r = seiten.get(1.0, (g["p"] + nr * (g["hw"] + 0.3), 0))[0]
    mitte, halb = (l + r) / 2, np.linalg.norm(r - l) / 2 + BOGEN_STUETZE / 2
    M.box(mitte, nr * halb, t * 0.12, oben, oben + 0.25)
    A, T, UV = M.fertig()
    k.add_mesh(f"zs_bogen_{key}_{gi}", A, T, "zs_pfosten", uv=UV, lod_out=900.0)
    n_tris = len(T)
    # Banner zwischen den Stützen (innen), Vorder- und Rückseite je richtig herum lesbar:
    # Blick gegen face·t -> rechts liegt +nr·face, Textanfang (u = 0) also auf der Seite −nr·face
    bl, br = l + nr * BOGEN_STUETZE / 2, r - nr * BOGEN_STUETZE / 2
    B = _Netz()
    for face in (1.0, -1.0):
        o = t * face * 0.03
        a_, b_ = (bl, br) if face > 0 else (br, bl)
        B.quad([(a_[0] + o[0], a_[1] + o[1], unten), (b_[0] + o[0], b_[1] + o[1], unten),
                (b_[0] + o[0], b_[1] + o[1], oben), (a_[0] + o[0], a_[1] + o[1], oben)],
               [(0, 1), (1, 1), (1, 0), (0, 0)], t * face)
    A, T, UV = B.fertig()
    nn = np.repeat(np.float32([[t[0], 0.0, -t[1]], [-t[0], 0.0, t[1]]]), 4, axis=0)
    k.add_mesh(f"zs_banner_{key}_{gi}", A, T, f"zs_banner_{key}", uv=UV, normals=nn, cast_shadows=False, lod_out=900.0)
    n_tris += len(T)
    return dict(tris=n_tris, lichte=unten - hmax, hmax=hmax, seiten=len(seiten), abstand=[ab for _, ab in seiten.values()],
                ohne_flaeche=len(hs) - len(ok), unten=unten)


def kp_marken(k, key, g, nr_kp, pruef, bericht):
    """Kontrollpunkt: je Seite ein schmaler Pfosten mit Nummerntafel (beidseitig), 1,2–1,5 m neben dem Fahrbahnrand."""
    nr = np.array([-g["t"][1], g["t"][0]])
    t = g["t"]
    bw, bh, bu = KP_TAFEL
    M = _Netz()
    for side in (-1.0, 1.0):
        for ab in KP_ABSTAND_RAND:
            c = g["p"] + nr * side * (g["hw"] + ab)
            grund = pruef.konflikt(c, bw / 2)
            if grund is None:
                break
        else:
            bericht.append(f"{key} KP {nr_kp}: Tafel {'links' if side < 0 else 'rechts'} entfällt ({grund})")
            continue
        M.box(c, t * 0.03, nr * 0.03, _boden(c, g["z"]), g["z"] + bu + bh + 0.05, _atlas_uv(31))
        u0, v0, u1, v1 = _atlas_uv(nr_kp - 1)
        for face in (1.0, -1.0):                                   # Tafel quer zur Fahrbahn, beidseitig lesbar
            o = t * face * 0.035
            ll, rr = c - nr * face * bw / 2 + o, c + nr * face * bw / 2 + o
            M.quad([(ll[0], ll[1], g["z"] + bu), (rr[0], rr[1], g["z"] + bu), (rr[0], rr[1], g["z"] + bu + bh), (ll[0], ll[1], g["z"] + bu + bh)],
                   [(u0, v1), (u1, v1), (u1, v0), (u0, v0)], t * face)
    if not M.V:
        return 0
    A, T, UV = M.fertig()
    k.add_mesh(f"zs_kp_{key}_{nr_kp}", A, T, "zs_kp", uv=UV, cast_shadows=False, lod_out=250.0)
    return len(T)


def bloecke_von(d):
    """2-km-Blöcke (E ungerade, N gerade wie teleports.surface_height/rallye.bloecke) zwischen den Toren ±100 m."""
    m = (d["s"] >= d["tore"][0]["s"] - 100) & (d["s"] <= d["tore"][1]["s"] + 100)
    out = set()
    for x, y in d["xy"][m]:
        ke, kn = int(x // 1000), int(y // 1000)
        out.add((ke if ke % 2 else ke - 1, kn - (kn % 2)))
    return sorted(out)


def _laengsneigung(d, schritt=10.0):
    """Größte Längsneigung (%) zwischen den Toren über 10-m-Abschnitte (Profilhöhe der Kette)."""
    st = np.arange(d["tore"][0]["s"], d["tore"][1]["s"], schritt)
    zz = np.interp(st, d["s"], d["z"])
    g = np.diff(zz) / schritt * 100
    i = int(np.abs(g).argmax())
    return float(g[i]), float(st[i])


def _km(m):
    return f"{m / 1000:.1f}".replace(".", ",")


def strecken_json(daten):
    """build/zeitstrecken.json fürs Dashboard: Straßen-Zeitstrecken + Rallye-Strecken (rallye.tore)."""
    def ac(p):
        return {"x": round(float(p[0] - ORIGIN_E), 2), "z": round(float(-(p[1] - ORIGIN_N)), 2)}
    out = []
    for key, d in daten.items():
        S = STRECKEN[key]
        L = int(round(d["laenge"]))
        hm = int(round(abs(d["tore"][1]["z"] - d["tore"][0]["z"]) / 10.0) * 10)
        out.append(dict(key=key, titel=S["titel"], chat=S["chat"], art="strasse", laenge_m=L,
                        min_s=S["min_s"] if S["min_s"] else int(round(L / 52)), tore=[ac(g["p"]) for g in d["tore"]],
                        kurz=S["kurz"], info=f"{S['orte'][0]} – {S['orte'][1]}, {_km(L)} km, {hm} Höhenmeter",
                        unten=S["orte"][0], oben=S["orte"][1]))
    try:
        import rallye
        for rk in rallye._daten():
            d = rallye.tore(rk)
            L = int(round(d["laenge"]))
            R = rallye.STRECKEN[rk]
            un, ob = [x.strip() for x in R["ziele"][0].split("→")]
            hm = int(round(abs(d["tore"][1]["z"] - d["tore"][0]["z"]) / 10.0) * 10)
            out.append(dict(key=f"rallye_{rk}", titel=R["titel"], chat="Rallye " + R["titel"],
                            art="rallye", laenge_m=L, min_s=int(round(L / 52)), tore=[ac(g["p"]) for g in d["tore"]],
                            kurz="Rallye " + R["titel"], info=f"Waldwege {un} – {ob}, Schotter, {_km(L)} km, {hm} Höhenmeter",
                            unten=un, oben=ob))
    except Exception as ex:  # noqa: BLE001
        print(f"  zeitstrecken.json ohne Rallye ({ex})")
    return {"strecken": out}


def build():
    import json
    from kn5 import KN5
    from roads import load_roads
    rs = load_roads()
    aus = ausgabe()
    daten = {key: tore(rs, key) for key in STRECKEN}
    pruef = Pruefung(rs, [d["xy"] for d in daten.values()])
    k = KN5("zeitstrecke")
    materialien_bogen(k, {key: S["banner"] for key, S in STRECKEN.items()})
    bericht, eintraege, tris = [], [], {}
    for key, d in daten.items():
        S = STRECKEN[key]
        n = 0
        for gi, g in enumerate(d["tore"]):
            n += _linie(k, g, "zs", f"{key}_{gi}")
            info = bogen(k, key, g, gi, pruef, bericht)
            n += info["tris"]
            g["bogen"] = info
        for i, g in enumerate(d["kp"], 1):
            n += kp_marken(k, key, g, i, pruef, bericht)
        tris[key] = n
        start = startpunkte(d)
        d["start"] = start
        eintraege += lua_strecke(key, S, d, start)
    out = aus / "zeitstrecke.kn5"
    k.write(out)
    kopf = ("-- Zeitstrecken auf öffentlichen Straßen: " + ", ".join(S["name"] for S in STRECKEN.values()) + ".\n")
    lua = lua_skript(kopf, "hd_zeitstrecke_2", "hdZeitstrecke", "Zeitstrecken",
                     "Bestenliste aller Fahrer: „!zeiten“ in den Chat schreiben oder im Server-Dashboard (Reiter Zeitstrecke).", eintraege)
    (aus / "zeitstrecke.lua").write_text(lua, encoding="utf-8", newline="\n")
    (aus / "zeitstrecken.json").write_text(json.dumps(strecken_json(daten), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"Zeitstrecken -> {out} ({out.stat().st_size / 1e3:.0f} kB, {sum(tris.values())} Dreiecke), {aus / 'zeitstrecke.lua'}, {aus / 'zeitstrecken.json'}")
    for key, d in daten.items():
        S = STRECKEN[key]
        hm = d["tore"][1]["z"] - d["tore"][0]["z"]
        ng, ngs = _laengsneigung(d)
        print(f"  {key}: {d['laenge']:.0f} m, {hm:.0f} Hm, {len(d['kp'])} Kontrollpunkte, größte Längsneigung {ng:+.1f} % "
              f"(s={ngs - d['tore'][0]['s']:.0f} m ab Start), {tris[key]} Dreiecke")
        for nm, g, sp in (("unten", d["tore"][0], d["start"][0]), ("oben", d["tore"][1], d["start"][1])):
            b = g["bogen"]
            print(f"    Tor {nm}: E {g['p'][0]:.1f} N {g['p'][1]:.1f} z {g['z']:.1f} (s={g['s']:.0f}), Fahrbahn {2 * g['hw']:.1f} m, "
                  f"Bogen {b['seiten']} Stützen (Rand +{b.get('abstand')} m), Lichte {b['lichte'] if b['lichte'] is None else round(b['lichte'], 2)} m"
                  f"{'' if not b['ohne_flaeche'] else ', %d/9 Punkte ohne gebaute Fahrbahn' % b['ohne_flaeche']}; "
                  f"Start davor: E {sp[0][0]:.0f} N {sp[0][1]:.0f}{'' if sp[3] else ' (Höhe nur Profil)'}")
        print(f"    KP-Stationen ab Start: {[round(g['s'] - d['tore'][0]['s']) for g in d['kp']]}; Zählbreite ±{sorted(set(round(g.get('kp_hw', KP_BREITE), 1) for g in d['kp']))} m")
        bl = bloecke_von(d)
        if set(bl) - set(S["bloecke"]):
            print(f"    ACHTUNG: Blöcke {sorted(set(bl) - set(S['bloecke']))} fehlen in STRECKEN['{key}']['bloecke'] (make_track)")
    print(f"  ohne KI: {len(wege_ohne_ki(rs))} Wege")
    for z in bericht:
        print("  Konflikt:", z)
    if not bericht:
        print("  Konflikte: keine (alle Stützen und Tafeln gesetzt)")
    return daten


if __name__ == "__main__":
    build()
