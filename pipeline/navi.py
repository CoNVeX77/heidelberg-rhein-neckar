"""Navigation für die Strecke -> build/navi_netz.txt + build/navi.lua
Auswahl: Navi im Spiel, automatisch vom Server,
Ziele aus Ortsliste, Straßensuche, Klick auf die Karte und zu anderen Spielern.

Routing-Graph aus dem gebauten Straßennetz (roads.load_roads – dieselben Wege wie in der Karte):
  * Wege an gemeinsam genutzten OSM-Knoten geteilt -> Kanten; Linien vereinfacht (Douglas-Peucker 1,5 m)
  * Einbahn aus oneway (yes/-1), Kreisverkehre und Autobahnen in Zeichenrichtung
  * Klassen 0 Autobahn … 7 Zufahrt, +16 Anschlussstelle/Rampe, +32 Kreisverkehr; Zeitkosten über Klassen-Tempo
  * je Kante Bitmaske der Layouts (heidelberg/autobahn/komplett), in denen sie ganz in Detail-Blöcken liegt
  * Ziele = Teleport-Orte (ohne „Richtung …“-Dubletten)
  * Höhen: je Punkt die Fahrbahnhöhe aus dem Kartenbau (road_profile bzw.
    bridges.profile) -> das Navi unterscheidet Brücke und Straße darunter
  * Abbiegeverbote: OSM-Relationen type=restriction (no_*/only_*, via = Knoten) -> verbotene Kantenpaare
Koordinaten im AC-System (x = E − ORIGIN_E, y = NHN − 100, z = −(N − ORIGIN_N)) in Dezimetern.

navi.lua läuft als Server-Skript (nach <Server>/wwwroot kopieren, Netz per web.get von /static/navi_netz.txt) und offline als
Streckenskript (make_track -> extension/, Netz per io.load); online beendet sich die Streckenfassung selbst.

    python navi.py           -> build/navi_netz.txt, build/navi.lua, App-Fenster, Fahrzeugdisplay-App
    python navi.py skripte   -> nur die Skripte aus navi_vorlage.lua (Netz bleibt)
Daten © OpenStreetMap-Mitwirkende (ODbL).
"""
import collections
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import shapely

from config import BUILD, ORIGIN_E, ORIGIN_N, OSM_DIR

NETZ = BUILD / "navi_netz.txt"
SKRIPT = BUILD / "navi.lua"
VORLAGE = BUILD.parent / "pipeline" / "navi_vorlage.lua"
KLASSE = {"motorway": 0, "trunk": 1, "primary": 2, "secondary": 3, "tertiary": 4, "unclassified": 5, "residential": 5,
          "road": 5, "living_street": 6, "service": 7}
LAYOUTS = ("heidelberg", "autobahn", "komplett")
APP = BUILD / "navi_app" / "heidelberg_navi"          # make_track installiert nach apps/lua (wie heidelberg_teleport)
MANIFEST = """[ABOUT]
NAME = Heidelberg Navi
AUTHOR = heidelberg-rhein-neckar
VERSION = 1.0
DESCRIPTION = Navigation für die Strecke Heidelberg – Rhein-Neckar (offline und online; online zusätzlich Server-Navi im Chat-Menü)

[CORE]
LAZY = NONE

[WINDOW_...]
ID = main
NAME = Heidelberg Navi
ICON = icon.png
FUNCTION_MAIN = windowMain
SIZE = 360, 420
FLAGS = NO_SCROLL_WITH_MOUSE, NO_SCROLLBAR

[WINDOW_...]
ID = ziel
NAME = Navi – Ziel wählen
ICON = icon.png
FUNCTION_MAIN = windowZiel
SIZE = 620, 640
"""


# Fahrzeugdisplay
# App für CSP-Android-Auto, make_track installiert nach extension/lua/cars/android_auto/apps
APP_AA = BUILD / "navi_aa" / "heidelberg_navi"
MANIFEST_AA = """[ABOUT]
NAME = Heidelberg Navi
AUTHOR = heidelberg-rhein-neckar
VERSION = 1.0
DESCRIPTION = Navigation für die Strecke Heidelberg – Rhein-Neckar

[STATUS]
BASE_PRIORITY = 0
"""
AA_DATEIEN = {
    "condition.lua": "-- nur auf der Heidelberg-Strecke anbieten\nreturn require('apps/heidelberg_navi/navi').aktiv\n",
    "service.lua": "local navi = require('apps/heidelberg_navi/navi')\nreturn function (dt) navi.service(dt) end\n",
    "app.lua": "local navi = require('apps/heidelberg_navi/navi')\nreturn function (dt) navi.app(dt) end\n",
    "status.lua": "local navi = require('apps/heidelberg_navi/navi')\nreturn function (dt) return navi.status(dt) end\n",
}


def _icon_aa(p):
    """Rundes Symbol wie die übrigen Android-Auto-Apps: blauer Kreis, weißer Pfeil."""
    from PIL import Image, ImageDraw
    n = 256
    ic = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(ic)
    d.ellipse((4, 4, n - 4, n - 4), fill=(52, 130, 245, 255))
    d.polygon([(128, 52), (192, 196), (128, 160), (64, 196)], fill=(255, 255, 255, 255))
    ic.save(p)


def _icon(p):
    from PIL import Image, ImageDraw
    ic = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(ic)
    d.polygon([(32, 6), (54, 56), (32, 44), (10, 56)], fill=(255, 255, 255, 255))
    ic.save(p)



VERBOTE_PKL = OSM_DIR / "abbiegeverbote.pkl"
BASE_H = 100.0                                          # wie build.BASE_H (AC-y = NHN − 100)


def abbiegeverbote():
    """OSM-Abbiegebeschränkungen -> Liste (art, from_way, via_node, to_way); art 'no' oder 'only'. Zwischenspeicher."""
    import pickle
    alle = [OSM_DIR / "karlsruhe-regbez.osm.pbf", BUILD / "bonfeld" / "stuttgart-regbez.osm.pbf"]
    pbfs = [p for p in alle if p.exists()]
    stand = [(p.name, p.stat().st_mtime, p.stat().st_size) for p in pbfs]
    # Isolierte Exporte haben einen leeren eigenen Speicher, der Bestand in data/osm kennt auch fehlende Auszüge
    for f in dict.fromkeys((VERBOTE_PKL, OSM_DIR / "abbiegeverbote.pkl")):
        if f.exists():
            d = pickle.loads(f.read_bytes())
            if {p.name for p in alle} == {x[0] for x in d["stand"]} and set(stand) <= set(map(tuple, d["stand"])):
                return d["liste"]
    if len(pbfs) != len(alle):
        raise FileNotFoundError(f"Abbiegeverbote: es fehlt {[str(p) for p in alle if p not in pbfs]}")

    import osmium
    class H(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.out = set()

        def relation(self, r):
            if r.tags.get("type") != "restriction":
                return
            v = r.tags.get("restriction") or r.tags.get("restriction:motorcar") or ""
            if not v.startswith(("no_", "only_")) or v in ("no_entry", "no_exit"):
                return
            if any(x in (r.tags.get("except") or "") for x in ("motorcar", "motor_vehicle")):
                return
            fr = [m.ref for m in r.members if m.type == "w" and m.role == "from"]
            to = [m.ref for m in r.members if m.type == "w" and m.role == "to"]
            via = [m.ref for m in r.members if m.type == "n" and m.role == "via"]
            if len(fr) == 1 and len(to) == 1 and len(via) == 1:   # via als Weg: nicht unterstützt
                self.out.add(("no" if v.startswith("no_") else "only", fr[0], via[0], to[0]))

    h = H()
    for p in pbfs:
        h.apply_file(str(p))
    liste = sorted(h.out)
    VERBOTE_PKL.write_bytes(pickle.dumps({"stand": stand, "liste": liste}))
    return liste


def _klasse(r):
    hw = r["hw"]
    link = hw.endswith("_link")
    k = KLASSE.get(hw.replace("_link", ""), 5) + (16 if link else 0)
    if r.get("junction") in ("roundabout", "circular"):
        k += 32
    return k


def _richtung(r):
    ow = str(r.get("oneway") or "no")
    if ow == "-1":
        return -1
    if ow in ("yes", "true", "1"):
        return 1
    if ow == "no" and r["hw"] not in ("motorway",):
        return 1 if r.get("junction") in ("roundabout", "circular") else 0
    return 1 if r["hw"] in ("motorway", "motorway_link") or r.get("junction") in ("roundabout", "circular") else 0


def _ziele():
    """Teleport-Orte aus der erzeugten Teleport-App (Name, x, z in AC-Koordinaten)."""
    from teleports import AC_ROOT
    src = (AC_ROOT / "apps" / "lua" / "heidelberg_teleport" / "heidelberg_teleport.lua").read_text(encoding="utf-8")
    out, seen = [], set()
    for m in re.finditer(r"\{ '((?:[^'\\]|\\.)*)', vec3\(([-\d.]+), ([-\d.]+), ([-\d.]+)\)", src):
        name = re.sub(r"\s*\(Richtung [^)]*\)$", "", m.group(1)).replace("\\'", "'")
        if name.startswith("Start:") or name in seen:
            continue
        seen.add(name)
        out.append((name, float(m.group(2)), float(m.group(4)), float(m.group(3))))
    return out


NS_ANSCHLUSS = 18220810                      # OSM-Knoten am Nordende der L 535, dort beginnt die Tunnelzufahrt


def nordschleife_dazu(knoten, kn_xy, kanten, kn, name_id):
    """Nordschleife: Zufahrt durch den Tunnel in beide Richtungen, Runde als Einbahn, je Abschnitt eine
    Kante mit dem Streckennamen. Liegt nicht in den OSM-Straßen, nur im Layout komplett."""
    import nordschleife
    d = nordschleife.linien()
    if d is None:
        return
    if NS_ANSCHLUSS not in knoten:
        print("Navi: Anschluss der Nordschleife (L 535) nicht im Netz, Runde ausgelassen")
        return
    runde, zufahrt, namen = d
    m = 1 << LAYOUTS.index("komplett")

    def kante(a, b, klasse, richtung, name, p):
        L = float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum())
        pts = np.asarray(shapely.LineString(p).simplify(1.5).coords)
        kanten.append((a, b, klasse, richtung, name_id({"name": name}), L, pts, m, 0))

    # Das letzte Stück der L 535 ragt ~26 m über den Blockrand und war deshalb gesperrt; dort liegt jetzt die Zufahrt.
    for i, kt in enumerate(kanten):
        if knoten[NS_ANSCHLUSS] in kt[:2]:
            kanten[i] = (*kt[:7], kt[7] | m, kt[8])
    start = np.array(kn_xy[knoten[NS_ANSCHLUSS]], float)
    r = zufahrt[10, :2] - zufahrt[0, :2]
    vor = (zufahrt[:, :2] - start[:2]) @ (r / np.linalg.norm(r))          # L 535 reicht ein Stück in die Zufahrt hinein
    z = np.vstack([start, zufahrt[int(np.argmax(vor > 5.0)):]])
    j = int(np.argmin(np.linalg.norm(runde[:, :2] - zufahrt[-1, :2], axis=1)))
    grenzen = sorted({j} | {i for i in range(len(runde)) if namen[i] != namen[i - 1]})
    grenzen = grenzen[grenzen.index(j):] + grenzen[:grenzen.index(j)]
    ids = [kn(("ns", i), runde[i], runde[i, 2]) for i in grenzen]
    z[-1] = runde[j]
    kante(knoten[NS_ANSCHLUSS], ids[0], KLASSE["secondary"], 0, "Tunnel Nordschleife", z)
    for k, i in enumerate(grenzen):
        e = grenzen[(k + 1) % len(grenzen)]
        idx = np.arange(i, e + 1 if e > i else e + len(runde) + 1) % len(runde)
        kante(ids[k], ids[(k + 1) % len(ids)], KLASSE["secondary"], 1, namen[i], runde[idx])
    print(f"Navi: Nordschleife mit {len(grenzen)} Abschnitten, Anschluss {np.linalg.norm(z[1, :2] - start[:2]):.1f} m, "
          f"Höhensprung {z[1, 2] - start[2]:+.2f} m")


def netz(roads=None, layouts=None):
    """Baudaten eines laufenden Exports nutzen und den großen Cache danach freigeben."""
    import geo
    import roads as R
    import make_track
    import zusatzwege
    rd = R.load_roads() if roads is None else roads
    lay = make_track.layouts(rd) if layouts is None else layouts
    rd = zusatzwege.fuer_navi(rd)                  # Emmertsgrund, Boxberg, Campus
    restrictions = abbiegeverbote()
    with geo.navi_tiles() as cache:
        result = _netz(rd, lay, restrictions)
        print("Navi: Höhenkacheln", cache.cache_info(), flush=True)
        return result


def _netz(rd, lay, restrictions):
    import roads as R
    blocks = {lid: lay[lid][2] for lid in LAYOUTS if lid in lay}

    def maske(xy):
        m = 0
        e = (np.floor(xy[:, 0] / 1000.0)).astype(int)
        n = (np.floor(xy[:, 1] / 1000.0)).astype(int)
        e = e - (1 - e % 2)                       # Blöcke: ungerade km Ost, gerade km Nord
        n = n - n % 2
        for i, lid in enumerate(LAYOUTS):
            if lid in blocks and all((a, b) in blocks[lid] for a, b in zip(e, n)):
                m |= 1 << i
        return m

    nutz = collections.Counter(n for r in rd for n in r["nodes"])
    ende = collections.Counter(n for r in rd for n in (r["nodes"][0], r["nodes"][-1]))
    knoten, kn_xy = {}, []

    def kn(nid, p, z):
        if nid not in knoten:
            knoten[nid] = len(kn_xy)
            kn_xy.append((p[0], p[1], z))
        return knoten[nid]

    import bridges
    ohne = 0

    def hoehen(r, xy):
        """Fahrbahnhöhe (NHN) an den Stützpunkten des Wegs, wie im Kartenbau (vgl. ai_network.profile_z)."""
        nonlocal ohne
        if "hoehe" in r:                           # Zusatzwege: aus den gebauten Modellen gelesen
            return np.asarray(r["hoehe"], float)
        try:
            if r["bridge"]:
                _, pxy, pz, _ = bridges.profile(r)
            else:
                pxy, pz = R.road_profile(r)
            st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.asarray(pxy, float), axis=0), axis=1))]
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            return np.interp(d * (st[-1] / max(d[-1], 1e-6)), st, np.asarray(pz, float))
        except Exception:
            ohne += 1
            from teleports import _height
            return np.array([_height(p) for p in xy])

    namen, nidx = [], {}

    def name_id(r):
        s = (r.get("name") or "").strip() or (r.get("ref") or "").strip()
        if s not in nidx:
            nidx[s] = len(namen)
            namen.append(s)
        return nidx[s]

    kanten = []
    for r in rd:
        xy = np.asarray(r["xy"], float)
        nodes = r["nodes"]
        if len(xy) < 2:
            continue
        cuts = [0] + [i for i in range(1, len(nodes) - 1) if nutz[nodes[i]] > 1 or ende[nodes[i]] > 0] + [len(nodes) - 1]
        k, ri, ni = _klasse(r), _richtung(r), name_id(r)
        zz = hoehen(r, xy)
        for a, b in zip(cuts[:-1], cuts[1:]):
            seg = xy[a:b + 1]
            if len(seg) < 2:
                continue
            zseg = zz[a:b + 1]
            ls = shapely.LineString(np.column_stack([seg, zseg])).simplify(1.5)
            pts = np.asarray(ls.coords)
            L = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum())
            if L < 0.3:
                continue
            ia, ib = kn(nodes[a], seg[0], zseg[0]), kn(nodes[b], seg[-1], zseg[-1])
            kanten.append((ia, ib, k, ri, ni, L, pts, maske(seg), r["id"]))
    nordschleife_dazu(knoten, kn_xy, kanten, kn, name_id)
    # Abbiegeverbote -> verbotene Kantenpaare (ein, aus) am Via-Knoten
    an = collections.defaultdict(list)                  # Knoten -> Kanten
    for i, kt in enumerate(kanten):
        an[kt[0]].append(i)
        if kt[1] != kt[0]:
            an[kt[1]].append(i)
    verbote = set()
    for art, fr, via, to in restrictions:
        n = knoten.get(via)
        if n is None:
            continue
        ein = [i for i in an[n] if kanten[i][8] == fr]
        aus = [i for i in an[n] if kanten[i][8] == to]
        if not ein or not aus:
            continue
        for e in ein:
            if art == "no":
                verbote |= {(e, x) for x in aus if x != e}
            else:
                verbote |= {(e, x) for x in an[n] if x != e and x not in aus}
    print(f"Navi: {len(verbote)} verbotene Abbiegepaare, {ohne} Wege ohne Profil (Geländehöhe)")
    return kn_xy, namen, kanten, sorted(verbote)


def _ac(p):
    return (int(round((p[0] - ORIGIN_E) * 10)), int(round(-(p[1] - ORIGIN_N) * 10)), int(round((p[2] - BASE_H) * 10)))


def korrigieren(punkte, linien, enden, liste=None):
    """Paket 26: fünf Kanten, die neben der gebauten Fahrbahn lagen (pakete/navi26.json, Dezimeter). Ändert punkte."""
    if liste is None:
        liste = json.loads((Path(__file__).with_name("pakete") / "navi26.json").read_text(encoding="utf-8"))
    grad = collections.Counter(n for e in enden for n in e)
    neu = list(linien)
    for k in liste:
        alt, soll = [tuple(p) for p in k["alt"]], [tuple(p) for p in k["neu"]]
        treffer = [i for i, (l, _) in enumerate(linien) if l == alt]
        if len(treffer) != 1:
            raise ValueError(f"Navi-Korrektur bei {alt[0]}: {len(treffer)} Kanten, Paket 26 neu abgleichen")
        i = treffer[0]
        for n, a, b in ((enden[i][0], alt[0], soll[0]), (enden[i][1], alt[-1], soll[-1])):
            if a != b:
                if grad[n] != 1:
                    raise ValueError(f"Navi-Korrektur bei {alt[0]}: Knoten hat Nachbarn")
                punkte[n] = b
        xy = np.array(soll, float)[:, :2]
        neu[i] = (soll, int(round(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())))
    return neu


def schreiben(roads=None, layouts=None):
    kn_xy, namen, kanten, verbote = netz(roads, layouts)
    ziele = _ziele()
    punkte = [_ac(p) for p in kn_xy]
    linien = [([punkte[kt[0]]] + [_ac(p) for p in kt[6][1:-1]] + [punkte[kt[1]]], int(round(kt[5] * 10))) for kt in kanten]
    linien = korrigieren(punkte, linien, [kt[:2] for kt in kanten])
    out = [" ".join(map(str, p)) for p in punkte]
    out += [n.replace("\n", " ") for n in namen]
    for (ia, ib, k, ri, ni, _, _, m, _), (linie, L) in zip(kanten, linien):
        flat = []
        px, pz, py = linie[0]
        for x, z, y in linie[1:-1]:
            flat += [x - px, z - pz, y - py]
            px, pz, py = x, z, y
        out.append(" ".join(map(str, [ia, ib, k, ri, ni, L, m] + flat)))
    for name, x, z, y in ziele:
        out.append(f"{int(round(x * 10))} {int(round(z * 10))} {int(round(y * 10))} {name}")
    out += [f"{a} {b}" for a, b in verbote]
    body = "\n".join(out) + "\n"
    h = hashlib.sha1(body.encode("utf-8")).hexdigest()[:8]
    NETZ.write_bytes(f"NAVI 2 {h} {len(kn_xy)} {len(namen)} {len(kanten)} {len(ziele)} {len(verbote)}\n{body}".encode("utf-8"))
    skripte(h)
    kl = collections.Counter(kt[2] & 15 for kt in kanten)
    print(f"Navi: {len(kn_xy)} Knoten, {len(kanten)} Kanten, {len(namen)} Namen, {len(ziele)} Ziele, "
          f"{sum(len(kt[6]) for kt in kanten)} Punkte, Klassen {dict(sorted(kl.items()))} -> {NETZ} "
          f"({NETZ.stat().st_size / 1e6:.2f} MB, Version {h}), {SKRIPT}")


def skripte(h=None):
    """Server-Skript, App-Fenster und Fahrzeugdisplay-App aus navi_vorlage.lua; h = Netz-Version (sonst aus NETZ)."""
    if h is None:
        h = NETZ.read_text(encoding="utf-8").split("\n", 1)[0].split()[2]
    vorlage = VORLAGE.read_text(encoding="utf-8").replace("%NETZ_VERSION%", h)
    SKRIPT.write_bytes(vorlage.replace("%MODUS%", "online").encode("utf-8"))
    APP.mkdir(parents=True, exist_ok=True)
    (APP / "heidelberg_navi.lua").write_bytes(vorlage.replace("%MODUS%", "app").encode("utf-8"))
    (APP / "manifest.ini").write_bytes(MANIFEST.encode("utf-8"))
    _icon(APP / "icon.png")
    APP_AA.mkdir(parents=True, exist_ok=True)
    (APP_AA / "navi.lua").write_bytes(vorlage.replace("%MODUS%", "android").encode("utf-8"))
    (APP_AA / "manifest.ini").write_bytes(MANIFEST_AA.encode("utf-8"))
    for name, text in AA_DATEIEN.items():
        (APP_AA / name).write_bytes(text.encode("utf-8"))
    _icon_aa(APP_AA / "icon.png")
    (APP_AA / NETZ.name).write_bytes(NETZ.read_bytes())    # Fahrzeugdisplay darf den Streckenordner nicht lesen
    print(f"Navi-Skripte (Netz {h}): {SKRIPT}, {APP}, {APP_AA}")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["skripte"]:
        skripte()
    else:
        schreiben()
