"""Gleisbrücken: Höhe aus den Anschlussgleisen, Straßenbahn auf Straßenbrücken bündig.

Zwei Ursachen:

1. Straßenbahn auf einer Straßenbrücke (Theodor-Heuss-, Ernst-Walz-, Kurpfalzbrücke …): das Gleis ist in OSM ein
   eigener Brückenweg und wurde als eigene Schotterbrücke mit Brüstungen zwischen die Fahrbahnen gebaut.
   -> FLUSH: Deck auf Höhe des Straßendecks, Asphalt, befahrbar, Schienen bündig, Brüstung nur am freien Rand.
2. Freie Bahnbrücken: die Deckhöhe kam aus dem Oberflächenmodell (DOM). Über Gleisen misst das Züge, Oberleitung
   und Bewuchs -> kurze Brücken schwebten 2–4 m über den Anschlussgleisen, die auf dem Gelände liegen.
   -> Brückenenden am Boden bekommen die Höhe des Anschlussgleises (Gelände 4–40 m hinter dem Ende, auf das Ende
      verlängert); kurze Brücken (< 60 m) laufen gerade zwischen ihren Enden, lange behalten die DOM-Form.

Einbindung: init() in build._init_worker; bridges.profile ruft ensure() für jedes Gleis. Schalter OFF = alter Stand.
  python audit_gleisbruecken.py   Übersicht aller Gleisbrücken
"""
import numpy as np
import shapely
from scipy import ndimage

import bridges
from geo import Field

OFF = False
FLUSH_MARGIN = 6.5       # m neben dem Fahrbahnrand einer Straßenbrücke gilt die Straßenbahn noch als „auf der Brücke“
FLUSH_DZ = 1.5           # m: höchstens so weit darf das gemessene Gleis vom Straßendeck abweichen
FLUSH_SHARE = 0.6        # Anteil der Gleislänge, der diese Bedingungen erfüllen muss
FLUSH_DROP = 0.02        # m unter dem Straßendeck (kein Flimmern, wo sich die Decks überlappen)
SHORT = 60.0             # m: kürzere Brücken mit zwei Bodenenden laufen gerade von Ende zu Ende
BALLAST = 0.03           # Oberkante Schotter über dem Gelände (rails.add_rails)
APPROACH = (4.0, 40.0)   # m hinter dem Brückenende: Bereich, aus dem die Anschlusshöhe bestimmt wird
MAX_GRADE = {"rail": 0.04, "tram": 0.08}   # größte Längsneigung, die eine Korrektur erzeugen darf
LIFT_LEN = 60.0          # m: so weit darf das Anschlussgleis vor dem Brückenende über dem Gelände geführt werden
LIFT_GRADE = {"rail": 0.03, "tram": 0.06}  # Gefälle dieser Führungslinie

FLUSH = {}               # Gleis-ID -> True
INFO = {}                # Gleis-ID -> dict (für die Prüfung)
_DONE = set()
_CTX = {}


def init(rails, roads, road_tree):
    at_node = {}
    for i, r in enumerate(rails):
        for n in (r["nodes"][0], r["nodes"][-1]):
            at_node.setdefault(n, []).append(i)
    road_bridges = [q for q in roads if q.get("bridge") and not q.get("tunnel")]
    _CTX.update(rails=rails, at_node=at_node, road_bridges=road_bridges,
                rb_tree=shapely.STRtree([q["line"] for q in road_bridges]) if road_bridges else None)
    bridges._RAIL_FIX = None if OFF else ensure


def _ground(pts):
    lo, hi = pts.min(0) - 12, pts.max(0) + 12
    return Field(lo[0], lo[1], hi[0], hi[1], smooth=1.5)(pts[:, 0], pts[:, 1])


def _approach(rail, at_start):
    """Höhe des Anschlussgleises am Brückenende (Oberkante Schotter) oder None."""
    nid = rail["nodes"][0 if at_start else -1]
    xy = np.asarray(rail["xy"], float)[:, :2]
    p0 = xy[0] if at_start else xy[-1]
    out_dir = (xy[0] - xy[1]) if at_start else (xy[-1] - xy[-2])
    out_dir = out_dir / max(np.linalg.norm(out_dir), 1e-9)
    best = None
    for i in _CTX["at_node"].get(nid, []):
        o = _CTX["rails"][i]
        if o is rail or o["bridge"] or o["tunnel"]:
            continue
        oxy = np.asarray(o["xy"], float)[:, :2]
        if o["nodes"][0] != nid:
            oxy = oxy[::-1]
        d = oxy[1] - oxy[0]
        c = float(d @ out_dir / max(np.linalg.norm(d), 1e-9))
        if best is None or c > best[0]:
            best = (c, oxy)
    if best is None or best[0] < 0.5:
        return None
    line = shapely.LineString(best[1])
    lo, hi = APPROACH[0], min(APPROACH[1], line.length)
    if hi - lo < 2.0:
        lo, hi = min(1.0, line.length / 2), line.length
    d = np.linspace(lo, hi, max(3, int((hi - lo) / 2) + 1))
    pts = np.array([line.interpolate(v).coords[0] for v in d])
    z = _ground(pts)
    ok = np.abs(z - np.median(z)) < 1.5
    if ok.sum() >= 4 and np.ptp(d[ok]) > 8:
        z0 = float(np.polyval(np.polyfit(d[ok], z[ok], 1), 0.0))
        z0 = float(np.clip(z0, z[ok].min() - 0.3, z[ok].max() + 0.3))
    else:
        z0 = float(np.median(z))
    return z0 + BALLAST


def _blend(dist, length):
    u = np.clip(dist / max(length, 1e-6), 0, 1)
    return 1 - u * u * (3 - 2 * u)            # 1 am Ende, 0 ab „length“


def _flush_profile(rail, s, xy, z_raw):
    """Straßendeck-Höhe entlang des Gleises oder None, wenn das Gleis nicht auf einer Straßenbrücke liegt."""
    if _CTX.get("rb_tree") is None:
        return None
    cands = [_CTX["road_bridges"][i] for i in _CTX["rb_tree"].query(shapely.LineString(xy).buffer(22))]
    if not cands:
        return None
    pts = [shapely.Point(p) for p in xy]
    zsum = np.full(len(xy), np.inf)
    near = np.zeros(len(xy), bool)
    inside = np.zeros(len(xy), bool)
    for q in cands:
        d = np.array([q["line"].distance(p) for p in pts])
        m = d <= q["w"] / 2 + FLUSH_MARGIN
        if not m.any():
            continue
        zq = bridges.z_at(q, xy[m])
        good = np.abs(z_raw[m] - zq) < FLUSH_DZ
        idx = np.where(m)[0][good]
        zsum[idx] = np.minimum(zsum[idx], zq[good])           # tieferes der benachbarten Decks
        near[idx] = True
        inside[np.where(m)[0][good & (d[m] <= q["w"] / 2)]] = True
    limit = FLUSH_SHARE if rail["kind"] == "tram" else 2.0     # Vollbahn nur, wenn sie IN der Fahrbahn liegt
    if near.mean() < limit and inside.mean() < 0.5:
        return None
    if near.sum() < 2:
        return None
    z = np.interp(s, s[near], zsum[near])
    z = ndimage.gaussian_filter1d(z, 3.0, mode="nearest")
    return z - FLUSH_DROP


def ensure(rail):
    """Berechnet das Profil der Gleisbrücke und legt es in bridges._PROFILE ab (einmal je Gleis)."""
    key = rail["id"]
    if key in _DONE or not _CTX:
        return
    _DONE.add(key)                               # zuerst: bridges.profile unten liefert dann das Rohprofil
    if not rail.get("bridge") or rail.get("tunnel"):
        return
    s, xy, z_raw, zg = bridges.profile(rail)
    z_raw = np.array(z_raw, float)
    info = dict(mode="dom")
    zf = _flush_profile(rail, s, xy, z_raw)
    if zf is not None:
        FLUSH[key] = True
        z = zf
        info["mode"] = "flush"
    else:
        g0, g1 = bridges.GROUND_ENDS.get(key, (True, True))
        t0 = _approach(rail, True) if g0 else None
        t1 = _approach(rail, False) if g1 else None
        info.update(t0=t0, t1=t1, raw0=float(z_raw[0]), raw1=float(z_raw[-1]))
        L = float(s[-1])
        if t0 is not None and t1 is not None and L < SHORT:
            z = t0 + (t1 - t0) * s / max(L, 1e-6)
            info["mode"] = "gerade"
        else:
            z = z_raw.copy()
            for t, dist in ((t0, s), (t1, L - s)):
                if t is None:
                    continue
                dz = t - (z_raw[0] if dist is s else z_raw[-1])
                if abs(dz) < 0.15:
                    continue
                z = z + dz * _blend(dist, float(np.clip(abs(dz) / 0.03, 15.0, L)))
                info["mode"] = "enden"
    if info["mode"] in ("gerade", "enden"):
        # Sicherung: Anschlusshöhen, die die Brücke steiler machen als eine Bahn fahren kann (Anschlussgleis liegt
        # selbst auf einem Bauwerk oder das Gelände stimmt dort nicht), verwerfen -> gemessenes Profil behalten
        lim = MAX_GRADE["tram" if rail["kind"] == "tram" else "rail"]
        g_new = float(np.abs(np.gradient(z, s)).max()) if len(s) > 1 else 0.0
        g_raw = float(np.abs(np.gradient(z_raw, s)).max()) if len(s) > 1 else 0.0
        # kurze gerade Brücke: ein Höhenunterschied der Anschlüsse bis 1,5 m wird verbunden, auch wenn das steil ist
        small = info["mode"] == "gerade" and abs(info["t1"] - info["t0"]) <= 1.5
        if g_new > max(lim, g_raw + 0.005) and not small:
            z = z_raw.copy()
            info["mode"] = "dom_steil"
    z = np.maximum(z, zg + 0.05) if info["mode"] != "flush" else z
    INFO[key] = info
    bridges._PROFILE[key] = (s, xy, z, zg)


def end_height(node_id):
    """Deckhöhe einer freien Gleisbrücke, die an diesem Knoten am Boden endet (für das Anschlussgleis), sonst None."""
    if not _CTX or OFF:
        return None
    for i in _CTX["at_node"].get(node_id, []):
        o = _CTX["rails"][i]
        if not o["bridge"] or o["tunnel"] or "line" not in o:
            continue
        s, xy, z, _ = bridges.profile(o)
        if FLUSH.get(o["id"]):
            continue
        return float(z[0] if o["nodes"][0] == node_id else z[-1])
    return None


def lift(rail, pts, z):
    """Anschlussgleis (ohne Brücke) am Brückenende auf Deckhöhe halten – nur anheben. Das Gelände fällt in den
    letzten Metern vor dem Widerlager oft schon in den Einschnitt ab; das Gleis folgt stattdessen einer Linie,
    die vom Deck mit LIFT_GRADE abfällt, bis das Gelände sie wieder erreicht (höchstens LIFT_LEN weit)."""
    z0 = np.array(z, float)
    z = z0.copy()
    line = rail["line"]
    g = LIFT_GRADE["tram" if rail["kind"] == "tram" else "rail"]
    for at_start in (True, False):
        zb = end_height(rail["nodes"][0 if at_start else -1])
        if zb is None:
            continue
        d = np.array([line.project(shapely.Point(p)) for p in pts])
        if not at_start:
            d = line.length - d
        m = d < LIFT_LEN
        if m.any():
            z[m] = np.maximum(z[m], zb - BALLAST - g * d[m])
    if len(z) >= 5 and (z - z0).max() > 0.05:
        zs = ndimage.gaussian_filter1d(z, 1.0, mode="nearest")
        z = np.maximum(z0, np.where(z - z0 > 0.05, zs, z))
    return z
