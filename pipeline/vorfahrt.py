"""Vorfahrt-Regel für Einmündungen.

roads.make_road_z mittelt die 12 nächsten Stationen ALLER Wege: eine Nebenstraße zieht die durchgehende Straße mit (L 590: Kuppen bis
47,6 cm). An den gelisteten Knoten gilt mit dieser Regel innerhalb der Fahrbahn der durchgehenden Straße nur deren eigenes Längsprofil.
Die Nebenstraßen werden auf ihren ersten Metern stetig (Höhe und Steigung) angeschlossen; ihr Profil dafür rechnet ein Ausgleich, keine
Handwerte. Anderswo bleibt die Höhenfunktion und das Dreiecksnetz, wie sie sind.

    import vorfahrt; vorfahrt.einbau("eingabe.json")      vor build._init_worker(), nur für den laufenden Prozess

Was die Regel tut
  1  Durchgehende Straße = EINE Kette über Wegenden hinweg, Höhe am Fußpunkt ihres eigenen Längsprofils; quer waagrecht oder zum Nebenweg
     hin geneigt (neigung). Damit verschwindet auch die Kuppe am Wegstoß, wo zwei Wege derselben Straße im Gefälle aneinander stoßen.
  2  Nebenweg: beginnt am Fahrbahnrand mit Höhe und Gefälle der Hauptstraße, ein Ausgleich verteilt den Knick auf laenge Meter; die
     Verwindung läuft je Streifen auf quer Metern aus.
  3  Gabelung im Nebenweg (Zweig): dieselbe Regel eine Stufe tiefer, der Nebenweg ist dort die Hauptstraße.
  4  Umgebung: Rinne liegt auf dem Belag, das Gelände folgt auf boeschung Metern, Zusatzflächen (rampen.py) wie ohne Regel plus Änderung.
  5  Netz: Grundnetz wie ohne Regel, nur die Belagdreiecke an den Knoten werden feiner vernetzt, der Rand bleibt Ecke für Ecke.

Eingabe (JSON oder dict): {"knoten": [ID oder {"id": ID, "haupt": [Weg, Weg], "ohne": [Weg], Parameter...}], "parameter": {...}}
  knoten  OSM-Knoten: Einmündungen UND Wegstöße. Vorschlag erzeugen (im Ordner einer Pipeline-Kopie):
              python3 -B vorfahrt.py "L 590" E N AUSGABE.json        E N = Südwestecke des 2-km-Blocks in km
          Beide Blöcke an einer Blockgrenze mit derselben Liste bauen.
  haupt   durchgehende Straße an diesem Knoten (zwei Wege, oder einer, wenn der Knoten mitten im Weg liegt). Fehlt die Angabe, gilt die
          Rangfolge: Klasse, dann gleiche Straßennummer oder gleicher Name, dann der geradeste Verlauf.
          Nötig bei abknickender Vorfahrt.
  ohne    Wege, die an diesem Knoten nicht angefasst werden
Reihenfolge: Knoten der höheren Klasse zuerst; deren Nebenweg darf an einem weiteren Knoten der Liste selbst Hauptstraße sein.
Parameter (gemeinsam oder je Knoten): siehe STANDARD. BERICHT enthält nach dem Rechnen je Ast Länge, größte Höhenänderung und Wölbung.
Nicht abgedeckt: Kreisel (liste() lässt sie aus), Brücken, Tunnel.
"""
import json
import sys

import numpy as np
import shapely

STANDARD = dict(
    laenge=(15, 20, 25, 30, 35), # m ab Fahrbahnrand: Übergang im Nebenweg, die kürzeste Länge, die k_ziel erreicht
    k_ziel=5.0,                  # cm, Wölbung (4 m) im neuen Profil des Nebenwegs
    dz_max=0.50,                 # m, so weit darf der Nebenweg höchstens von seiner alten Höhe weg
    quer=22.0,                   # m ab Fahrbahnrand: so lange läuft das Längsgefälle der Hauptstraße als Verwindung im Nebenweg aus
    schraeg=(5.0, 12.0),         # m: verlässt ein Streifen des Nebenwegs die Hauptstraße so viel später als seine Achse (Rampe neben der
                                 # Straße), folgt er nicht mehr der Hauptstraße: Beginn / Ende
    seite=(0.3, 2.8),            # m neben dem Rand des Nebenwegs: Übergang auf die alte Höhenfunktion
    haupt=(28.0, 45.0),          # m ab Knoten längs der Hauptstraße: Regel ganz / ausgelaufen
    stoss=(10.0, 25.0),          # dasselbe an einem Wegstoß ohne Nebenweg (zwei Wege derselben Straße stoßen im Gefälle aneinander)
    netz=0.8,                    # m² größtes Dreieck im örtlich feineren Fahrbahnnetz, 0 = altes Netz
    netz_r=30.0,                 # m um den Knoten
    neigung=0.06,                # höchste Querneigung der Hauptstraße am Knoten, zum Nebenweg hin (halbes Gefälle des Nebenwegs), 0 = waagrecht
    neigung_l=24.0,              # m längs der Hauptstraße: Auslauf der Querneigung
    anteil=0.7,                  # Querneigung = Anteil des mittleren Gefälles der Nebenwege, höchstens neigung
    zweig=0.9,                   # m von der Achse des Nebenwegs: ab da gilt an einer Gabelung der abzweigende Weg, innerhalb der Nebenweg
    zweig_neigung=0.10,          # höchste Querneigung des Nebenwegs an der Gabelung, zum abzweigenden Weg hin
    zweig_dz=1.2,                # m, wie dz_max für einen Weg, der vom Nebenweg abzweigt
    boeschung=4.0,               # m neben dem Belag: so weit folgt das Gelände der Höhenänderung des Belagrands (sonst Kante bis 0,4 m)
)
KLASSE = {k: i for i, k in enumerate(("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
                                      "service", "track"))}
EINGABE, KNOTEN = {}, []
BERICHT = []
_NEU, _ALT = {}, {}              # Weg -> Profil (xy, z) mit / ohne Regel
_SCHALTER = dict(alt=False)


def glatt(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def rang(r):
    return KLASSE.get(r["hw"].replace("_link", ""), 9) + (.5 if r["hw"].endswith("_link") else 0)


def _netz(roads):
    an = {}
    for r in roads:
        for i, n in enumerate(r["nodes"]):
            an.setdefault(n, []).append((r, i))
    return an


def _arme(an, n):
    """Äste am Knoten: (Weg, Index, Richtung)"""
    return [(r, i, s) for r, i in an[n] for s in (-1, 1) if 0 <= i + s < len(r["nodes"]) and not r.get("tunnel")]


def _kurs(arm, weit=8.0):
    r, i, s = arm
    p = np.asarray(r["xy"], float)[i::s][:, :2]
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    q = np.array([np.interp(min(weit, d[-1]), d, p[:, k]) for k in (0, 1)]) - p[0]
    return q / max(np.hypot(*q), 1e-9)


def _kette(an, arm, weit, stop=()):
    """Vom Knoten aus dem Ast folgen, an Wegenden geradeaus weiter. -> Stücke (Weg, t0, Richtung, s0, s1), Punkte, Knoten {ID: s}, Endknoten"""
    st, pk, kn, s0, war = [], [], {}, 0., set()
    while True:
        r, i, s = arm
        war.add((r["id"], s))
        p = np.asarray(r["xy"], float)[i::s][:, :2]
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        t = r["line"].project(shapely.Point(p[0]))
        ns = r["nodes"][i::s]
        halt = next((j for j in range(1, len(ns)) if ns[j] in stop), None)
        if halt is not None:
            d, p, ns = d[:halt + 1], p[:halt + 1], ns[:halt + 1]
        st.append((r, t, s, s0, s0 + d[-1]))
        pk.append(p if not pk else p[1:])
        for n, x in zip(ns, d):
            kn.setdefault(n, s0 + x)
        s0 += d[-1]
        if halt is not None:
            return st, np.vstack(pk), kn, ns[-1]
        if s0 >= weit:
            return st, np.vstack(pk), kn, None
        v = p[-1] - p[max(len(p) - 3, 0)]
        v = v / max(np.hypot(*v), 1e-9)
        w = [(v @ _kurs(a) - .15 * abs(rang(a[0]) - rang(r)), k) for k, a in enumerate(_arme(an, ns[-1]))
             if (a[0]["id"], a[2]) not in war and a[0]["id"] != r["id"] and not a[0]["bridge"]]
        if not w or max(w)[0] < .5:
            return st, np.vstack(pk), kn, None
        arm = _arme(an, ns[-1])[max(w)[1]]


def _haupt(an, n, fest):
    """Die zwei Äste der durchgehenden Straße"""
    a = _arme(an, n)
    if fest:
        a = [x for x in a if x[0]["id"] in fest]
    best = None
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            x, y = a[i], a[j]
            gleich = x[0]["id"] == y[0]["id"] or (x[0]["ref"] or x[0]["name"]) == (y[0]["ref"] or y[0]["name"]) != ""
            w = (-max(rang(x[0]), rang(y[0])), gleich, -float(_kurs(x) @ _kurs(y)))
            if best is None or w > best[0]:
                best = w, x, y
    return best and best[1:]


def _profil(roads, r):
    return _NEU.get(r["id"]) or roads.road_profile(r)


def _laengs(xy):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(np.asarray(xy, float)[:, :2], axis=0).T))]


def _kettenhoehe(roads, st, s):
    """Profilhöhe der Kette an den Stellen s"""
    z = np.full(len(s), np.nan)
    for r, t, ri, a, b in st:
        k = (s >= a - 1e-6) & (s <= b + 1e-6)
        xy, h = _profil(roads, r)
        L = _laengs(xy)
        z[k] = np.interp((t + ri * (s[k] - a)) * L[-1] / max(r["line"].length, 1e-9), L, h)
    return z


def _aendern(roads, st, s, dz, war=None):
    """Höhenänderung dz(s) in die Profile der Kettenwege schreiben"""
    for r, t, ri, a, b in st:
        xy, h = _profil(roads, r)
        _ALT.setdefault(r["id"], roads.road_profile(r))
        L = _laengs(xy)
        u = a + ri * (L * r["line"].length / max(L[-1], 1e-9) - t)
        k = (u >= a - 1e-6) & (u <= b + 1e-6) & (u <= s[-1])
        h = np.array(h, float)
        h[k] += np.interp(u[k], s, dz)
        _NEU[r["id"]] = (xy, h)


def woelb(z, st=.5, w=4.):
    n = int(round(w / st))
    k = np.zeros(len(z))
    if len(z) > 2 * n:
        k[n:-n] = (z[:-2 * n] - 2 * z[n:-n] + z[2 * n:]) * 100
    return k


def _ausgleich(z, i0, i1, vor, lam, ende=None):
    """z[i0:i1] so ändern, dass die zweiten Differenzen klein werden und die Höhe nah an z bleibt; z[:i0] = vor, ab i1 unverändert"""
    n = len(z)
    y = z.copy()
    y[:i0] = vor
    if ende is not None:
        y[i1:] = ende
    m = min(i1 + 8, n)
    a = max(i0 - 8, 0)
    D = np.zeros((m - a - 2, m - a))
    q = np.arange(m - a - 2)
    D[q, q], D[q, q + 1], D[q, q + 2] = 1, -2, 1
    D *= 16.                                    # Krümmung je m² * 4 m * 4 m, also wie K in m
    u = np.arange(i0 - a, i1 - a)
    f = np.setdiff1d(np.arange(m - a), u)
    g = np.ones(m - a - 2)
    for _ in range(12):                         # Gewichte zu den größten Krümmungen hin: kleine Spitze statt kleiner Summe
        M = np.vstack([D[:, u] * 4 * g[:, None], np.eye(len(u)) * np.sqrt(lam)])
        b = np.r_[-(D[:, f] @ y[a:m][f]) * 4 * g, np.sqrt(lam) * z[i0:i1]]
        y[i0:i1] = np.linalg.lstsq(M, b, rcond=None)[0]
        k = np.abs(D @ y[a:m])
        g = np.sqrt(g * (k / max(k.max(), 1e-9) + .03) ** 1.)
        g /= max(g.mean(), 1e-9)
    return y


def _ast(roads, an, K, arm, A, ab, h, stop, stufe):
    """Einen Nebenast rechnen, der von einer Fläche A (Abstand zu deren Achse ab(p), halbe Breite h) abgeht. -> dict oder None"""
    p, r = K["p"], arm[0]
    if stufe == 2:
        p = {**p, "dz_max": p["zweig_dz"]}
    Lm = max(p["laenge"])
    st, q, kn, ende = _kette(an, arm, Lm + 30., stop=stop)
    linie = shapely.LineString(q)
    s = np.arange(0, linie.length + 1e-6, .5)
    pt = shapely.get_coordinates(shapely.line_interpolate_point(linie, s))
    da = ab(pt)
    i0 = int(np.argmax(da >= h)) if (da >= h).any() else len(s)
    if i0 >= len(s) - 4:
        print("Vorfahrt: Knoten", K["id"], "Weg", r["id"], "verlässt die Hauptstraße nicht")
        return None
    z = _kettenhoehe(roads, st, s)
    vor = A(*pt[:i0].T)
    e1 = None
    if ende is not None:                                       # Schleife: das andere Ende liegt an derselben Hauptstraße
        j = i0 + int(np.argmax(da[i0 + 4:] < h)) + 4 if (da[i0 + 4:] < h).any() else len(s) - 1
        e1 = j
    wahl, best = None, None
    for L in p["laenge"]:
        i1 = min(i0 + int(L * 2), len(s))
        hint = None
        if e1 is not None and i1 >= e1 - 8:
            i1, hint = e1, A(*pt[e1:].T)
        for lam in (1., .3, .1, .03, .01, .003, .001):
            y = _ausgleich(z, i0, i1, vor, lam, hint)
            kk, dz = np.abs(woelb(y)[:i1 + 9]).max(), np.abs(y - z)[i0:].max()
            w = (max(kk - p["k_ziel"], 0) + max(dz - p["dz_max"], 0) * 200, )
            if best is None or w[0] < best - .3:
                best, wahl = w[0], (L, lam, y, kk, dz, i1)
            if w[0] == 0:
                break
        if best == 0 or i1 == len(s) or hint is not None:
            break
    L, lam, y, kk, dz, i1 = wahl
    d = y - z
    kv = np.abs(woelb(np.r_[z])[:i1 + 9]).max()
    # Streifen des Nebenwegs (Abstand o von der Achse): wo verlässt er die Hauptstraße, wie viel fehlt dort zu ihrer Höhe?
    tg = np.gradient(pt, axis=0)
    tg /= np.maximum(np.hypot(*tg.T), 1e-9)[:, None]
    oo = np.arange(-r["w"] / 2 - 3, r["w"] / 2 + 3.01, .25)
    so, do = np.zeros(len(oo)), np.zeros(len(oo))
    grenze = min(len(s), i0 + 40)
    for j, o in enumerate(oo):
        q = pt[:grenze] + np.c_[-tg[:grenze, 1], tg[:grenze, 0]] * o
        drin = np.flatnonzero(ab(q) < h)
        e = min(int(drin[-1]) + 1, grenze - 1) if len(drin) and e1 is None else (int(np.argmax(ab(q) >= h)) if len(drin) else 0)
        so[j] = s[e]
        do[j] = A(*q[e:e + 1].T)[0] - y[e]
    do *= 1 - glatt((so - s[i0] - p["schraeg"][0]) / (p["schraeg"][1] - p["schraeg"][0]))
    _aendern(roads, st, s, d)
    BERICHT.append(dict(knoten=K["id"], E=round(K["ort"][0]), N=round(K["ort"][1]), haupt=[r_["id"] for r_ in K["wege"]], neben=r["id"], name=r["name"], hw=r["hw"], laenge=L, lam=lam, k_profil_vorher=round(kv, 1), k_profil=round(kk, 1),
                        dz=round(float(d[np.argmax(np.abs(d))]), 3), gefaelle=round(float((z[min(i0 + 20, len(z) - 1)] - z[i0]) / (min(i0 + 20, len(z) - 1) - i0) * 200), 1), rand=round(float(z[i0] - vor[-1]) if i0 else 0., 3), schleife=ende is not None))
    BERICHT[-1]["stufe"] = stufe
    return dict(st=st, linie=linie, s=s, z=y, pt=pt, tg=tg, oo=oo, so=so, do=do, w=r["w"] / 2, ende=s[i1 - 1], id=r["id"], schleife=ende is not None, kn=kn, i0=i0, zweige=[], kipp=[])


def rechnen(roads_liste):
    """Alle Knoten der Eingabe auflösen: Haupt- und Nebenketten, neue Profile der Nebenwege. Danach kennt KNOTEN alles für die Fläche."""
    import roads
    an = _netz(roads_liste)
    KNOTEN.clear(), _NEU.clear(), _ALT.clear(), BERICHT.clear()
    par = {**STANDARD, **EINGABE.get("parameter", {})}
    offen = []
    for k in EINGABE["knoten"]:
        k = dict(k) if isinstance(k, dict) else dict(id=k)
        if k["id"] not in an:
            print("Vorfahrt: Knoten", k["id"], "nicht im Netz")
            continue
        h = _haupt(an, k["id"], k.get("haupt"))
        if not h:
            print("Vorfahrt: Knoten", k["id"], "ohne durchgehende Straße")
            continue
        offen.append((max(rang(h[0][0]), rang(h[1][0])), k, h))
    offen.sort(key=lambda q: q[0])                                      # höhere Klasse zuerst: ihr Nebenweg ist weiter unten Hauptstraße
    plan = []
    for _, k, h in offen:
        p = {**par, **{a: b for a, b in k.items() if a in STANDARD}}
        hk = [_kette(an, a, 75.) for a in h]
        punkte = np.vstack([hk[0][1][::-1], hk[1][1][1:]])
        achse = shapely.LineString(punkte)
        hw = {r["id"]: r for x in hk for r, *_ in x[0]}
        hid = set(hw)
        hkn = {n for x in hk for n in x[2]}
        ort = np.asarray(h[0][0]["xy"], float)[h[0][1]][:2]
        K = dict(id=k["id"], ort=ort, achse=achse, s0=achse.project(shapely.Point(ort)), wege=list(hw.values()), h=min(h[0][0]["w"], h[1][0]["w"]) / 2, p=p, arme=[], ketten=(hk[0][0], hk[1][0]))
        K["hoch"] = _neigung(roads, an, K, h, k)
        plan.append((K, k, h, hkn, hid))
    gruppe = {}
    for K, *_ in plan:                                                  # Knoten an derselben durchgehenden Straße
        g = {gruppe[r["id"]] for r in K["wege"] if r["id"] in gruppe} or {K["id"]}
        K["gruppe"] = min(g)
        gruppe.update({i: K["gruppe"] for i, x in gruppe.items() if x in g})
        gruppe.update({r["id"]: K["gruppe"] for r in K["wege"]})
    for K, *_ in plan:
        K["gruppe"] = gruppe[K["wege"][0]["id"]]
    for K, *_ in plan:
        K["quer"] = [(float(K["achse"].project(shapely.Point(q["ort"]))), q["hoch"]) for q, *_ in plan
                     if q["gruppe"] == K["gruppe"] and np.hypot(*q["hoch"]) > 0 and K["achse"].distance(shapely.Point(q["ort"])) < .5]
    for K, k, h, hkn, hid in plan:
        p, achse, ort = K["p"], K["achse"], K["ort"]
        KNOTEN.append(K)
        A = _hauptflaeche(roads, K)
        for arm in _arme(an, k["id"]):
            r = arm[0]
            if any(r["id"] == x[0]["id"] and arm[2] == x[2] for x in h) or r["id"] in k.get("ohne", ()) or r["bridge"]:
                continue
            a = _ast(roads, an, K, arm, A, lambda q: shapely.distance(achse, shapely.points(q)), K["h"], hkn - {k["id"]}, 1)
            if a is None:
                continue
            K["arme"].append(a)
            for n, sn in a["kn"].items():                               # Zweige des Nebenwegs: dieselbe Regel, der Nebenweg ist ihre Hauptstraße
                if n == k["id"] or n in hkn or sn < a["s"][a["i0"]] or sn > a["ende"]:
                    continue
                for a2 in _arme(an, n):
                    if a2[0]["id"] in {x[0]["id"] for x in a["st"]} | hid or a2[0]["bridge"] or a2[0]["id"] in k.get("ohne", ()):
                        continue
                    if p["zweig_neigung"]:
                        zs2 = _kette(an, a2, 12.)[0]
                        lz = min(12., zs2[-1][4])
                        j = min(int(sn * 2), len(a["tg"]) - 1)
                        q2 = _kurs(a2)
                        quer = -a["tg"][j, 1] * q2[0] + a["tg"][j, 0] * q2[1]
                        g = np.diff(_kettenhoehe(roads, zs2, np.array([0., lz])))[0] / max(lz, 1.)
                        a["kipp"].append((sn, float(np.clip(p["anteil"] * g, -p["zweig_neigung"], p["zweig_neigung"]) * quer)))
                    b = _ast(roads, an, K, a2, lambda x, y, a=a: _streifen(a, p, np.column_stack([x, y]))[0], lambda q, a=a: shapely.distance(a["linie"], shapely.points(q)), p["zweig"], (set(a["kn"]) | hkn) - {n}, 2)
                    if b is not None:
                        a["zweige"].append(b)
    print("Vorfahrt:", len(KNOTEN), "Knoten,", len(BERICHT), "Nebenäste")


def _neigung(roads, an, K, h, k):
    """Querneigung der Hauptstraße am Knoten als Vektor bergauf (Betrag = Neigung): halbes mittleres Gefälle der Nebenwege"""
    if not K["p"]["neigung"]:
        return np.zeros(2)
    n = np.asarray(_kurs(h[1]) - _kurs(h[0]))
    n = np.array([-n[1], n[0]]) / max(np.hypot(*n), 1e-9)
    g = []
    for arm in _arme(an, K["id"]):
        if any(arm[0]["id"] == x[0]["id"] and arm[2] == x[2] for x in h) or arm[0]["id"] in k.get("ohne", ()) or arm[0]["bridge"]:
            continue
        st, *_ = _kette(an, arm, 18.)
        e = min(18., st[-1][4])
        z = _kettenhoehe(roads, st, np.array([0., e]))
        xy, hm = _profil(roads, h[0][0])
        L = _laengs(xy)
        z0 = np.interp(h[0][0]["line"].project(shapely.Point(K["ort"])) * L[-1] / h[0][0]["line"].length, L, hm)
        g.append((z[1] - z0) / max(e, 1.) * float(_kurs(arm) @ n))
    return n * float(np.clip(K["p"]["anteil"] * np.mean(g), -K["p"]["neigung"], K["p"]["neigung"])) if g else np.zeros(2)


def _mit(roads, profile, bau):
    jetzt = {i: roads._PROFILES.get(i) for i in profile}
    roads._PROFILES.update(profile)
    try:
        return bau()
    finally:
        roads._PROFILES.update({i: v for i, v in jetzt.items() if v is not None})


def stelle(pt, p):
    """Nächste Stelle auf der Punktreihe pt (0,5 m) -> (Index als Kommazahl, Abstand). Am Knick gemittelt, damit innen nichts springt."""
    i, d = np.zeros(len(p)), np.zeros(len(p))
    for a in range(0, len(p), 4000):
        d2 = ((p[a:a + 4000, None] - pt[None]) ** 2).sum(2)
        dm = d2.min(1)
        w = np.exp(-(d2 - dm[:, None]) / 2)
        i[a:a + 4000] = (w * np.arange(len(pt))).sum(1) / w.sum(1)
        d[a:a + 4000] = np.sqrt(dm)
    return i, d


def _hauptflaeche(roads, K):
    """Höhe der durchgehenden Straße allein: ihr Längsprofil am Fußpunkt, quer dazu waagrecht bzw. mit der Querneigung der Knoten; über
    ihren Rand hinaus die Höhe am Rand. Beide Äste sind EINE Kette: an einem Wegstoß im Gefälle entsteht keine Kuppe."""
    achse, h = K["achse"], K["h"]
    s = np.arange(0, achse.length, .5)
    pt = shapely.get_coordinates(shapely.line_interpolate_point(achse, s))
    a, b = K["ketten"]
    la = a[-1][4]
    z = np.where(s <= la, _kettenhoehe(roads, a, np.clip(la - s, 0, la)), _kettenhoehe(roads, b, np.clip(s - la, 0, b[-1][4])))
    hoch = [(s0 * 2, v) for s0, v in K["quer"]]
    weit = K["p"]["neigung_l"]

    def fuss(p):
        i, _ = stelle(pt, p)
        c = shapely.get_coordinates(shapely.line_interpolate_point(achse, shapely.line_locate_point(achse, shapely.points(p))))
        return i, c

    def rand(p):
        c = shapely.get_coordinates(shapely.line_interpolate_point(achse, shapely.line_locate_point(achse, shapely.points(p))))
        d = np.hypot(*(p - c).T)
        return c + (p - c) * np.minimum(1, h / np.maximum(d, 1e-9))[:, None]

    def A(x, y):
        p = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
        if not len(p):
            return np.zeros(0)
        i, c = fuss(p)
        o = np.interp(i, np.arange(len(z)), z)
        d = np.hypot(*(p - c).T)
        q = (p - c) * np.minimum(1, h / np.maximum(d, 1e-9))[:, None]
        for s0, v in hoch:
            o += (q @ v) * (1 - glatt((np.abs(i - s0) / 2 - 2) / (weit - 2)))
        return o
    A.rand = rand
    return A


def _streifen(a, par, p):
    """Höhe des Nebenastes a an den Punkten p -> (Höhe, Abstand zur Achse, m ab Knoten)"""
    i, _ = stelle(a["pt"], p)
    nr = np.arange(len(a["pt"]))
    j = np.clip(np.round(i).astype(int), 0, len(nr) - 1)
    s = i * .5
    v = p - np.column_stack([np.interp(i, nr, a["pt"][:, 0]), np.interp(i, nr, a["pt"][:, 1])])
    d = shapely.distance(a["linie"], shapely.points(p))
    o = np.sign(-a["tg"][j, 1] * v[:, 0] + a["tg"][j, 0] * v[:, 1]) * d
    f = 1 - glatt((s - np.interp(o, a["oo"], a["so"])) / par["quer"])
    h = np.interp(i, nr, a["z"]) + np.interp(o, a["oo"], a["do"]) * f
    for sn, v in a.get("kipp", ()):                                     # an einer Gabelung zum abzweigenden Weg hin geneigt
        h = h + np.clip(o, -a["w"], a["w"]) * v * (1 - glatt((np.abs(s - sn) - 2) / (par["neigung_l"] - 2))) * glatt((s - a["i0"] * .5) / 10)
    return h, d, s


def _gegenueber(achse, a, p):
    """Punkte auf der anderen Seite der durchgehenden Straße als der Ast a (nur nahe seinem Anfang): dort gilt der Ast nicht. Ohne diese
    Prüfung sprang eine Randecke genau gegenüber der Einmündung um 0,34 m (E 498601,3 N 5478113,5)."""
    lot = lambda q: q - shapely.get_coordinates(shapely.line_interpolate_point(achse, shapely.line_locate_point(achse, shapely.points(q))))
    v = lot(a["pt"][a["i0"]:a["i0"] + 1])[0]
    s = shapely.line_locate_point(a["linie"], shapely.points(p))
    return (s < a["i0"] * .5 + 1) & (lot(p) @ v < 0)


def _umbau(roads, O, x, y):
    """Höhe O (alle Wege, neue Profile) an den Knoten auf die Regel umstellen"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = np.array(O(x, y), float)
    p = np.column_stack([x, y])
    for g in dict.fromkeys(K["gruppe"] for K in KNOTEN):                # je durchgehender Straße, höhere Klasse zuerst
        gr = []
        U, ZA, innen, DA, Q = np.zeros(len(p)), np.zeros(len(p)), np.zeros(len(p), bool), np.full(len(p), np.inf), p.copy()
        for K in KNOTEN:
            if K["gruppe"] != g:
                continue
            n = np.flatnonzero(np.hypot(*(p - K["ort"]).T) < 80)
            if not len(n):
                continue
            P, par, h = p[n], K["p"], K["h"]
            pp = shapely.points(P)
            da = shapely.distance(K["achse"], pp)
            sm = np.abs(shapely.line_locate_point(K["achse"], pp) - K["s0"])
            a0, a1 = par["haupt"] if K["arme"] else par["stoss"]
            um = (1 - glatt((sm - a0) / (a1 - a0))) * (sm < a1) * (da < h + 3)     # nur an dieser Fahrbahn, nicht wo ihr Ende projiziert
            za, q = K["A"](P[:, 0], P[:, 1]), K["A"].rand(P)
            b = um > U[n]
            m = n[b]
            U[m], ZA[m], innen[m], DA[m], Q[m] = um[b], za[b], da[b] <= h, da[b] - h, q[b]
            gr.append((K, n, P, da, za, q))
        k = (U > 0) & innen
        z[k] += (ZA[k] - z[k]) * U[k]
        k = np.flatnonzero((U > 0) & ~innen & (DA < 3))                 # neben der Fahrbahn: an deren Rand anschließen
        if len(k):
            z[k] += (ZA[k] - O(Q[k, 0], Q[k, 1])) * (1 - glatt(DA[k] / 3)) * U[k]
        su, sw, frei = np.zeros(len(p)), np.zeros(len(p)), np.ones(len(p))
        for K, n, P, da, za, q in gr:
            par, h = K["p"], K["h"]
            for a in K["arme"]:
                k = np.flatnonzero((da > h) & (shapely.distance(a["linie"], shapely.points(P)) < a["w"] + par["seite"][1]) & ~innen[n])
                k = k[~_gegenueber(K["achse"], a, P[k])] if len(k) else k
                if not len(k):
                    continue
                zs, d, s = _streifen(a, par, P[k])
                e = 1 - glatt((da[k] - h) / 2.)                         # was am Rand der Hauptstraße noch fehlt (Rampe neben der Straße)
                if (e > 0).any():
                    e[e > 0] *= (za[k] - _streifen(a, par, q[k])[0])[e > 0]
                zs = zs + e
                la = 1 - glatt((d - a["w"] - par["seite"][0]) / (par["seite"][1] - par["seite"][0]))
                if not a["schleife"]:
                    la = la * (1 - glatt((s - a["ende"]) / 8))
                w = la / (d + .5) ** 2
                su[n[k]] += w * zs
                sw[n[k]] += w
                frei[n[k]] *= 1 - la
        k = sw > 0
        z[k] = (1 - frei[k]) * su[k] / sw[k] + frei[k] * z[k]
        for K, n, P, da, za, q in gr:                                   # Zweige: außerhalb von Hauptstraße und Nebenweg
            for a in K["arme"]:
                for b in a["zweige"]:
                    dp = shapely.distance(a["linie"], shapely.points(P))
                    kern = K["p"]["zweig"]
                    k = np.flatnonzero((dp > kern) & (shapely.distance(b["linie"], shapely.points(P)) < b["w"] + K["p"]["seite"][1]) & ~innen[n])
                    k = k[~_gegenueber(a["linie"], b, P[k])] if len(k) else k
                    if not len(k):
                        continue
                    zs, d, s = _streifen(b, K["p"], P[k])
                    e = 1 - glatt((dp[k] - kern) / 2.)
                    j = np.flatnonzero(e > 0)
                    if len(j):
                        pj = P[k[j]]
                        c = shapely.get_coordinates(shapely.line_interpolate_point(a["linie"], shapely.line_locate_point(a["linie"], shapely.points(pj))))
                        c += (pj - c) * (kern / dp[k[j]])[:, None]
                        zs[j] += e[j] * (_streifen(a, K["p"], c)[0] - _streifen(b, K["p"], c)[0])
                    la = 1 - glatt((d - b["w"] - K["p"]["seite"][0]) / (K["p"]["seite"][1] - K["p"]["seite"][0]))
                    if not b["schleife"]:
                        la = la * (1 - glatt((s - b["ende"]) / 8))
                    la *= glatt((da[k] - K["h"]) / 2.)                  # die Hauptstraße geht vor
                    z[n[k]] += (zs - z[n[k]]) * la
    return z


def make_road_z(orig):
    import roads

    def bauen(cand, fallback):
        alt = orig(cand, fallback)
        ids = {r["id"] for r in cand}
        if not KNOTEN or not any(r["id"] in ids for K in KNOTEN for r in K["wege"]):
            return alt
        for K in KNOTEN:
            K.setdefault("A", _hauptflaeche(roads, K))
        O = _mit(roads, dict(_NEU), lambda: orig(cand, fallback))

        def f(x, y):
            return alt(x, y) if _SCHALTER["alt"] else _umbau(roads, O, x, y)
        return f
    bauen._ohne_vorfahrt = orig
    return bauen


def feinnetz(V, T, belag, area):
    """Fahrbahnnetz um die Knoten örtlich feiner vernetzen; alle Kanten am Rand des Bereichs und des Belags bleiben. -> (V, T) oder None"""
    import triangle
    lo, hi = V.min(0), V.max(0)
    ganz = None
    for K in KNOTEN:
        par = K["p"]
        o, r = K["ort"], par["netz_r"]
        if not par["netz"] or (o < lo - r).any() or (o > hi + r).any():
            continue
        zone = shapely.union_all([K["achse"].intersection(shapely.Point(o).buffer(r)).buffer(K["h"] + .3, cap_style="flat")] +
                                 [a["linie"].intersection(shapely.Point(o).buffer(r)).buffer(a["w"] + .3, cap_style="flat") for k in K["arme"] for a in [k] + k["zweige"]])
        c = V[T].mean(1)
        n = np.flatnonzero(np.hypot(*(c - o).T) < r + 5)
        n = n[belag[n] if len(belag) == len(T) else np.zeros(len(n), bool)]
        n = n[shapely.contains_xy(zone, c[n, 0], c[n, 1])]
        if len(n) < 4:
            continue
        k = np.sort(np.concatenate([T[n][:, [0, 1]], T[n][:, [1, 2]], T[n][:, [2, 0]]]), 1)
        k, zahl = np.unique(k, axis=0, return_counts=True)
        k = k[zahl == 1]
        rand = np.unique(k)
        platz = np.full(len(V), -1)
        platz[rand] = np.arange(len(rand))
        loch = shapely.union_all(shapely.polygons(V[T[n]]))
        m = V[rand].mean(0)                                             # kleine Zahlen für Triangle
        ein = dict(vertices=V[rand] - m, segments=platz[k])
        # Rand der Hauptstraße als Kante: kein Dreieck soll von ihrer Fahrbahn in den Nebenweg reichen
        fahr = K["achse"].intersection(shapely.Point(o).buffer(r)).buffer(K["h"], cap_style="flat").boundary
        fahr = shapely.line_merge(shapely.set_precision(fahr.intersection(loch.buffer(-.35)), .001))
        ev, es, an = [ein["vertices"]], [ein["segments"]], len(rand)
        for l in shapely.get_parts(fahr):
            if l.geom_type != "LineString" or l.length < 1:
                continue
            e = shapely.get_coordinates(shapely.line_interpolate_point(l, np.linspace(0, l.length, int(np.ceil(l.length)) + 1)))
            if l.is_ring:
                e = e[:-1]
            ev.append(e - m)
            es.append(an + np.column_stack([np.arange(len(e) - 1), np.arange(1, len(e))]))
            an += len(e)
        ein.update(vertices=np.vstack(ev), segments=np.vstack(es))
        loecher = [np.asarray(shapely.Polygon(i).representative_point().coords[0]) - m for g in shapely.get_parts(loch) for i in g.interiors]
        if loecher:
            ein["holes"] = np.array(loecher)
        t = triangle.triangulate(ein, "pq25YYa%.3f" % par["netz"])
        v, f = t["vertices"] + m, t["triangles"]
        cc = v[f].mean(1)
        f = f[shapely.contains_xy(loch, cc[:, 0], cc[:, 1])]
        nr = np.r_[rand, len(V) + np.arange(len(v) - len(rand))]
        if len(v) < len(rand) or np.abs(v[:len(rand)] - V[rand]).max() > 1e-6:
            raise ValueError("Feinnetz: Randecken verschoben")
        d = v[f]
        d = (d[:, 1, 0] - d[:, 0, 0]) * (d[:, 2, 1] - d[:, 0, 1]) - (d[:, 2, 0] - d[:, 0, 0]) * (d[:, 1, 1] - d[:, 0, 1])
        if abs(d.sum() / 2 - loch.area) > .01 or (len(d) and d.min() <= 0):
            print("Vorfahrt: Feinnetz am Knoten", K["id"], "deckt nicht (%.3f m²), altes Netz bleibt" % (d.sum() / 2 - loch.area))
            continue
        V = np.vstack([V, v[len(rand):]])
        T = np.vstack([np.delete(T, n, 0), nr[f]])
        belag = np.r_[np.delete(belag, n), np.ones(len(f), bool)]
        ganz = V, T
        print("Vorfahrt: Feinnetz", K["id"], len(n), "->", len(f), "Dreiecke")
    return ganz


def einbau(eingabe):
    """Nur für den laufenden Prozess. eingabe: Pfad zur JSON-Datei oder dict"""
    import build
    import chains
    import roads
    EINGABE.clear()
    EINGABE.update(eingabe if isinstance(eingabe, dict) else json.load(open(eingabe, encoding="utf-8")))
    KNOTEN.clear()
    bauen = chains.build

    def _bauen(alle, *a, **k):
        r = bauen(alle, *a, **k)
        rechnen(alle)
        return r
    chains.build = _bauen
    rinne = build.gutter_faces

    def _rinne(V, T, attr, zr):
        """Schmutzstreifen an den Knoten auf den Belag legen, sonst verschwindet er in der Querneigung"""
        gv, gt, guv = rinne(V, T, attr, zr)
        if len(gv) and KNOTEN and zu.get("z"):
            nah = np.min([np.hypot(*(gv[:, :2] - K["ort"]).T) for K in KNOTEN], axis=0) < 60
            nah &= np.arange(len(gv)) % 4 >= 2
            if nah.any():
                gv = gv.copy()
                b = np.flatnonzero(nah)
                n = zu["z"](gv[b, 0], gv[b, 1]) + .012
                k = np.abs(n - gv[b, 2]) < .6
                gv[b[k], 2] = n[k]
        return gv, gt, guv
    build.gutter_faces = _rinne
    neu = make_road_z(build.make_road_z)
    build.make_road_z = neu
    dichter, dreiecke, tile = build._refine_dev, build.triangulate_robust, build.build_tile
    zu = dict(n=0, letzte=None, fein=None, fertig=False)

    def _tile(*a, **k):
        zu.update(n=0, letzte=None, fein=None, fertig=False)
        return tile(*a, **k)

    def _dreiecke(*q):
        if zu["fein"] is not None:
            t, zu["fein"] = zu["fein"], None
            return t
        zu["letzte"] = q
        return dreiecke(*q)

    def _dichter(V, T, R, road_z):
        """Nachverdichtung mit der alten Höhe (Grundnetz bleibt Dreieck für Dreieck gleich), zuletzt das örtliche Feinnetz"""
        zu["z"] = road_z
        if zu["fertig"]:
            return np.zeros((0, 2))
        zu["n"] += 1
        _SCHALTER["alt"] = True
        try:
            p = dichter(V, T, R, road_z)
        finally:
            _SCHALTER["alt"] = False
        if len(p) and zu["n"] < 3:
            return p
        if len(p):
            lv, segs, pts, reg = zu["letzte"]
            t = dreiecke(lv, segs, np.vstack([pts, p]) if len(pts) else p, reg)
            V, T = t["vertices"], t["triangles"]
        c = V[T].mean(1)
        f = feinnetz(V, T, shapely.contains_xy(zu["R"], c[:, 0], c[:, 1]), None) if zu.get("R") is not None else None
        if f is None:
            return p
        zu["fertig"] = True
        zu["fein"] = dict(vertices=f[0], triangles=f[1])
        return p if len(p) else V[:1] * 1.0
    import rampen
    rampe = rampen.apply

    def _rampe(V, zr, zg, in_road, ter, ex, wege, tree, fs, fr, profil):
        """Zusatzflächen (rampen.py): mit den alten Profilen rechnen, dieselben Entscheidungen wie im Bau ohne Regel, und die
        Höhenänderung der Regel dazugeben. Mit den neuen Profilen entstanden Dellen bis 0,47 m am Fahrbahnrand (E 498601 N 5478114)."""
        if not zu["fertig"]:
            return rampe(V, zr, zg, in_road, ter, ex, wege, tree, fs, fr, profil)
        fs, fr = _still(fs), _still(fr)
        _SCHALTER["alt"] = True
        try:
            z0 = np.where(in_road | ter, np.asarray(zu["z"](V[:, 0], V[:, 1]), float), zr)
        finally:
            _SCHALTER["alt"] = False
        alt = rampe(V, z0, zg, in_road, ter, ex, wege, tree, fs, fr, profil)
        dz = zr - z0
        return np.asarray(alt[0]) + dz, np.asarray(alt[1]) + np.where(np.abs(np.asarray(alt[1]) - zg) > 1e-9, dz, 0), alt[2]
    rampen.apply = _rampe

    def _still(f):
        """Gelände ohne die Böschung der Regel"""
        return lambda x, y: feld.__call__(f, x, y)
    feld = build.Field

    class _Feld(feld):
        """Gelände: neben dem Belag der Knoten mit dessen Höhenänderung mitgehen. Erst nach der Vernetzung, das Netz bleibt gleich."""
        def __call__(self, x, y, *a, **k):
            z = super().__call__(x, y, *a, **k)
            if not zu["fertig"] or zu.get("R") is None or not np.ndim(x) or zu.get("innen"):
                return z
            p = np.column_stack([np.asarray(x, float).ravel(), np.asarray(y, float).ravel()])
            K0 = [K for K in KNOTEN if K["arme"] and K["p"]["boeschung"]]
            if not K0 or not len(p):
                return z
            n = np.flatnonzero(np.min([np.hypot(*(p - K["ort"]).T) for K in K0], axis=0) < 55)
            if not len(n):
                return z
            b = K0[0]["p"]["boeschung"]
            g = shapely.points(p[n])
            d = shapely.distance(zu["R"], g)
            m = (d > 1e-6) & (d < b)
            if not m.any():
                return z
            n, d = n[m], d[m]
            e = shapely.get_coordinates(shapely.get_point(shapely.shortest_line(zu["R"], g[m]), 0))
            zu["innen"] = True                                          # die Höhenfunktion ruft selbst das Gelände
            try:
                neu = np.asarray(zu["z"](e[:, 0], e[:, 1]), float)
                _SCHALTER["alt"] = True
                alt = np.asarray(zu["z"](e[:, 0], e[:, 1]), float)
            finally:
                zu["innen"], _SCHALTER["alt"] = False, False
            z = np.array(z)
            q = z.reshape(-1)
            q[n] += ((neu - alt) * (1 - glatt(d / b))).astype(q.dtype)
            return z
    build.Field = _Feld
    # die Fahrbahnfläche der Kachel steht in _refine_zone(cand, R)
    zone = build._refine_zone

    def _zone(cand, R):
        shapely.prepare(R)
        zu["R"] = R if not R.is_empty else None
        return zone(cand, R)
    build._refine_zone = _zone
    build._refine_dev, build.triangulate_robust, build.build_tile = _dichter, _dreiecke, _tile


def liste(alle, ref, ke=None, kn=None):
    """Knotenliste für eine Straßennummer (im 2-km-Block): alle Einmündungen und alle Wegstöße dieser Straße"""
    an = _netz(alle)
    o = []
    for n, x in an.items():
        if not any(ref in str(r["ref"]).split(";") for r, _ in x) or any(r["bridge"] or r.get("tunnel") or r["junction"] in ("roundabout", "circular") for r, _ in x):
            continue
        r, i = x[0]
        e, nn = np.asarray(r["xy"], float)[i][:2]
        if len(_arme(an, n)) < 2 or (len(x) == 1) or (ke is not None and not (ke * 1000 - 60 < e < ke * 1000 + 2060 and kn * 1000 - 60 < nn < kn * 1000 + 2060)):
            continue
        o.append(n)
    return o


if __name__ == "__main__":                                              # vorfahrt.py "L 590" E N AUSGABE.json
    sys.path.insert(0, "")                                              # roads.py aus dem Arbeitsordner (Pipeline-Kopie)
    import roads
    json.dump(dict(knoten=liste(roads.load_roads(), sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))), open(sys.argv[4], "w"))
