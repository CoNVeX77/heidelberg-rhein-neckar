"""Durchgehende Streckenzüge (Autobahn bis Kreisstraße inkl. Brücken) mit gemeinsamem Höhenprofil.

Ein Streckenzug verbindet Wege und Brücken derselben Straße zwischen zwei Kreuzungen. Sein Profil wird
robust geglättet: Punkte, die stark vom großräumigen Verlauf abweichen (alte Laserdaten an Baustellen,
OSM-Versatz auf Böschungen, Senken unter falsch getaggten Brücken), werden überbrückt.
Ergebnis landet in roads._PROFILES bzw. bridges._PROFILE; Knotenhöhen in NODEH.
"""
import pickle

import numpy as np
from scipy import ndimage

import bridges
import roads as R
from config import DATA

CHAIN_HW = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
            "secondary", "secondary_link", "tertiary", "tertiary_link"}
# Klasse: (Referenz-Glättung m, Ausreißer-Schwelle m, End-Glättung m, Brücken mitprüfen)
PARAMS = {"motorway": (50.0, 0.8, 30.0, True), "trunk": (40.0, 1.0, 25.0, True),
          "primary": (35.0, 1.3, 16.0, False), "secondary": (30.0, 1.6, 14.0, False),
          "tertiary": (25.0, 2.0, 12.0, False)}
NODEH = {}
CACHE = DATA / "chain_profiles.pkl"
# Ost-Stufe 1 freigeschaltet -> wieder der gemeinsame Cache (der Probe-Cache chain_profiles_ost.pkl bleibt liegen)
# Ost Stufe 2 in Vorbereitung -> mit AC_OST2=1 eigener Cache, der gemeinsame chain_profiles.pkl bleibt unberührt
# Stufe 2 freigeschaltet -> wieder der gemeinsame Cache (der Probe-Cache
# chain_profiles_ost2.pkl bleibt als Stand des Probebaus liegen).


def _smooth(s, z, sigma_m, step=2.0):
    n = len(z)
    if n < 3:
        return z.copy()
    sig = max(sigma_m / step, 0.5)
    pad = int(3 * sig) + 1
    k = min(4, n - 1)
    k0 = (z[k] - z[0]) / k
    k1 = (z[-1] - z[-1 - k]) / k
    zp = np.concatenate([z[0] - k0 * np.arange(pad, 0, -1), z, z[-1] + k1 * np.arange(1, pad + 1)])
    return ndimage.gaussian_filter1d(zp, sig, mode="nearest")[pad:pad + n]


def _chains(ways, all_roads):
    inc = {}
    for r in all_roads:
        for nid in r["nodes"]:
            inc.setdefault(nid, set()).add(r["id"])
    endmap = {}
    for w in ways:
        endmap.setdefault(w["nodes"][0], []).append(w)
        endmap.setdefault(w["nodes"][-1], []).append(w)

    def cont(nid):
        e = endmap.get(nid, [])
        return len(e) == 2 and len(inc.get(nid, ())) == 2 and e[0] is not e[1]

    visited = set()
    for w in ways:
        if w["id"] in visited:
            continue
        cur, fwd, seen = w, True, {w["id"]}
        while True:                                   # rückwärts zum Anfang des Zugs
            nid = cur["nodes"][0] if fwd else cur["nodes"][-1]
            if not cont(nid):
                break
            a, b = endmap[nid]
            nxt = b if a is cur else a
            if nxt["id"] in seen:
                break
            fwd = nxt["nodes"][-1] == nid
            cur = nxt
            seen.add(cur["id"])
        chain = []
        while True:                                   # vorwärts sammeln
            chain.append((cur, fwd))
            visited.add(cur["id"])
            nid = cur["nodes"][-1] if fwd else cur["nodes"][0]
            if not cont(nid):
                break
            a, b = endmap[nid]
            nxt = b if a is cur else a
            if nxt["id"] in visited:
                break
            fwd = nxt["nodes"][0] == nid
            cur = nxt
        yield chain


def _process(chain):
    parts = []
    for w, fwd in chain:
        if w["bridge"]:
            s, xy, z, zg = bridges.profile(w)
            extra = zg
        else:
            s, xy, z = R.raw_profile(w)
            extra = None
        if not fwd:
            xy, z = xy[::-1], z[::-1]
            extra = extra[::-1] if extra is not None else None
        parts.append((w, fwd, xy, np.asarray(z, float), extra))
    xy = np.vstack([p[2] for p in parts])
    z = np.concatenate([p[3] for p in parts])
    isb = np.concatenate([np.full(len(p[3]), p[0]["bridge"]) for p in parts])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    base = chain[0][0]["hw"].replace("_link", "")
    sig_ref, thr, sig_fin, check_br = PARAMS.get(base, PARAMS["tertiary"])
    if any(w["hw"].endswith("_link") for w, _ in chain):
        sig_ref, sig_fin = min(sig_ref, 25.0), min(sig_fin, 10.0)
    zc = z.copy()
    for _ in range(3):
        ref = _smooth(s, zc, sig_ref)
        bad = np.abs(z - ref) > thr
        if not check_br:
            bad &= ~isb
        if not bad.any() or bad.all():
            break
        zc = z.copy()
        zc[bad] = np.interp(s[bad], s[~bad], z[~bad])
    zf = _smooth(s, zc, sig_fin)
    return parts, s, zf, sig_fin


def build(all_roads, use_cache=True):
    """Alle Streckenzüge berechnen (oder aus Cache laden) und in die Profil-Caches eintragen."""
    if use_cache and CACHE.exists():
        d = pickle.load(open(CACHE, "rb"))
        _install(d, all_roads)
        return
    ways = [r for r in all_roads if r["hw"] in CHAIN_HW and r["line"].length >= 1 and not r.get("tunnel")]
    results, ends = [], {}
    for chain in _chains(ways, all_roads):
        parts, s, zf, sig_fin = _process(chain)
        n0 = chain[0][0]["nodes"][0] if chain[0][1] else chain[0][0]["nodes"][-1]
        n1 = chain[-1][0]["nodes"][-1] if chain[-1][1] else chain[-1][0]["nodes"][0]
        ends.setdefault(n0, []).append(zf[0])
        ends.setdefault(n1, []).append(zf[-1])
        results.append((parts, s, zf, sig_fin, n0, n1))
    nodeh = {nid: float(np.mean(v)) for nid, v in ends.items()}
    import median_width
    out = {"nodeh": nodeh, "ways": {}, "mw_shifted": bool(median_width.MW_SEPARATE)}   # Geometriestand
    for parts, s, zf, sig_fin, n0, n1 in results:
        span = max(3 * sig_fin, 8.0)
        u0 = np.clip(1 - s / span, 0, 1)
        u1 = np.clip(1 - (s[-1] - s) / span, 0, 1)
        zf = zf + (nodeh[n0] - zf[0]) * (3 - 2 * u0) * u0 ** 2 + (nodeh[n1] - zf[-1]) * (3 - 2 * u1) * u1 ** 2
        i = 0
        for w, fwd, xy, _, extra in parts:
            m = len(xy)
            zz = zf[i:i + m]
            i += m
            if not fwd:
                xy, zz = xy[::-1], zz[::-1]
                extra = extra[::-1] if extra is not None else None
            out["ways"][w["id"]] = (w["bridge"], xy, zz, extra)
    _install(out, all_roads)
    # Übergänge an Brücken und Hauptstraßenknoten angleichen (Höhe + Gefälle), siehe bridge_joints.py.
    # Braucht die installierten Profile (ergänzt Wohnstraßen/-brücken über road_profile/bridges.profile).
    import bridge_joints
    st = bridge_joints.harmonize(out["ways"], all_roads)
    nh = bridge_joints.node_heights(out["ways"], all_roads)
    for nid in out["nodeh"]:
        if nid in nh:
            out["nodeh"][nid] = nh[nid]
    print("Übergänge angeglichen:", {k: (len(v) if isinstance(v, list) else round(v, 2) if isinstance(v, float) else v)
                                     for k, v in st.items()}, flush=True)
    pickle.dump(out, open(CACHE, "wb"))
    _install(out, all_roads)


REMAP_OLD_CACHE = True     # Cache von vor median_width.separate -> Stationen mit den Achsen versetzen


def _install(d, all_roads):
    NODEH.clear()
    NODEH.update(d["nodeh"])
    import median_width
    remap = REMAP_OLD_CACHE and median_width.SHIFTS and not d.get("mw_shifted", False)
    if median_width.SHIFTS and not d.get("mw_shifted", False):
        print(f"WARNUNG chain_profiles.pkl stammt von vor dem Autobahn-Versatz ({len(median_width.SHIFTS)} Wege versetzt) – "
              f"{'Stationen werden mitgeführt' if remap else 'NICHT mitgeführt'}; für den Bau 'python build.py prepare'.",
              flush=True)
    if d.get("mw_shifted", False) and not median_width.MW_SEPARATE:
        print("WARNUNG chain_profiles.pkl ist mit Autobahn-Versatz gerechnet, MW_SEPARATE ist aus -> prepare nötig", flush=True)
    for wid, (isb, xy, z, extra) in d["ways"].items():
        if remap and wid in median_width.SHIFTS:
            xy = np.asarray(xy, float)
            xy = xy + median_width.shift_points(wid, xy)
        if isb:
            s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
            bridges._PROFILE[wid] = (s, xy, np.asarray(z), np.asarray(extra))
        else:
            R._PROFILES[wid] = (xy, np.asarray(z))
