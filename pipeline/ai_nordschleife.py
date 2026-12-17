"""KI-Verkehr durch den Tunnel zur Nordschleife.

Das KI-Netz endet an der L 535 am Kartenrand mit einem Wendebogen. Hier wird er durch die Tunnelzufahrt ersetzt:
Spur hinauf (nsauf), Wendebogen WENDE_VOR m vor dem Ende der Zufahrt (nswende), Spur hinunter (nsab). Die Nordschleife
selbst bleibt ohne KI-Verkehr. Die neuen Spuren stehen hinten im Paket, alle übrigen bleiben unverändert.
Höhe = gebaute Fahrbahn (nordschleife_strecke.kn5, Kartenblock am Anschluss).

Läuft am Ende von ai_network.main(); einzeln: python ai_nordschleife.py [EIN.aip AUS.aip]
AKTIV = False -> Paket bleibt, wie ai_network es schreibt."""
import re
import struct
import sys
import zipfile

import numpy as np
import shapely

import nordschleife
from build_ai_traffic import G_CORNER
from config import BUILD, ORIGIN_E, ORIGIN_N

AKTIV = True
SCHRITT = 2.7          # m zwischen den Punkten (wie im übrigen Netz)
VERSATZ = 2.0          # m rechts der Mitte (Fahrbahn 8,1 m breit)
TEMPO = 70.0           # km/h
WENDE_VOR = 180.0      # m vor dem Ende der Zufahrt (Einfädelung in die Runde beginnt ~90 m davor)
FANG = 70.0            # m: so nah am Anfang der Zufahrt liegt der bisherige Wendebogen
NAMEN = ("nsauf.ai", "nswende.ai", "nsab.ai")


def _lesen(b):
    n = struct.unpack("<ii", b[:8])[1]
    a = np.frombuffer(b[8:], "<f4").reshape(n, 5)
    return np.column_stack([a[:, 0] + ORIGIN_E, ORIGIN_N - a[:, 2], a[:, 1] + 100.0]).astype(float), a[:, 3].copy()


def _schreiben(p, r):
    rec = np.column_stack([p[:, 0] - ORIGIN_E, p[:, 2] - 100.0, ORIGIN_N - p[:, 1], r, np.zeros(len(p))]).astype("<f4")
    return struct.pack("<ii", -1, len(p)) + rec.tobytes()


def _fahrbahn(zone):
    """Dreiecke aller 1ROAD-Netze in der Zone (Zufahrt + Kartenblöcke am Anschluss) -> (T, STRtree)."""
    from kn5_read import read
    dateien = [nordschleife.DIR / "nordschleife_strecke.kn5"]
    bx, by = zone.bounds[0], zone.bounds[1]
    e, n = int(bx // 1000), int(by // 1000)
    dateien.append(BUILD / "kn5" / f"block_{e if e % 2 else e - 1}_{n if n % 2 == 0 else n - 1}.kn5")
    teile = []
    for f in dateien:
        for m in read(f)[2]:
            if m["name"].startswith("1ROAD"):
                v = m["v"][:, :3][m["i"]].reshape(-1, 3, 3).astype(float)
                t = np.stack([v[:, :, 0] + ORIGIN_E, ORIGIN_N - v[:, :, 2], v[:, :, 1] + 100.0], 2)
                teile.append(t[shapely.contains_xy(zone, t[:, :, 0].mean(1), t[:, :, 1].mean(1))])
    T = np.concatenate(teile)
    P = shapely.polygons(T[:, :, :2])
    ok = shapely.is_valid(P) & (shapely.area(P) > 1e-5)
    return T[ok], shapely.STRtree(P[ok])


def _gleich(p, schritt=SCHRITT):
    """Polylinie (n,2) in gleichen Abständen neu abtasten (Enden bleiben)."""
    L = shapely.LineString(p)
    return np.array([L.interpolate(s).coords[0] for s in np.linspace(0, L.length, max(int(round(L.length / schritt)), 2) + 1)])


def _bogen(a, ta, b, tb, n=20):
    """Hermite-Bogen von a (Richtung ta) nach b (Richtung tb)."""
    u = np.linspace(0, 1, n)[:, None]
    L = np.linalg.norm(b - a)
    return ((2 * u**3 - 3 * u**2 + 1) * a + (u**3 - 2 * u**2 + u) * L * ta + (-2 * u**3 + 3 * u**2) * b + (u**3 - u**2) * L * tb)


def _richtung(p, i, j):
    d = p[j, :2] - p[i, :2]
    return d / np.linalg.norm(d)


def ergaenzen(ein=None, aus=None):
    from ai_network import radius
    from fahrbahndetails import _hoehe
    ein = ein or BUILD / "traffic_pilot" / "fast_lane.aip"
    aus = aus or ein
    d = nordschleife.linien() if AKTIV else None
    if d is None:
        print("KI Nordschleife: aus")
        return False
    with zipfile.ZipFile(ein) as z:
        cfg = z.read("config.yml").decode()
        daten = {i.filename: z.read(i) for i in z.infolist() if i.filename != "config.yml"}
    if NAMEN[0] in daten:
        print("KI Nordschleife: schon enthalten")
        return False
    zu = d[1]
    kopf, *teile = re.split(r"(?=^- Name: )", cfg, flags=re.M)
    name = [re.match(r"- Name: (\S+)", t).group(1) for t in teile]
    bogen = [n for n in name if n[0] == "u" and np.linalg.norm(_lesen(daten[n])[0][:, :2].mean(0) - zu[0, :2]) < FANG]
    if len(bogen) != 1:
        raise SystemExit(f"KI Nordschleife: Wendebogen an der L 535 nicht eindeutig ({bogen})")
    u = bogen[0]
    rein = [i for i, t in enumerate(teile) if f"ConnectEnd: {u}@0" in t]
    ziel = re.search(r"ConnectEnd: (\S+)@0", teile[name.index(u)]).group(1)
    if len(rein) != 1:
        raise SystemExit(f"KI Nordschleife: {len(rein)} Spuren laufen in {u}")
    hin, rh = _lesen(daten[name[rein[0]]])
    rueck, rr = _lesen(daten[ziel])

    # Mitte der Zufahrt ab 15 m (davor überblendet der Bogen von der L 535) bis zum Wendepunkt
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(zu[:, :2], axis=0), axis=1))]
    m = _gleich(zu[(s >= 15.0) & (s <= s[-1] - WENDE_VOR), :2])
    t = np.gradient(m, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    re_ = np.column_stack([t[:, 1], -t[:, 0]])                      # rechts in Fahrtrichtung bergauf
    auf, ab = m + VERSATZ * re_, (m - VERSATZ * re_)[::-1]
    auf = _gleich(np.vstack([_bogen(hin[-1, :2], _richtung(hin, -4, -1), auf[0], t[0])[:-1], auf]))[1:]
    ab = _gleich(np.vstack([ab, _bogen(ab[-1], -t[0], rueck[0, :2], _richtung(rueck, 0, 3))[1:]]))[:-1]
    w = np.linspace(0, np.pi, 11)[1:-1, None]
    wende = m[-1] + VERSATZ * (np.cos(w) * re_[-1] + np.sin(w) * t[-1])

    zone = shapely.LineString(np.vstack([hin[-5:, :2], m, zu[-1:, :2]])).buffer(12.0)
    T, baum = _fahrbahn(zone)
    neu = {}
    for n, p in zip(NAMEN, (auf, wende, ab)):
        z = _hoehe(T, baum, p)
        fehlt = ~np.isfinite(z)
        if fehlt.mean() > 0.01:
            raise SystemExit(f"KI Nordschleife: {n} {int(fehlt.sum())} Punkte ohne Fahrbahn")
        if fehlt.any():
            i = np.arange(len(z))
            z[fehlt] = np.interp(i[fehlt], i[~fehlt], z[~fehlt])
        neu[n] = np.column_stack([p, z])
    deckel = (TEMPO / 3.6) ** 2 / G_CORNER
    r = {n: np.minimum(radius(np.column_stack([p[:, 0], p[:, 2], p[:, 1]])), deckel) for n, p in neu.items()}
    r[NAMEN[1]][:] = max(VERSATZ, 3.0)
    r[NAMEN[0]][-8:] = np.minimum(r[NAMEN[0]][-8:], 6.0)
    r[NAMEN[2]][:6] = np.minimum(r[NAMEN[2]][:6], 6.0)
    # An der L 535 wird nicht mehr gewendet: Schritttempo am Ende/Anfang dort aufheben
    rh[-8:] = np.maximum(rh[-8:], min(rh[-12:-8].min(), deckel))
    rr[:6] = np.maximum(rr[:6], min(rr[6:10].min(), deckel))
    daten[name[rein[0]]] = _schreiben(hin, rh)
    daten[ziel] = _schreiben(rueck, rr)
    teile[rein[0]] = teile[rein[0]].replace(f"ConnectEnd: {u}@0", f"ConnectEnd: {NAMEN[0]}@0")
    del teile[name.index(u)], daten[u]
    for n, p in neu.items():
        daten[n] = _schreiben(p, r[n])
    if not teile[-1].endswith("\n"):
        teile[-1] += "\n"
    for n, zz in zip(NAMEN, (NAMEN[1], NAMEN[2], ziel)):
        teile.append(f"- Name: {n}\n  ConnectEnd: {zz}@0\n")
    kopf = re.sub(r"Version: (\d+)", lambda k: f"Version: {int(k.group(1)) + 1}", kopf)
    tmp = aus.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in daten.items():
            z.writestr(n, b)
        z.writestr("config.yml", kopf + "".join(teile))
    tmp.replace(aus)
    L = [float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in neu.values()]
    print(f"KI Nordschleife: {name[rein[0]]} -> {', '.join(NAMEN)} -> {ziel}, {L[0]:.0f}/{L[1]:.0f}/{L[2]:.0f} m, {u} entfällt -> {aus}")
    return True


if __name__ == "__main__":
    from pathlib import Path
    ergaenzen(*(Path(a) for a in sys.argv[1:3]))
