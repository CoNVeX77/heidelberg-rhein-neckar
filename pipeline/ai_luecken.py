"""Seitliche Sprünge an den Übergängen der KI-Spuren messen.

Anlass: Replay vom 30.11. 18:20 – ein KI-Auto zog am Übergang 3 -> 2 Fahrstreifen (B 36, E466920 N5473357) binnen
0,2 s um 2 m nach links in die Spur des Spielers. Ursache: Die Folgespur beginnt seitlich versetzt.
Liest build/traffic_pilot/fast_lane.aip (oder die angegebene Datei): für jede Verbindung (ConnectEnd, Junctions)
Abstand zwischen Absprungpunkt und Anfang der Zielspur sowie den Richtungsknick.

python ai_luecken.py [datei.aip]
"""
import re
import sys
import zipfile

import numpy as np

from config import BUILD, ORIGIN_E, ORIGIN_N


def load(path):
    z = zipfile.ZipFile(path)
    pts = {}
    for n in z.namelist():
        if n.endswith(".ai"):
            b = z.read(n)
            k = np.frombuffer(b, "<i4", 2)[1]
            pts[n] = np.frombuffer(b, "<f4", k * 5, 8).reshape(k, 5)[:, :3].astype(float)
    cfg = z.read("config.yml").decode("utf-8")
    links = []
    cur = None
    start = None
    for line in cfg.splitlines():
        m = re.match(r"- Name: (\S+)", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(r"\s+ConnectEnd: (\S+)@0", line)
        if m:
            links.append((cur, len(pts[cur]) - 1, m.group(1), "weiter"))
        m = re.match(r"\s+- Start: (\d+)", line)
        if m:
            start = int(m.group(1))
        m = re.match(r"\s+End: (\S+)@0", line)
        if m:
            links.append((cur, start, m.group(1), "abzweig"))
    return pts, links, cfg.splitlines()[1]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else BUILD / "traffic_pilot" / "fast_lane.aip"
    pts, links, ver = load(path)
    rows = []
    for a, i, b, kind in links:
        A, B = pts[a], pts[b]
        g = B[0, [0, 2]] - A[i, [0, 2]]
        ta = A[i, [0, 2]] - A[max(0, i - 3), [0, 2]]
        tb = B[min(3, len(B) - 1), [0, 2]] - B[0, [0, 2]]
        ta, tb = ta / max(np.linalg.norm(ta), 1e-9), tb / max(np.linalg.norm(tb), 1e-9)
        lat = abs(g[0] * ta[1] - g[1] * ta[0])                 # Anteil quer zur Fahrtrichtung
        ang = np.degrees(np.arccos(np.clip(ta @ tb, -1, 1)))
        rows.append((lat, float(np.linalg.norm(g)), ang, kind, a, b, A[i, 0] + ORIGIN_E, ORIGIN_N - A[i, 2]))
    lat = np.array([r[0] for r in rows])
    print(f"{path} ({ver}): {len(pts)} Spuren, {len(links)} Verbindungen")
    for kind in ("weiter", "abzweig"):
        m = np.array([r[3] == kind for r in rows])
        l = lat[m]
        print(f"  {kind:8s} {int(m.sum()):5d}: Querversatz > 0,3 m: {int((l > 0.3).sum())}, > 1 m: {int((l > 1).sum())}, > 2 m: {int((l > 2).sum())}, größter {l.max():.2f} m")
    ang = np.array([r[2] for r in rows])
    for lo, hi in ((0, 3), (3, 20), (20, 181)):
        m = (ang >= lo) & (ang < hi)
        print(f"  Knick {lo:3d}-{hi:3d}°: {int(m.sum()):5d} Verbindungen, Querversatz > 0,5 m: {int((lat[m] > 0.5).sum())}, > 1,5 m: {int((lat[m] > 1.5).sum())}")
    rows.sort(reverse=True)
    for r in rows[:8]:
        print(f"    {r[0]:.2f} m quer ({r[1]:.2f} m gesamt, Knick {r[2]:.0f}°) {r[3]:8s} {r[4]} -> {r[5]}  E{r[6]:.0f} N{r[7]:.0f}")


if __name__ == "__main__":
    main()
