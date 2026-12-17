"""Kurze Sackgassen-Spuren im KI-Netz finden.

Replay 30.11. 20:49: Verkehrsautos erschienen 150-200 m vor dem Spieler auf 24-48 m kurzen Spurstücken ohne
Fortsetzung, fuhren ans Ende, verschwanden und erschienen sofort wieder am Anfang desselben Stücks (im Spiel: ständiges
Wenden). Maß: „freie Strecke voraus“ = eigene Länge + längste Fortsetzung (ConnectEnd/Junctions), gedeckelt.

python ai_sackgassen.py [datei.aip]
"""
import re
import sys
import zipfile

import numpy as np

from config import BUILD, ORIGIN_E, ORIGIN_N

CAP = 5000.0


def run_ahead(path):
    z = zipfile.ZipFile(path)
    length, first = {}, {}
    for n in z.namelist():
        if n.endswith(".ai"):
            b = z.read(n)
            k = np.frombuffer(b, "<i4", 2)[1]
            p = np.frombuffer(b, "<f4", k * 5, 8).reshape(k, 5)[:, :3].astype(float)
            length[n] = float(np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1).sum())
            first[n] = p[0]
    succ = {n: [] for n in length}
    cur = None
    for line in z.read("config.yml").decode("utf-8").splitlines():
        m = re.match(r"- Name: (\S+)", line)
        if m:
            cur = m.group(1)
        m = re.match(r"\s+(?:ConnectEnd|End): (\S+)@0", line)
        if m and m.group(1) in length:
            succ[cur].append(m.group(1))
    run = {n: length[n] for n in length}                 # Fixpunkt (Schleifen laufen in den Deckel)
    for _ in range(200):
        changed = False
        for n in length:
            v = min(CAP, length[n] + max([run[s] for s in succ[n]], default=0.0))
            if v > run[n] + 0.5:
                run[n] = v
                changed = True
        if not changed:
            break
    return length, succ, run, first


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else BUILD / "traffic_pilot" / "fast_lane.aip"
    length, succ, run, first = run_ahead(path)
    r = np.array(list(run.values()))
    L = np.array(list(length.values()))
    print(f"{path}: {len(run)} Spuren, {L.sum() / 1000:.0f} km")
    for lim in (60, 150, 300, 600, 1000):
        m = r < lim
        print(f"  freie Strecke voraus < {lim:4d} m: {int(m.sum()):4d} Spuren, zusammen {L[m].sum() / 1000:6.1f} km")
    ends = [n for n in run if not succ[n]]
    print(f"  Spuren ohne Fortsetzung: {len(ends)}, davon kürzer als 100 m: {sum(length[n] < 100 for n in ends)}")
