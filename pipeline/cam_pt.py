"""Kamera auf UTM-Punkt: python cam_pt.py E N kurs_grad höhe_über_grund rückstand [blickneigung_m]"""
import sys

import numpy as np

from build import to_ac
from geo import Field

E, N, hdg, h, back = map(float, sys.argv[1:6])
drop = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
d = np.array([np.sin(np.radians(hdg)), np.cos(np.radians(hdg))])
p = np.array([E, N])
f = Field(E - 400, N - 400, E + 400, N + 400, 1.5)
cam = p - d * back
tgt = p + d * 60
zc = f(cam[0:1], cam[1:2])[0] + h
zt = f(tgt[0:1], tgt[1:2])[0] + 1.0 - drop
a = to_ac(np.array([cam[0], tgt[0]]), np.array([cam[1], tgt[1]]), np.array([zc, zt]))
print(" ".join(f"{v:.2f}" for v in list(a[0]) + list(a[1])))
