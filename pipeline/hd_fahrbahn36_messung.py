import numpy as np
from hd_fahrbahn36 import SITES, triangles, sample, profile, k

def check(src, out, spuren, keys):
    rows = {}
    for key in keys:
        site = SITES[key]
        L = site[5]
        path = spuren[key]
        b = np.arange(-L, L + 0.01, 0.05)
        s, t = [np.interp(b, path[:, 0], a) for a in path[:, 1:3].T]
        n = np.arctan2(np.gradient(t), np.gradient(s))
        off = np.array([-0.82, 0, 0.82])[:, None]
        x = s - off * np.sin(n)
        y = t + off * np.cos(n)
        curves = []
        for f in (src, out):
            files = [f] + ([f.with_name('block_473_5472.kn5')] if key == 'A656' else [])
            tr = np.vstack([q for fn in files for tag, q in triangles(k.read(fn)[2], site)])
            tr = tr[np.max(abs(tr[:, :, 2] - profile(key)(tr[:, :, 0])), axis=1) < 1.5]
            hi, lo = sample(tr, x, y)
            curves.append(hi)
            if f == out and (np.isfinite(curves[0]) & ~np.isfinite(hi)).any():
                raise ValueError('Lücke ' + key)

        def metrics(h):
            h = np.where(np.isfinite(h), h, np.nan)
            diff = h[:, 20:] - h[:, :-20]
            dg = abs(diff[:, 20:] - diff[:, :-20])
            i, j = np.unravel_index(np.nanargmax(dg), dg.shape)
            return [int(np.isnan(h).sum()), round(float(np.nanmax(abs(np.diff(h)))) * 1000, 1), round(float(dg[i, j]) * 100, 2), round(float(b[j + 20]), 1), round(float(np.nanmax(dg[:, abs(b[20:-20]) < 9])) * 100, 2)]
        rows[key] = [metrics(h) for h in curves]
    return rows
