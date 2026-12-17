"""Prozedurale Basistexturen."""
from functools import lru_cache

import numpy as np
from PIL import Image
from scipy import ndimage

from dds import dds_bc1


def _noise(size, scales, seed):
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), np.float32)
    for sigma, amp in scales:
        n = rng.standard_normal((size, size)).astype(np.float32)
        n = ndimage.gaussian_filter(n, sigma, mode="wrap")
        n /= n.std() + 1e-9
        out += amp * n
    return out


@lru_cache(None)
def asphalt_dds():
    n = _noise(1024, [(0.6, 9), (2.5, 4), (40, 5)], 1)
    rng = np.random.default_rng(2)
    stones = (rng.random((1024, 1024)) > 0.985) * rng.uniform(15, 35, (1024, 1024))
    v = np.clip(78 + n + ndimage.gaussian_filter(stones, 0.5) * 3, 30, 160)
    rgb = np.stack([v, v, v * 1.03], -1).astype(np.uint8)
    return dds_bc1(Image.fromarray(rgb))


@lru_cache(None)
def concrete_dds():
    n = _noise(512, [(0.8, 6), (6, 5), (30, 6)], 3)
    v = np.clip(150 + n, 80, 220)
    rgb = np.stack([v, v * 0.98, v * 0.94], -1).astype(np.uint8)
    return dds_bc1(Image.fromarray(rgb))


FACADE_COLORS = [(214, 206, 188), (226, 214, 176), (196, 170, 140), (208, 208, 204),
                 (232, 222, 206), (186, 150, 120)]


@lru_cache(None)
def facade_dds(variant=0):
    """Eine Fensterachse: 3,5 m breit x 3 m hoch (Putz, Fenster mit Rahmen und Sims)."""
    S = 256
    n = _noise(S, [(0.7, 4), (8, 3)], 5 + variant)
    img = np.zeros((S, S, 3), np.float32)
    img[:] = FACADE_COLORS[variant % len(FACADE_COLORS)]
    img += n[..., None]
    x0, x1 = int(S * 0.30), int(S * 0.70)
    y0, y1 = int(S * 0.22), int(S * 0.70)
    f = 6
    img[y0 - f:y1 + f, x0 - f:x1 + f] = (232, 230, 225)            # Rahmen
    glass = np.linspace(70, 40, y1 - y0)[:, None, None] * np.array([0.85, 0.95, 1.1])
    img[y0:y1, x0:x1] = glass
    img[y0:y1, (x0 + x1) // 2 - 2:(x0 + x1) // 2 + 2] = (225, 225, 220)  # Mittelsteg
    img[y1 + f:y1 + f + 5, x0 - 12:x1 + 12] = (170, 165, 155)       # Sims
    img[S - 6:, :] = (150, 144, 132)                                # Geschosskante
    return dds_bc1(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)))


@lru_cache(None)
def sidewalk_dds():
    """Betonplatten 30x30 cm, 1,25 m Kachel (= 4x4 Platten + Fugen)."""
    S = 512
    n = _noise(S, [(0.7, 5), (5, 3), (40, 4)], 9)
    img = np.zeros((S, S, 3), np.float32)
    img[:] = (138, 135, 130)                     # dunkler, weniger grell
    rng = np.random.default_rng(4)
    cell = S // 4
    for i in range(4):
        for j in range(4):
            img[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell] += rng.uniform(-10, 10)
    img += n[..., None]
    for k in range(4):
        img[k * cell:k * cell + 3, :] *= 0.6
        img[:, k * cell:k * cell + 3] *= 0.6
    return dds_bc1(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)))


@lru_cache(None)
def track_dds():
    """Schotterbett quer (u: 0..1 über ~4,4 m), längs 4 Betonschwellen je Wiederholung (2,4 m)."""
    S = 512
    n = _noise(S, [(0.6, 14), (1.5, 8), (12, 5)], 11)
    img = np.zeros((S, S, 3), np.float32)
    img[:] = (118, 108, 98)
    img += n[..., None]
    x0, x1 = int(S * 0.16), int(S * 0.84)        # Schwellenlänge ~2,6 m
    for k in range(4):
        y0 = int(k * S / 4 + S * 0.06)
        y1 = y0 + int(S * 0.11)
        img[y0:y1, x0:x1] = (150, 146, 140)
        img[y0:y1, x0:x1] += n[y0:y1, x0:x1, None] * 0.4
    img[:, :int(S * 0.07)] *= 0.85                # Flanken etwas dunkler
    img[:, int(S * 0.93):] *= 0.85
    return dds_bc1(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)))


@lru_cache(None)
def crossing_panel_dds():
    """Bahnübergangsplatten (Gummi/Beton), u quer, v längs der Straße."""
    S = 256
    n = _noise(S, [(0.8, 5), (6, 3)], 12)
    img = np.zeros((S, S, 3), np.float32)
    img[:] = (88, 88, 90)
    img += n[..., None]
    for k in range(0, S, S // 4):
        img[k:k + 3] *= 0.55
    img[:, S // 2 - 10:S // 2 + 10] *= 0.8
    return dds_bc1(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)))


@lru_cache(None)
def andreaskreuz_dds():
    S = 128
    img = np.full((S // 4, S, 3), 245, np.float32)
    for k in range(0, S, S // 6):
        img[:, k:k + S // 12] = (200, 20, 25)
    img[:2] = img[-2:] = 40
    img = np.repeat(img, 4, axis=0)
    return dds_bc1(Image.fromarray(img.astype(np.uint8)))


@lru_cache(None)
def flat_dds(color):
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[:] = color
    return dds_bc1(Image.fromarray(rgb))



def dds_rgba(rgba):
    """Unkomprimiertes A8R8G8B8-DDS ohne Mipmaps (für kleine Alpha-Texturen)."""
    import struct
    a = np.ascontiguousarray(np.asarray(rgba, np.uint8))
    h, w = a.shape[:2]
    bgra = a[..., [2, 1, 0, 3]].tobytes()
    hdr = struct.pack("<4sIIIIIII44xIIIIIIIIIIIII", b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x8, h, w, w * 4, 0, 1,
                      32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000, 0x1000, 0, 0, 0, 0)
    return hdr + bgra


@lru_cache(None)
def gutter_dds():
    """Rinnstein-Schmutz entlang der Bordsteine:
    u = entlang (2 m), v = 0 am Bordstein -> 1 zur Fahrbahnmitte; Alpha läuft aus."""
    W, H = 256, 64
    n = _noise(W, [(1.5, 6), (8, 6)], 77)[:H, :W]
    v = np.linspace(0, 1, H)[:, None]
    alpha = np.clip((1 - v) ** 1.6 * (0.55 + 0.012 * n), 0, 0.8)
    rgb = np.empty((H, W, 3), np.float32)
    rgb[:] = (46, 43, 38)
    rgb += n[..., None] * 0.6
    out = np.dstack([np.clip(rgb, 0, 255), np.clip(alpha * 255, 0, 255)]).astype(np.uint8)
    return dds_rgba(out)


@lru_cache(None)
def granite_dds():
    """Granit-Bordstein (hellgrau gesprenkelt)."""
    S = 256
    rng = np.random.default_rng(12)
    v = 128 + _noise(S, [(0.5, 14), (3, 5)], 13)
    speck = (rng.random((S, S)) > 0.93) * rng.uniform(-45, 35, (S, S))
    v = np.clip(v + speck, 50, 210)
    rgb = np.stack([v, v * 0.99, v * 0.97], -1).astype(np.uint8)
    return dds_bc1(Image.fromarray(rgb))
