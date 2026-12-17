"""Einfacher DDS-Encoder (BC1/DXT1 mit Mipmaps) in numpy."""
import struct

import numpy as np
from PIL import Image


def _to565(c):
    c = c.astype(np.int32)
    return ((c[..., 0] >> 3) << 11) | ((c[..., 1] >> 2) << 5) | (c[..., 2] >> 3)


def _from565(v):
    r = (v >> 11) & 31
    g = (v >> 5) & 63
    b = v & 31
    return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1).astype(np.float32)


def bc1_encode(rgb):
    """rgb: HxWx3 uint8, H und W Vielfache von 4 -> bytes."""
    h, w, _ = rgb.shape
    blocks = rgb.reshape(h // 4, 4, w // 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3).astype(np.float32)
    # Endpunkte: Hauptachse über Luminanz-gewichtete Min/Max-Projektion
    mean = blocks.mean(1, keepdims=True)
    cen = blocks - mean
    # Achse = Bounding-Box-Diagonale mit Vorzeichen aus Kovarianz
    lo, hi = blocks.min(1), blocks.max(1)
    axis = hi - lo
    cov_rg = (cen[..., 0] * cen[..., 1]).sum(1)
    cov_gb = (cen[..., 1] * cen[..., 2]).sum(1)
    axis[:, 0] = np.where(cov_rg < 0, -axis[:, 0], axis[:, 0])
    axis[:, 2] = np.where(cov_gb < 0, -axis[:, 2], axis[:, 2])
    nrm = np.linalg.norm(axis, axis=1, keepdims=True)
    nrm[nrm == 0] = 1
    axis /= nrm
    proj = (cen * axis[:, None, :]).sum(2)
    e0 = mean[:, 0] + axis * proj.max(1, keepdims=True)
    e1 = mean[:, 0] + axis * proj.min(1, keepdims=True)
    c0 = _to565(np.clip(e0 + 0.5, 0, 255))
    c1 = _to565(np.clip(e1 + 0.5, 0, 255))
    # 4-Farben-Modus erfordert c0 > c1
    swap = c0 < c1
    c0, c1 = np.where(swap, c1, c0), np.where(swap, c0, c1)
    eq = c0 == c1
    p0, p1 = _from565(c0), _from565(c1)
    pal = np.stack([p0, p1, (2 * p0 + p1) / 3, (p0 + 2 * p1) / 3], 1)  # N,4,3
    d = ((blocks[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1)    # N,16,4
    sel = d.argmin(-1).astype(np.uint32)
    sel[eq] = 0
    bits = (sel << (2 * np.arange(16, dtype=np.uint32))).sum(1).astype(np.uint32)
    out = np.empty((len(blocks), 2), np.uint32)
    out[:, 0] = (c0.astype(np.uint32)) | (c1.astype(np.uint32) << 16)
    out[:, 1] = bits
    return out.astype("<u4").tobytes()


def dds_bc1(img: Image.Image, mipmaps=True) -> bytes:
    img = img.convert("RGB")
    w, h = img.size
    levels = []
    cur = img
    while True:
        cw, ch = cur.size
        arr = np.asarray(cur)
        pw, ph = (cw + 3) // 4 * 4, (ch + 3) // 4 * 4
        if (pw, ph) != (cw, ch):
            arr = np.pad(arr, ((0, ph - ch), (0, pw - cw), (0, 0)), mode="edge")
        levels.append(bc1_encode(arr))
        if not mipmaps or (cw == 1 and ch == 1):
            break
        cur = cur.resize((max(1, cw // 2), max(1, ch // 2)), Image.BOX)
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000 | (0x20000 if mipmaps else 0)
    caps = 0x1000 | ((0x8 | 0x400000) if mipmaps else 0)
    header = struct.pack(
        "<4sI I I I I I I 11I I I 4s I I I I I I I I I I",
        b"DDS ", 124, flags, h, w, max(1, w // 4) * max(1, h // 4) * 8, 0, len(levels),
        *([0] * 11),
        32, 0x4, b"DXT1", 0, 0, 0, 0, 0,
        caps, 0, 0, 0, 0)
    return header + b"".join(levels)
