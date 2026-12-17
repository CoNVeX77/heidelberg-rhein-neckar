"""Zeichnet die GP- und Boxenlinie in die Übersichtskarte des Komplett-Layouts."""
import struct

import numpy as np
from PIL import ImageDraw

from config import BUILD, ORIGIN_E, ORIGIN_N, map_bounds_km


def draw_course(image):
    ai = BUILD / 'hockenheim' / 'package' / 'hockenheim_gp' / 'ai'
    if not ai.is_dir():
        return False
    width = image.width
    # Kartenrahmen und Ursprung wie make_track.write_map/sat_map (Rahmen wächst mit der Erweiterung,
    # der Weltursprung bleibt fest) – vorher aus dem alten Rechteck berechnet -> Ring nach der Bonfeld-Erweiterung
    # versetzt und zu groß in der Karte.
    e0, e1, n0, n1 = map_bounds_km()
    scale = (e1 - e0) * 1000 / width
    draw = ImageDraw.Draw(image)
    # alter Kurs + Schikanen liegen im Komplett-Layout mit drin (hockenheim_komplett.py)
    lines = [(ai / 'fast_lane.ai', True), (ai / 'pit_lane.ai', False)]
    if (BUILD / 'hockenheim' / 'komplett' / 'hockenheim_altkurs.kn5').is_file():
        lines += [(ai.parent.parent / lid / 'ai' / 'fast_lane.ai', True) for lid in ('hockenheim_alt', 'hockenheim_alt_schik')
                  if (ai.parent.parent / lid / 'ai' / 'fast_lane.ai').is_file()]
    for path, closed in lines:
        name = path.name
        raw = path.read_bytes()
        version, count = struct.unpack_from('<ii', raw)
        if version != 7 or count < 2 or len(raw) < 16 + count * 20:
            raise ValueError(f'Ungültige KI-Linie: {name}')
        xyz = np.ndarray((count, 3), '<f4', raw, 16, strides=(20, 4))
        coords = np.column_stack(((xyz[:, 0] + ORIGIN_E - e0 * 1000) / scale,
                                  (n1 * 1000 - (ORIGIN_N - xyz[:, 2])) / scale))
        points = [tuple(point) for point in coords]
        if closed:
            points.append(points[0])
        draw.line(points, fill=(255, 255, 255, 255), width=5 if closed else 3, joint='curve')
    return True
