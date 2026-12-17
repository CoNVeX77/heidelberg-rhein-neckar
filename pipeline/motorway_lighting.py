"""CSP settings shared by the full track builder and the motorway installer."""
import re

LIGHTS = """[LIGHT_SERIES_...]
; Abschnitt MUSS auf _... oder eine Zahl enden, sonst liest CSP ihn nicht
ACTIVE = 1
DESCRIPTION = Autobahnbeleuchtung (Mittelstreifen-Masten 11 m, Rampen 9 m)
MATERIALS = lamp_glass
CLUSTER_THRESHOLD = 4
DIRECTION = 0, -1, 0
COLOR = 1, 0.88, 0.72, 8
COLOR_OFF = 0
SPOT = 145
SPOT_SHARPNESS = 0.45
RANGE = 32
FADE_AT = 260
FADE_SMOOTH = 50
CONDITION = NIGHT_SMOOTH

[MATERIAL_ADJUSTMENT_...]
; Abschnitt MUSS auf _... oder eine Zahl enden, sonst liest CSP ihn nicht
ACTIVE = 1
MATERIALS = lamp_glass
KEY_0 = ksEmissive
VALUE_0 = 255, 222, 180, 0.06
VALUE_0_OFF = 0, 0, 0
CONDITION = NIGHT_SMOOTH
"""


def update(cfg):
    # Abschnitte heißen jetzt _... -> alte Autobahn-Abschnitte am Material erkennen
    def drop(m):
        return "" if re.search(r"(?m)^MATERIALS\s*=\s*lamp_glass\s*$", m.group(0)) else m.group(0)
    cfg = re.sub(r"(?ms)^\[(?:LIGHT_SERIES|MATERIAL_ADJUSTMENT)_[^\]\n]*\][^\n]*\n.*?(?=^\[|\Z)", drop, cfg)
    return cfg.rstrip()+"\n\n"+LIGHTS
