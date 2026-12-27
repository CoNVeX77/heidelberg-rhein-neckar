"""Vereinzelt beleuchtete Fenster bei Nacht.

Ohne Neubau der Blöcke: Die Fassaden sind je Typ eine Kachel „eine Fensterachse × ein Geschoss“ (facades.py), die über
UV wiederholt wird. CSP bringt dafür die Vorlage `Material_RoomWindows` mit (extension/config/tracks/common/
materials_track.ini, Shader nePerPixelMultiMap_windows): angedeutete Innenräume mit Deckenleuchten, die nur in einem
Teil der Räume erscheinen (`ShapeChance`), an die Texturkoordinaten gebunden (`SnapToTexCoords`).

Damit nur das Glas leuchtet und nicht die Wand, liefert dieses Modul je Fassadentyp eine Maske (weiß = Glas) als lose
DDS im extension-Ordner der Strecke; EmissiveMode DIFFUSE_WITH_EMISSIVE = ksEmissive × txDiffuse × txEmissive.
ksEmissive der Fassadenmaterialien ist tagsüber 0 und wird über NIGHT_SMOOTH eingeschaltet.

    python fenster.py            -> build/fenster/fenster_<typ>.dds
make_track.py kopiert die Masken und hängt ext_config() an, sobald build/fenster/ existiert.

Mit den Startwerten leuchten mehr Fenster als nur vereinzelte (ksEmissive × Maske lässt jedes Glas leuchten). Mit DEBUG = 1 zeigt CSP Hilfslinien.
"""
import numpy as np
from PIL import Image

from config import BUILD

OUT = BUILD / "fenster"
S = 256
DEBUG = 0
LICHT = "255, 205, 150, 0.02"          # ksEmissive nachts: Farbe und Faktor
# Typ -> Anteil der Räume mit Licht, Raumtiefe m, Glasflächen (x0, x1, y0, y1) in Kachelanteilen (wie facades._tex_v2)
_RV, _FR = 10 / 512, 5 / 512            # Laibung und Rahmen des gemalten Fensters
TYPEN = {
    "res": dict(chance=0.18, tiefe=4.0,
                glas=[(0.31 + _RV + _FR, 0.69 - _RV - _FR, 0.22 + _RV + _FR, 0.70 - _FR)]),
    "office": dict(chance=0.10, tiefe=6.0,
                   glas=[(i / 3 + 0.012, (i + 1) / 3 - 0.012, 0.22, 0.78) for i in range(3)]),
    "shopgf": dict(chance=0.45, tiefe=6.0,
                   glas=[(0.06, 0.68, 0.29, 0.90)]),
}


def maske(typ):
    img = np.zeros((S, S, 3), np.uint8)
    for x0, x1, y0, y1 in TYPEN[typ]["glas"]:
        img[int(round(y0 * S)):int(round(y1 * S)), int(round(x0 * S)):int(round(x1 * S))] = 255
    return img


def build():
    from dds import dds_bc1
    OUT.mkdir(parents=True, exist_ok=True)
    for typ in TYPEN:
        m = maske(typ)
        (OUT / f"fenster_{typ}.dds").write_bytes(dds_bc1(Image.fromarray(m)))
        Image.fromarray(m).save(OUT / f"fenster_{typ}.png")
        print(f"{typ}: Glasanteil {100 * (m[:, :, 0] > 0).mean():.1f} % -> {OUT / f'fenster_{typ}.dds'}")


def dateien():
    return [OUT / f"fenster_{typ}.dds" for typ in TYPEN]


def ext_config():
    cfg = ""
    for typ, p in TYPEN.items():
        cfg += f"""
[Material_RoomWindows]
; vereinzelt beleuchtete Fenster (fenster.py), Fassadentyp {typ}
Materials = fac_{typ}_?
DebugMode = {DEBUG}
EmissiveMode = DIFFUSE_WITH_EMISSIVE
SnapToTexCoords = 1
TexCoordsSnapScale = 1.0
RoomDepth = {p['tiefe']}
ShapeChance = {p['chance']}
InteriorBaseBrightness = 0.0
InteriorVolumeAmbientBrightness = 0.0
RESOURCE_0 = txEmissive
RESOURCE_FILE_0 = fenster_{typ}.dds
"""
    cfg += f"""
[MATERIAL_ADJUSTMENT_...]
; Fensterlicht nur nachts (fenster.py); Abschnitt MUSS auf _... oder eine Zahl enden
ACTIVE = 1
DESCRIPTION = Fensterlicht nachts
MATERIALS = {', '.join(f'fac_{typ}_?' for typ in TYPEN)}
KEY_0 = ksEmissive
VALUE_0 = {LICHT}
VALUE_0_OFF = 0, 0, 0
CONDITION = NIGHT_SMOOTH
"""
    return cfg


if __name__ == "__main__":
    build()
