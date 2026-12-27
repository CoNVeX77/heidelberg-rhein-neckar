"""Probebau der Blöcke 477_5470 und 479_5470 ohne und mit den Straßen aus campus_netz.py.

    python campus_bau.py prepare ORDNER                Längsprofile mit den neuen Wegen -> ORDNER/profile.pkl
    python campus_bau.py block ORDNER ohne|mit E N     -> ORDNER/ohne|mit/block_E_N.kn5

Alles entsteht im angegebenen Ordner. build/kn5, build/gehweg_dz und data/chain_profiles.pkl werden nur gelesen.
"""
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

if __name__ == "__main__":
    import campus_netz
    import emmertsgrund_bau as B
    import emmertsgrund_netz
    emmertsgrund_netz_einbau, t = emmertsgrund_netz.einbau, time.time()

    def einbau(*a, **k):                                    # campus_netz.einbau ruft das Original
        emmertsgrund_netz.einbau = emmertsgrund_netz_einbau
        campus_netz.einbau(*a, **k)
    emmertsgrund_netz.einbau = einbau
    o = Path(sys.argv[2]).resolve()
    o.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "prepare":
        B.prepare(o)
    else:
        B.block(o, sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    print(round(time.time() - t), "s")
