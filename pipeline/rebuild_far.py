"""Nur-Fern-Dateien (build/far/far_E_N.kn5, für die Layouts) einer Blockliste neu bauen.
python rebuild_far.py <Listendatei> <Prozesse>"""
import sys
from multiprocessing import Pool

import build
from config import BUILD


def job(blk):
    try:
        p = build.build_far_only(blk[0], blk[1], BUILD / "far")
        return f"{p.name} {p.stat().st_size / 1e6:.1f} MB"
    except Exception as ex:  # noqa: BLE001
        import traceback
        return f"FEHLER far_{blk[0]}_{blk[1]}: {ex}\n{traceback.format_exc()}"


if __name__ == "__main__":
    blocks = [tuple(map(int, l.split())) for l in open(sys.argv[1]) if l.strip()]
    (BUILD / "far").mkdir(exist_ok=True)
    bad = 0
    with Pool(int(sys.argv[2]), initializer=build._init_worker) as pool:
        for i, msg in enumerate(pool.imap_unordered(job, blocks), 1):
            if msg.startswith("FEHLER"):
                bad += 1
                print(msg, flush=True)
    print("FERTIG", len(blocks) - bad, "ok,", bad, "Fehler")
