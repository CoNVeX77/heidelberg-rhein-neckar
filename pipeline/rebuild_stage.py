"""Baut eine Blockliste in einen EIGENEN Ordner (nicht build/kn5), z. B. zum Prüfen vor der Übernahme.

python rebuild_stage.py LISTE.txt [ZIELORDNER | --ziel LAUF] [PROZESSE] [INDEX ANZAHL]
  LISTE.txt: je Zeile "E N" (Südwestecke des 2-km-Blocks in km). INDEX/ANZAHL: nur jeden ANZAHL-ten Block ab INDEX
  (zwei Rechner: 0 2 und 1 2). Liest chain_profiles.pkl nur (kein prepare).
"""
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import build


def _job(out, blk):
    ke, kn = blk
    t0 = time.time()
    try:
        p, s = build.build_block(ke, kn, build._W["roads"], build._W["tree"], out)
        return f"{p.name}: {s}  {p.stat().st_size / 1e6:.1f} MB  {time.time() - t0:.1f}s"
    except Exception as ex:  # noqa: BLE001
        import traceback
        return f"FEHLER block_{ke}_{kn}: {ex}\n{traceback.format_exc()}"


if __name__ == "__main__":
    blocks = [tuple(map(int, ln.split())) for ln in open(sys.argv[1]) if ln.strip()]
    import os
    import hd_build_paths as shared
    standard = len(sys.argv) == 2 or sys.argv[2] == "--ziel"
    if standard:
        name = shared.run_name(sys.argv[3] if len(sys.argv) > 2 else os.getenv("HD_BUILD_RUN"))
        out = shared.start(name, shared.PC if os.name == "nt" else shared.NAS)
        sys.argv[2:4] = [str(out)]
    else:
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=True)
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    if len(sys.argv) > 5:
        blocks = blocks[int(sys.argv[4])::int(sys.argv[5])]
    shared.expected(blocks)
    fails = []
    with Pool(procs, initializer=build._init_worker) as pool:
        for i, msg in enumerate(pool.imap_unordered(partial(_job, out), blocks), 1):
            print(f"[{i}/{len(blocks)}] {msg.splitlines()[0][:170]}", flush=True)
            if msg.startswith("FEHLER"):
                fails.append(msg)
    for f in fails:
        print(f)
    print("FERTIG", len(blocks) - len(fails), "ok,", len(fails), "Fehler")

    if fails:
        raise SystemExit(1)
    if standard:
        shared.finish(out, blocks)
