"""Letzte Exportstufe: Korrekturen, die auf den fertigen Modellen aufsetzen. Die Reihenfolge ist fest.

1. pakete    hd_pakete.py         Pakete 17 bis 32 und Reste von 36, die früher nur an der installierten Karte steckten
2. normalen  hd_normalen.py       fehlende Normalen eintragen (alle KN5)
3. campbell  campbell_export.py   eigenes Modell, alte LoD2-Körper, Fensterlichter und Dachaufbauten raus
4. neckar    hd_neckarbaeume.py   Flussbäume raus, Wasser bei Hirschhorn, Luftbildflecken im Nordschleifenwald
5. wald      hd_waldhaenge.py     baumlose Waldflächen grün
6. b36       hd_b36.py            Brücke der B 36 über die Casterfeldstraße auf richtiger Höhe
Danach bandbruecke, schilder, emmertsgrund, campus, reichartshausen, l590, planke (planke_weg.py: Leitplanke quer über die A-6-Rampe) und zuletzt bruecken.

make_track.py ruft anwenden() auf, wenn alle Modelle im Ziel liegen, hockenheim() ist für die
Dateien der Rennlayouts gedacht und wird danach von Hand aufgerufen. Jede Stufe schreibt zuerst in einen eigenen Arbeitsordner und wird dann ins Ziel übernommen.
Die Stufen brauchen frisch exportierte Modelle: Wasser und Nordschleife dürfen nur einmal bearbeitet werden.

Probe ohne Kartenbau: python -B pipeline/hd_abschluss.py <Kopie eines Exports> <neuer Arbeitsordner>   (ändert die Kopie!)"""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from pathlib import Path
import time

import hd_export

CAMPBELL = "campbell.kn5"
CAMPBELL_BLOECKE = {(475, 5470), (477, 5470)}
# Gelände der Nordschleife samt Fernnetzen aus Paket 17, die build/nordschleife/karte nicht kennt.
# hd_neckarbaeume.py und hd_waldhaenge.py setzen darauf auf. Nach einem Neubau (bau_ns.py) Datei und Prüfsumme erneuern.
NORD = "nordschleife_gelaende.kn5"
NORD_SHA = "d824ea2dbf8832ca8690bd5c664d72da84d2a553d529df80f0fd5ace6a0ebb21"
PROZESSE = 4                                               # Speicher: Ost-Blöcke höchstens vier


def add(names, blocks):
    """Modellliste eines Layouts ergänzen. campbell.kn5 entsteht erst in anwenden()."""
    if CAMPBELL_BLOECKE <= set(blocks) and CAMPBELL not in names:
        names.append(CAMPBELL)


def _uebernehmen(ordner, dst):
    dateien = sorted(ordner.glob("*.kn5"))

    def eine(f):
        hd_export.copy(f, dst / f.name)
        f.unlink()
        return f.name
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(eine, dateien))


def _normale(auftrag):
    import hd_normalen
    import kn5_read
    quelle, ziel = map(Path, auftrag)
    _, mats, meshes, _ = kn5_read.read(quelle)
    neu, _ = hd_normalen.flicken(quelle.read_bytes(), meshes, mats)
    if neu is not None:
        ziel.write_bytes(neu)


def normalen(dst, arbeit, namen=None, procs=PROZESSE):
    dst, ordner = Path(dst), Path(arbeit) / "normalen"
    ordner.mkdir(parents=True)
    namen = sorted(f.name for f in dst.glob("*.kn5")) if namen is None else sorted(set(namen))
    with ProcessPoolExecutor(procs) as pool:
        for _ in pool.map(_normale, [(dst / n, ordner / n) for n in namen], chunksize=4):
            pass
    return _uebernehmen(ordner, dst)


def hockenheim(dst, arbeit, namen):
    """Dateien, die erst mit den Rennlayouts ins Ziel kommen."""
    import hd_pakete
    dst, ordner = Path(dst), Path(arbeit) / "pakete"
    ordner.mkdir(parents=True)
    hd_pakete.hockenheim(dst, ordner)
    import hd_bruecken
    hd_bruecken.zusatz(dst, ordner)
    geaendert = _uebernehmen(ordner, dst)
    hd_bruecken.listen(dst)
    return geaendert, normalen(dst, arbeit, sorted(set(namen) | set(geaendert)))      # das Paketmodell ist älter als die Normalen


def _campbell(dst, ordner):
    import campbell_export
    campbell_export.modell(dst, ordner)
    print("  Campbell entfernt", campbell_export.koerper(dst, ordner), campbell_export.lichter(dst, ordner), flush=True)


def _wald(dst, ordner, originale, procs):
    import hd_waldhaenge as wald
    listen = ordner / "baeume"
    listen.mkdir()
    wald.baeume(dst, listen)
    if (dst / NORD).is_file():
        wald.nord(dst / NORD, ordner / NORD, listen)
    auftrag = [(dst, ordner, n[:-4], p, listen) for n, p in sorted(originale.items()) if (dst / n).is_file()]
    with ProcessPoolExecutor(procs) as pool:
        ohne = [x["block"] for x in pool.map(wald.block, auftrag) if x.get("grund")]
    if ohne:
        raise ValueError(f"Waldhänge ohne Originalbild: {ohne[:5]}")


def nordgelaende(dst):
    from config import BUILD
    from paket78 import digest
    quelle = BUILD / "abschluss" / NORD
    if digest(quelle) != NORD_SHA:
        raise ValueError(f"Quelle geändert: {quelle}")
    hd_export.copy(quelle, dst / NORD)


def anwenden(dst, arbeit, originale, procs=PROZESSE):
    """originale: {block_E_N.kn5: Rohblock vor Paket 12}. -> {Stufe: geänderte Dateien}"""
    import hd_neckarbaeume
    import hd_pakete
    dst, arbeit = Path(dst).resolve(), Path(arbeit)
    arbeit.mkdir(parents=True, exist_ok=False)
    bericht = {}

    def stufe(name, lauf):
        t = time.monotonic()
        ordner = arbeit / name
        if name == "normalen":
            fertig = normalen(dst, arbeit, procs=procs)
        else:
            ordner.mkdir()
            lauf(ordner)
            fertig = _uebernehmen(ordner, dst)
        bericht[name] = dict(dateien=fertig, dauer_s=round(time.monotonic() - t, 1))
        print(f"Abschluss {name}: {len(fertig)} Dateien, {bericht[name]['dauer_s']} s", flush=True)
    if (dst / NORD).is_file():
        nordgelaende(dst)
    stufe("pakete", lambda o: hd_pakete.anwenden(dst, o, procs))
    stufe("normalen", None)
    if all((dst / f"block_{e}_{n}.kn5").is_file() for e, n in CAMPBELL_BLOECKE):
        stufe("campbell", lambda o: _campbell(dst, o))
    was = [w for w, n in (("wasser", ("neckar_water",)), ("baeume", ("neckar_water", "trees", "trees_ext")),
                          ("nord", ("nordschleife_gelaende",))) if all((dst / f"{x}.kn5").is_file() for x in n)]
    stufe("neckar", lambda o: hd_neckarbaeume.anwenden(dst, o, was))
    stufe("wald", lambda o: _wald(dst, o, originale, procs))
    if (dst / "block_463_5476.kn5").is_file():
        import hd_b36
        stufe("b36", lambda o: hd_b36.anwenden(dst, o))
        import hd_bandbruecke      # Kohle-Bandbrücke über der Straße Rheinfähre anheben statt Klotz bis zum Boden
        stufe("bandbruecke", lambda o: hd_bandbruecke.anwenden(dst, o))
    if (dst / "signs.kn5").is_file():
        import hd_schilder      # Wegweiser aus der Fahrbahn rücken (an paket78/schilder/nav_signs.json gebunden)
        stufe("schilder", lambda o: hd_schilder.anwenden(dst, o))
    import hd_emmertsgrund      # Wohnstraßen und Häuser in Emmertsgrund und Boxberg, blendet Altes in 20 Modellen aus
    if (dst / "block_477_5468.kn5").is_file():
        stufe("emmertsgrund", lambda o: hd_emmertsgrund.anwenden(dst, o))
        hd_emmertsgrund.listen(dst)
        for datei, f in (("extension/ext_config.ini", hd_emmertsgrund.ext_config),
                         ("teleports_csp_extra_options.ini", hd_emmertsgrund.teleports)):      # hängen nur einmal an
            if (dst / datei).is_file():
                (dst / datei).write_bytes(f((dst / datei).read_bytes().decode("utf-8")).encode("utf-8"))
    import hd_campus      # Klinik Speyererhof, Max-Planck-Institut und EMBL, gleiches Verfahren wie Emmertsgrund
    if (dst / "block_479_5470.kn5").is_file():
        stufe("campus", lambda o: hd_campus.anwenden(dst, o))
        hd_campus.listen(dst)
        for datei, f in (("extension/ext_config.ini", hd_campus.ext_config), ("teleports_csp_extra_options.ini", hd_campus.teleports)):
            if (dst / datei).is_file():
                (dst / datei).write_bytes(f((dst / datei).read_bytes().decode("utf-8")).encode("utf-8"))
    import hd_reichartshausen      # 85 Ortsstraßen in Reichartshausen, gleiches Verfahren wie Emmertsgrund, nur Layout komplett
    if (dst / "block_495_5466.kn5").is_file():
        stufe("reichartshausen", lambda o: hd_reichartshausen.anwenden(dst, o))
        hd_reichartshausen.listen(dst)
        for datei, f in (("extension/ext_config.ini", hd_reichartshausen.ext_config), ("teleports_csp_extra_options.ini", hd_reichartshausen.teleports)):
            if (dst / datei).is_file():
                (dst / datei).write_bytes(f((dst / datei).read_bytes().decode("utf-8")).encode("utf-8"))
    import hd_l590      # Einmündungen der L 590, neue Dreiecke in den vorhandenen Netzen, kein Zusatzmodell
    if (dst / "block_497_5466.kn5").is_file():
        stufe("l590", lambda o: hd_l590.anwenden(dst, o))
        if (dst / "extension/ext_config.ini").is_file():
            (dst / "extension/ext_config.ini").write_bytes(hd_l590.ext_config((dst / "extension/ext_config.ini").read_bytes().decode("utf-8")).encode("utf-8"))
    if (dst / "motorway_details.kn5").is_file():
        import planke_weg      # zwei OSM-Planken einer Überführung, die der Karte fehlt, standen quer über der A-6-Rampe bei Hockenheim
        stufe("planke", lambda o: planke_weg.anwenden(dst, o))
    import hd_bruecken      # immer zuletzt, setzt auf allen anderen Stufen auf
    stufe("bruecken", lambda o: hd_bruecken.anwenden(dst, o, procs=procs))
    hd_bruecken.listen(dst)
    return bericht


if __name__ == "__main__":
    import sys
    from config import AC_ROOT, BUILD
    ziel = Path(sys.argv[1]).resolve()
    if ziel.is_relative_to(Path(AC_ROOT).resolve()):
        raise SystemExit("Nur für Kopien, nicht für die installierte Karte")
    b = anwenden(ziel, sys.argv[2], {p.name: p for p in (BUILD / "kn5").glob("block_*.kn5")}, procs=6)
    (Path(sys.argv[2]) / "abschluss.json").write_text(json.dumps(b, indent=2), encoding="utf-8")
