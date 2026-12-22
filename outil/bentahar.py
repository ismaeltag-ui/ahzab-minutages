"""La voix d'Ibrahim Bentahar, des vidéos de sa chaîne aux tables du banc.

Le cheikh a permis de se servir de sa chaîne YouTube (@ibrahim.bentahar). Les
sons des vidéos, déjà téléchargés dans `cache/bentahar/` avec `manifeste.json`
({lecture: {sourate: [{id, s, v}]}}), deviennent un MP3 par sourate, mono
64 kbit/s, puis `quran-word-align` (Voltaro Studio, licence MIT) place les mots.

    py -m outil.bentahar sons  [hafs|warsh]   # → cache/bentahar/mp3/<lecture>/<sss>.mp3

puis `outil/aligner_mots.py bentahar bentahar-warsh` et `outil.voltaro convertir
voltaro-bentahar voltaro-bentahar-warsh`. Ne sont converties que les sourates que
le dépôt `ahzab-audio` sert : il est plein (150 Mo au plus chez jsDelivr). Les 4
et 6, publiées en morceaux, restent à couper à leurs versets et à coller.
"""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .commun import CACHE, lire_json

BASE = CACHE / "bentahar"
SILENCE = 0.6  # seconde entre deux morceaux


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def _mp3(source: Path, cible: Path) -> None:
    cible.parent.mkdir(parents=True, exist_ok=True)
    if not cible.exists():
        temp = cible.with_suffix(".tmp.mp3")
        _ffmpeg("-i", str(source), "-vn", "-map_metadata", "-1", "-ac", "1", "-ar", "44100", "-b:a", "64k", str(temp))
        temp.replace(cible)


def travaux(lecture: str) -> list[tuple[Path, Path, int, int]]:
    """(son, mp3, sourate, verset de départ) — un morceau a son propre mp3."""
    res = []
    for s, morceaux in lire_json(BASE / "manifeste.json")[lecture].items():
        for k, m in enumerate(morceaux):
            nom = f"{int(s):03d}" + (f"-{k:02d}" if len(morceaux) > 1 else "")
            res.append((BASE / f"{m['id']}.m4a", BASE / "mp3" / lecture / f"{nom}.mp3", int(s), (m["v"] or [1])[0]))
    return res


def sons(lecture: str) -> None:
    faits = [t for t in travaux(lecture) if t[0].exists()]
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda t: _mp3(t[0], t[1]), faits))
    print(lecture, len(faits), "sons sur", len(travaux(lecture)), flush=True)


if __name__ == "__main__":
    quoi, *reste = sys.argv[1:]
    if quoi == "sons":
        for l in reste or ["hafs", "warsh"]:
            sons(l)
