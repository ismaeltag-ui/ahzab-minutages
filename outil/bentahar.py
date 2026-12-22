"""La voix d'Ibrahim Bentahar, des vidéos de sa chaîne aux tables du banc.

Le cheikh a permis de se servir de sa chaîne YouTube (@ibrahim.bentahar). Les
sons des vidéos, déjà téléchargés dans `cache/bentahar/` avec `manifeste.json`
({lecture: {sourate: [{id, s, v}]}}), deviennent un MP3 par sourate, mono
64 kbit/s, puis `quran-word-align` (Voltaro Studio, licence MIT) place les mots.

    py -m outil.bentahar sons  [hafs|warsh]   # → cache/bentahar/mp3/<lecture>/<sss>.mp3

puis `outil/aligner_mots.py bentahar bentahar-warsh` et `outil.voltaro convertir
voltaro-bentahar voltaro-bentahar-warsh`. Ne sont converties que les sourates que
`cache/bentahar/mp3/` contient. Les 4 et 6 sont publiées en morceaux : `coller`
coupe chacun à ses versets et les met bout à bout, mots compris.

    py -m outil.bentahar coller               # après l'alignement des morceaux
"""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .commun import CACHE, ecrire_json, lire_json
from .enveloppe import enveloppe

BASE = CACHE / "bentahar"
SILENCE = 600  # ms entre deux morceaux
AVANT, APRES = 350, 600  # ms gardées autour des versets d'un morceau
SR = 44100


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


def coller(s: int, lecture: str = "hafs") -> None:
    aligne = CACHE / "aligne" / "bentahar"
    son, mots, fin = [], {}, 0
    for k, m in enumerate(lire_json(BASE / "manifeste.json")[lecture][str(s)]):
        d = lire_json(aligne / f"{s:03d}-{k:02d}.json")
        p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(BASE / f"{m['id']}.m4a"), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True, check=True)
        x = np.frombuffer(p.stdout, np.int16)
        tous = [w for ws in d.values() for w in ws]
        a = 0 if k == 0 else max(0, min(w[1] for w in tous) - AVANT)
        b = min(len(x) * 1000 // SR, max(w[2] for w in tous) + APRES)
        x = x[a * SR // 1000 : b * SR // 1000].astype(np.float32)
        n = SR // 20
        x[:n] *= np.linspace(0, 1, n)
        x[-n:] *= np.linspace(1, 0, n)
        if k:
            son.append(np.zeros(SILENCE * SR // 1000, np.int16))
            fin += len(son[-1])
        decale = round(fin * 1000 / SR) - a
        for v, ws in d.items():
            assert v not in mots, (s, k, v)
            mots[v] = [[w[0], w[1] + decale, w[2] + decale, w[3]] for w in ws]
        son.append(x.astype(np.int16))
        fin += len(x)
    cible = BASE / "mp3" / lecture / f"{s:03d}.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-", "-b:a", "64k", str(cible)], input=np.concatenate(son).tobytes(), check=True)
    ecrire_json(aligne / f"{s:03d}.json", dict(sorted(mots.items(), key=lambda t: int(t[0]))))
    e = enveloppe(str(cible))
    np.save(CACHE / "enveloppe" / "bentahar" / f"{s:03d}.npy", e)
    print(s, len(mots), "versets,", fin // SR, "s,", cible.stat().st_size, "octets, durée relue", len(e) / 100)


if __name__ == "__main__":
    quoi, *reste = sys.argv[1:]
    if quoi == "sons":
        for l in reste or ["hafs", "warsh"]:
            sons(l)
    elif quoi == "coller":
        for s in map(int, reste or (4, 6)):
            coller(s)
