"""Coupe les 90 premières secondes de chaque appel, en mono 16 kHz, et les écrit en FLAC (sans perte, environ 2 fois
plus petit qu'en PCM brut). Ces extraits servent aux détecteurs de sons (src/sons.py). CPU seulement.

    python src/audio_extraits.py
        ->  data/processed/audio_90s/<call>.flac   (pas de complément par du silence : la vraie durée est gardée)
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

RACINE = Path(__file__).resolve().parent.parent
SORTIE = RACINE / "data" / "processed" / "audio_90s"
SR, DUREE = 16000, 90


def extraire(call):
    cible = SORTIE / f"{call}.flac"
    if cible.exists():
        return call, "déjà fait"
    try:
        with sf.SoundFile(RACINE / "data" / "raw" / "kaggle" / "911_recordings" / f"{call}.mp3") as f:
            x, sr = f.read(int(DUREE * f.samplerate), dtype="float32", always_2d=True), f.samplerate
    except Exception as e:
        return call, f"illisible ({type(e).__name__})"
    x = soxr.resample(x.mean(1), sr, SR)[:DUREE * SR]
    if len(x) == 0:
        return call, "vide"
    sf.write(cible, np.clip(x, -1, 1), SR, subtype="PCM_16")
    return call, f"{len(x) / SR:.1f} s"


if __name__ == "__main__":
    SORTIE.mkdir(exist_ok=True)
    appels = [json.loads(l)["call"] for l in open(RACINE / "data" / "processed" / "appels.jsonl", encoding="utf-8")]
    with ThreadPoolExecutor(6) as ex:
        etats = list(ex.map(extraire, appels))
    print(len(etats), "appels ;", [e for e in etats if not e[1].endswith(" s") and e[1] != "déjà fait"])
