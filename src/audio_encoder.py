"""Encode le début de chaque enregistrement avec l'encodeur de Whisper-small (gelé, Apache 2.0). GPU conseillé.

    python src/audio_encoder.py      ->  data/processed/audio_whisper-small.npy  (700 x 3 x 750 x 768, float16)
                                         data/processed/audio_infos.csv          (secondes lues, volume)

Trois fenêtres de 30 s, soit les 90 premières secondes (environ 190 mots). Les 1500 pas de Whisper sont moyennés deux par deux.
Un appel plus court est complété par du silence, comme dans Whisper.
"""
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from numpy.lib.format import open_memmap
from transformers import WhisperFeatureExtractor, WhisperModel

from materiel import DEVICE

RACINE = Path(__file__).resolve().parent.parent
SORTIES = RACINE / "data" / "processed"
FENETRES, SR = 3, 16000


def lire(call):
    """90 premières secondes en mono 16 kHz, et durée réellement lue."""
    with sf.SoundFile(RACINE / "data" / "raw" / "kaggle" / "911_recordings" / f"{call}.mp3") as f:
        x, sr = f.read(int(30 * FENETRES * f.samplerate), dtype="float32", always_2d=True), f.samplerate
    x = soxr.resample(x.mean(1), sr, SR)[:30 * FENETRES * SR]
    s = len(x) / SR
    return np.pad(x, (0, 30 * FENETRES * SR - len(x))), s


if __name__ == "__main__":
    d = RACINE / "models" / "whisper-small"
    appels = [json.loads(l)["call"] for l in open(SORTIES / "appels.jsonl", encoding="utf-8")]
    fe = WhisperFeatureExtractor.from_pretrained(d)
    enc = WhisperModel.from_pretrained(d, dtype=torch.float32, attn_implementation="sdpa").encoder.to(DEVICE).eval()
    V = open_memmap(SORTIES / "audio_whisper-small.npy", mode="w+", dtype=np.float16, shape=(len(appels), FENETRES, 750, 768))
    infos, t0 = [], time.time()

    def preparer(c):
        try:
            x, s = lire(c)
        except Exception as e:
            print(c, "illisible :", type(e).__name__, flush=True)
            x, s = np.zeros(30 * FENETRES * SR, dtype=np.float32), 0.0
        return s, float(np.sqrt((x ** 2).mean())), fe(list(x.reshape(FENETRES, -1)), sampling_rate=SR, return_tensors="pt")["input_features"]

    with ThreadPoolExecutor(4) as ex:
        for i, (s, rms, mel) in enumerate(ex.map(preparer, appels)):
            with torch.no_grad():  # fp32 : en fp16, certaines cartes donnent des NaN dès le premier appel
                h = enc(mel.to(DEVICE)).last_hidden_state.float()
            assert torch.isfinite(h).all(), appels[i]
            V[i] = h.reshape(FENETRES, 750, 2, 768).mean(2).half().cpu().numpy()
            infos.append((appels[i], round(s, 1), round(rms, 5)))
            if (i + 1) % 50 == 0:
                print(i + 1, f"{time.time() - t0:.0f} s", flush=True)
    V.flush()
    with open(SORTIES / "audio_infos.csv", "w", encoding="utf-8", newline="") as h:
        csv.writer(h).writerows([("call", "secondes", "volume"), *infos])
    print("écrit", V.shape, flush=True)
