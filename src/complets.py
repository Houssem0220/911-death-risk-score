"""Signaux sur les appels ENTIERS (et non les 90 premières secondes), pour tous les appels.

    python src/complets.py --appels call_96,call_59     essai
    python src/complets.py                              tous les appels -> data/processed/complets/  (GPU conseillé,
                                                        Whisper large-v3 sur chaque appel entier ; reprise possible)

Par appel, dans data/processed/complets/ :
  <call>.json  segments Whisper large-v3 horodatés (texte, confiance, probabilité « pas de parole », taux de compression)
               et mots horodatés ; passages de parole selon Silero VAD (intégré à faster-whisper), à trois seuils
  <call>.npz   AST AudioSet (527 classes, log-cote) sur des fenêtres de 10 s toutes les 4 s ; énergie par 50 ms
Un appel déjà écrit est sauté. Modèles : Whisper large-v3 via faster-whisper (MIT), AST (BSD-3).
Sert à src/guidage.py (les trous) et, pour la transcription, à src/son_seul.py (lectures en secondes, élève).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from materiel import DEVICE, autocast, modele, type_calcul_whisper, whisper_rapide

RACINE = Path(__file__).resolve().parent.parent
AUDIO = RACINE / "data" / "raw" / "kaggle" / "911_recordings"
SORTIE = RACINE / "data" / "processed" / "complets"
SR, LARG, PAS, TRAME = 16000, 10, 4, 800


class Extracteur:
    def __init__(self):
        import torch
        from faster_whisper import WhisperModel
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        self.torch = torch
        self.whisper = WhisperModel(whisper_rapide("large-v3"), device=DEVICE, compute_type=type_calcul_whisper())
        self.fa = ASTFeatureExtractor.from_pretrained(modele("ast"))
        self.ast = ASTForAudioClassification.from_pretrained(modele("ast")).to(DEVICE).eval()

    def traiter(self, c):
        import soundfile as sf
        import soxr
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        if (SORTIE / f"{c}.npz").exists():
            return f"{c} déjà fait"
        try:
            x, sr = sf.read(AUDIO / f"{c}.mp3", dtype="float32", always_2d=True)
        except Exception as e:
            return f"{c} illisible ({type(e).__name__})"
        x = np.clip(soxr.resample(x.mean(1), sr, SR), -1, 1).astype(np.float32)
        segs, _ = self.whisper.transcribe(x, language="en", word_timestamps=True)
        S, M = [], []
        for s in segs:
            S.append({"start": s.start, "end": s.end, "text": s.text, "avg_logprob": s.avg_logprob,
                      "no_speech_prob": s.no_speech_prob, "compression_ratio": s.compression_ratio})
            M += [(w.start, w.end, w.word, w.probability) for w in (s.words or [])]
        parole = {}  # sur ces lignes téléphoniques le seuil par défaut (0.5) rate de la parole : trois seuils, choix ensuite
        for seuil in (0.5, 0.3, 0.15):
            vad = get_speech_timestamps(x, VadOptions(threshold=seuil, min_silence_duration_ms=300, speech_pad_ms=100))
            parole[str(seuil)] = [(v["start"] / SR, v["end"] / SR) for v in vad]
        debuts = list(range(0, max(1, int(len(x) / SR) - LARG + 1), PAS))
        torch, L = self.torch, []
        for k in range(0, len(debuts), 48):
            fen = [x[s * SR:(s + LARG) * SR] for s in debuts[k:k + 48]]
            with torch.no_grad(), autocast(torch.float16):
                a = self.fa(fen, sampling_rate=SR, return_tensors="pt")
                L.append(self.ast(**{q: v.to(DEVICE) for q, v in a.items()}).logits.float().cpu())
        L = torch.cat(L).numpy()
        assert np.isfinite(L).all(), c
        n = len(x) // TRAME
        rms = np.sqrt(np.add.reduceat(x[:n * TRAME] ** 2, np.arange(0, n * TRAME, TRAME)) / TRAME)
        SORTIE.mkdir(parents=True, exist_ok=True)
        json.dump({"segments": S, "mots": M, "parole": parole, "duree": len(x) / SR},
                  open(SORTIE / f"{c}.json", "w", encoding="utf-8"), ensure_ascii=False)
        np.savez_compressed(SORTIE / f"{c}.npz", debuts=np.array(debuts, np.float32), ast=L.astype(np.float16), rms=rms.astype(np.float32))
        return f"{c} {len(x) / SR:.0f} s, {len(S)} passages, parole VAD {sum(e - d for d, e in parole['0.3']):.0f} s (seuil 0.3)"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--appels", default="", help="liste séparée par des virgules ; par défaut tous les appels")
    a = ap.parse_args()
    if a.appels:
        liste = a.appels.split(",")
    else:  # les plus longs d'abord, pour voir tout de suite le pire cas
        liste = [json.loads(l)["call"] for l in open(RACINE / "data" / "processed" / "appels.jsonl", encoding="utf-8")]
        liste.sort(key=lambda c: -(AUDIO / f"{c}.mp3").stat().st_size if (AUDIO / f"{c}.mp3").exists() else 0)
    E = Extracteur()
    json.dump([E.ast.config.id2label[k] for k in range(527)], open(RACINE / "data" / "processed" / "ast_labels.json", "w", encoding="utf-8"))
    for c in liste:
        print(E.traiter(c), flush=True)
