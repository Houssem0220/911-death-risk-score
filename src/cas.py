"""Étude de cas sur l'appel ENTIER : chronologie du son et de la transcription, pour quelques appels.

    python src/cas.py --appels call_694,call_270,call_436,call_96
        -> data/processed/cas/<call>.npz   (fenêtres de 10 s toutes les 2 s, trames de 50 ms)
           data/processed/cas/<call>.json  (segments Whisper horodatés, avec leur confiance, et mots horodatés)
    python src/trous.py                     le tableau des « trous » de ces appels

Modèles : Whisper large-v3 du paquet openai-whisper (MIT ; poids téléchargés et vérifiés par le paquet dans
models/openai-whisper), AST AudioSet (BSD-3), CLAP laion/clap-htsat-unfused (Apache 2.0). GPU conseillé.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from materiel import DEVICE, MODELES, autocast, modele

RACINE = Path(__file__).resolve().parent.parent
AUDIO = RACINE / "data" / "raw" / "kaggle" / "911_recordings"
SORTIE = RACINE / "data" / "processed" / "cas"
SR, LARG, PAS, TRAME = 16000, 10, 2, 800
QUESTIONS = ["a person moaning in pain", "someone groaning", "a person gasping for breath", "loud labored breathing",
             "snoring or gurgling breathing", "a person who cannot speak", "silence on a phone line", "a person speaking calmly",
             "a person screaming", "a person crying and sobbing", "a gunshot", "a person shouting", "a siren",
             "a dispatcher asking questions with no answer", "an elderly woman talking on the phone"]


def etudier(appels):
    import librosa
    import soundfile as sf
    import soxr
    import torch
    import whisper
    from transformers import ASTFeatureExtractor, ASTForAudioClassification, ClapModel, ClapProcessor

    sons = {}
    for c in appels:
        x, sr = sf.read(AUDIO / f"{c}.mp3", dtype="float32", always_2d=True)
        sons[c] = np.clip(soxr.resample(x.mean(1), sr, SR), -1, 1).astype(np.float32)

    def hauteur(x):
        f0, _, pv = librosa.pyin(x, fmin=65, fmax=600, sr=SR, frame_length=2048, hop_length=TRAME, center=True)
        return f0, pv

    ex = ThreadPoolExecutor(4)
    pitch = {c: ex.submit(hauteur, x) for c, x in sons.items()}  # sur le CPU pendant que la carte travaille
    wm = whisper.load_model("large-v3", download_root=str(MODELES / "openai-whisper"), device=DEVICE)
    fa = ASTFeatureExtractor.from_pretrained(modele("ast"))
    ma = ASTForAudioClassification.from_pretrained(modele("ast")).to(DEVICE).eval()
    pc = ClapProcessor.from_pretrained(modele("clap"))
    mc = ClapModel.from_pretrained(modele("clap")).to(DEVICE).eval()
    with torch.no_grad():
        t = mc.get_text_features(**{k: v.to(DEVICE) for k, v in pc(text=QUESTIONS, return_tensors="pt", padding=True).items()})
        t = torch.nn.functional.normalize(getattr(t, "pooler_output", t).float(), dim=-1)
    R = {}
    for c, x in sons.items():
        tr = wm.transcribe(x, language="en", word_timestamps=True, fp16=DEVICE == "cuda")
        segs = [{k: s[k] for k in ("start", "end", "text", "avg_logprob", "no_speech_prob", "compression_ratio")} for s in tr["segments"]]
        mots = [(w["start"], w["end"], w["word"], w.get("probability", float("nan"))) for s in tr["segments"] for w in s.get("words", [])]
        debuts = list(range(0, max(1, int(len(x) / SR) - LARG + 1), PAS))
        A, E = [], []
        for k in range(0, len(debuts), 32):
            fen = [x[s * SR:(s + LARG) * SR] for s in debuts[k:k + 32]]
            with torch.no_grad(), autocast(torch.float16):
                a = fa(fen, sampling_rate=SR, return_tensors="pt")
                A.append(torch.sigmoid(ma(**{q: v.to(DEVICE) for q, v in a.items()}).logits.float()).cpu())
                cc = pc(audio=[soxr.resample(w, SR, 48000) for w in fen], sampling_rate=48000, return_tensors="pt")
                e = mc.get_audio_features(**{q: v.to(DEVICE) for q, v in cc.items()})
                E.append(torch.nn.functional.normalize(getattr(e, "pooler_output", e).float(), dim=-1).cpu())
        A, E = torch.cat(A).numpy(), torch.cat(E)
        f0, pv = pitch[c].result()
        n = len(x) // TRAME
        rms = np.sqrt(np.add.reduceat(x[:n * TRAME] ** 2, np.arange(0, n * TRAME, TRAME)) / TRAME)
        R[c] = {"debuts": np.array(debuts, np.float32), "ast": A.astype(np.float16), "clap": (E @ t.cpu().T).numpy().astype(np.float32),
                "rms": rms.astype(np.float32), "f0": f0[:n].astype(np.float32), "voix": pv[:n].astype(np.float32),
                "duree": np.float32(len(x) / SR), "segments": segs, "mots": mots}
        print(c, f"{len(x) / SR:.0f} s, {len(segs)} passages", flush=True)
    labels = [ma.config.id2label[k] for k in range(527)]
    return R, labels


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--appels", default="call_694,call_270,call_436,call_96")
    a = ap.parse_args()
    SORTIE.mkdir(parents=True, exist_ok=True)
    R, labels = etudier(a.appels.split(","))
    for c, r in R.items():
        json.dump({"segments": r.pop("segments"), "mots": r.pop("mots")}, open(SORTIE / f"{c}.json", "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        np.savez_compressed(SORTIE / f"{c}.npz", **r, labels=np.array(labels, dtype=str), questions=np.array(QUESTIONS, dtype=str))
