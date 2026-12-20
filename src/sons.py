"""Détecteurs de sons sur les 90 premières secondes. Aucun modèle de texte n'est utilisé ici : ce que ces signaux
trouvent ne peut pas venir de la transcription.

    python src/audio_extraits.py         extraits FLAC 16 kHz des 90 premières secondes -> data/processed/audio_90s/
    python src/sons.py essai             3 appels, pour vérifier l'installation
    python src/sons.py                   -> data/processed/sons.npz        (GPU : environ 15 min ; CPU : plusieurs heures)
    python src/sons_residuel.py          ce que ces signaux ajoutent au texte

Par appel, fenêtres de 10 s qui commencent toutes les 2 s (0, 2, ..., 80 s : 41 fenêtres) :
  ast     probabilités des 527 classes AudioSet (MIT/ast-finetuned-audioset, BSD-3), (41, 527)
  clap    plongement audio CLAP normalisé (laion/clap-htsat-unfused, Apache 2.0), (41, 512) : les questions en
          langage naturel (« someone gasping for breath ») se posent ensuite sans GPU (sons_residuel.py)
et par trames de 50 ms (1800 trames) : rms (énergie), f0 (hauteur, NaN hors voix), voix (probabilité de voisement, pYIN).
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from materiel import DEVICE, autocast, modele
from telecharger_modeles import LISTE

RACINE = Path(__file__).resolve().parent.parent
EXTRAITS = RACINE / "data" / "processed" / "audio_90s"
SR, DUREE, LARG, PAS, TRAME = 16000, 90, 10, 2, 800
DEBUTS = list(range(0, DUREE - LARG + 1, PAS))  # 41 fenêtres
QUESTIONS = [
    "a gunshot", "gunfire and shots", "a person screaming", "a woman screaming in panic", "a man yelling angrily",
    "a person crying and sobbing", "a person gasping for breath", "loud labored breathing", "snoring or gurgling breathing",
    "a person moaning in pain", "someone groaning", "a person coughing", "silence on a phone line",
    "a calm conversation on the phone", "a person speaking calmly", "a person shouting", "a siren", "a dog barking",
    "a baby crying", "a television in the background", "someone counting out loud", "chest compressions",
    "a crowd of people", "glass breaking", "a car crash", "banging on a door", "a fire alarm", "fire crackling",
    "a person whispering", "a person who cannot speak",
]


def charger():
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification, ClapModel, ClapProcessor

    fa = ASTFeatureExtractor.from_pretrained(modele("ast"))
    ma = ASTForAudioClassification.from_pretrained(modele("ast")).to(DEVICE).eval()
    pc = ClapProcessor.from_pretrained(modele("clap"))
    mc = ClapModel.from_pretrained(modele("clap")).to(DEVICE).eval()
    return torch, fa, ma, pc, mc


def textes_clap(torch, pc, mc):
    """Plongements texte normalisés des questions CLAP, et l'échelle du modèle."""
    with torch.no_grad():
        t = mc.get_text_features(**{k: v.to(DEVICE) for k, v in pc(text=QUESTIONS, return_tensors="pt", padding=True).items()})
        t = getattr(t, "pooler_output", t)
    return torch.nn.functional.normalize(t.float(), dim=-1).cpu().numpy().astype(np.float32), float(mc.logit_scale_a.exp())


def traiter(appels, M):
    import librosa
    import soundfile as sf
    import soxr

    torch, fa, ma, pc, mc = M
    n, F = len(appels), DUREE * SR // TRAME
    R = {"ast": np.zeros((n, len(DEBUTS), 527), np.float16), "clap": np.zeros((n, len(DEBUTS), 512), np.float16),
         "rms": np.zeros((n, F), np.float32), "f0": np.full((n, F), np.nan, np.float16),
         "voix": np.zeros((n, F), np.float16), "duree": np.zeros(n, np.float32)}

    def lire(c):
        x, sr = sf.read(EXTRAITS / f"{c}.flac", dtype="float32")
        assert sr == SR and x.ndim == 1
        f0, _, pv = librosa.pyin(x, fmin=65, fmax=600, sr=SR, frame_length=2048, hop_length=TRAME, center=True)
        return x, f0, pv

    with ThreadPoolExecutor(4) as ex:  # pYIN sur le CPU pendant que la carte travaille
        for i, (x, f0, pv) in enumerate(ex.map(lire, appels)):
            R["duree"][i] = len(x) / SR
            xp = np.pad(x, (0, DUREE * SR - len(x)))
            rms = np.sqrt(np.add.reduceat(xp ** 2, np.arange(0, len(xp), TRAME)) / TRAME)
            R["rms"][i] = rms[:F]
            m = min(F, len(f0))
            R["f0"][i, :m], R["voix"][i, :m] = f0[:m], pv[:m]
            fen = [x[s * SR:(s + LARG) * SR] for s in DEBUTS if s * SR < len(x)]  # fenêtres qui commencent dans l'appel
            with torch.no_grad(), autocast(torch.float16):
                a = fa(fen, sampling_rate=SR, return_tensors="pt")
                pa = torch.sigmoid(ma(**{k: v.to(DEVICE) for k, v in a.items()}).logits.float())
                c = pc(audio=[soxr.resample(w, SR, 48000) for w in fen], sampling_rate=48000, return_tensors="pt")
                e = mc.get_audio_features(**{k: v.to(DEVICE) for k, v in c.items()})
                e = torch.nn.functional.normalize(getattr(e, "pooler_output", e).float(), dim=-1)
            assert torch.isfinite(pa).all() and torch.isfinite(e).all(), appels[i]
            R["ast"][i, :len(fen)] = pa.cpu().numpy()
            R["clap"][i, :len(fen)] = e.cpu().numpy()
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{n}", flush=True)
    R["labels"] = np.array([ma.config.id2label[k] for k in range(527)], dtype=str)
    R["appels"] = np.array(appels, dtype=str)
    return R


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    appels = sorted(p.stem for p in EXTRAITS.glob("*.flac"))
    assert appels, f"aucun extrait dans {EXTRAITS} : lancer d'abord src/audio_extraits.py"
    M = charger()
    if sys.argv[1:] == ["essai"]:
        R = traiter(appels[:3], M)
        print({k: (v.shape, v.dtype) for k, v in R.items()})
        top = np.argsort(-R["ast"][0].max(0))[:8]
        print(appels[0], [(R["labels"][k], round(float(R["ast"][0, :, k].max()), 2)) for k in top])
        sys.exit()
    R = traiter(appels, M)
    R["textes"], echelle = textes_clap(*M[:1], M[3], M[4])
    R["questions"], R["echelle"] = np.array(QUESTIONS, dtype=str), np.float32(echelle)
    R["modeles"] = np.array([f"{LISTE[m][0]} {LISTE[m][1]} {LISTE[m][6]}" for m in ("ast", "clap")], dtype=str)
    np.savez_compressed(RACINE / "data" / "processed" / "sons.npz", **R)
    print("écrit", R["ast"].shape, list(R["modeles"]))
