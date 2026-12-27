"""Le son sans les mots : signaux acoustiques de l'appel entier. Aucune transcription, aucune étiquette. GPU conseillé.

    python src/son_acoustique.py modeles                 écrit data/processed/son_seul/calcul/acoustique/infos.json
    python src/son_acoustique.py extraire [--appels a,b]   ->  data/processed/son_seul/calcul/acoustique/<appel>.npz
                                                         (1/7 d'A100 et 4 cœurs : environ 39 fois le temps réel)
    python src/son_acoustique_evaluer.py                  les AUC, sans GPU

Chaque appel est décodé comme pour Whisper (son_seul.lire_pyav : PyAV, mono 16 kHz), puis coupé en fenêtres de 10 s
qui ne se chevauchent pas (0, 10, 20 s...). La dernière fenêtre est gardée si elle dure au moins 2 s. Par fenêtre :

  egemaps  88 mesures eGeMAPSv02 (opensmile, fonctionnelles) : hauteur, intensité, jitter, shimmer, rapport
           harmoniques sur bruit, formants, pente spectrale, segments voisés et non voisés (pauses)
  ast      probabilités des 527 classes AudioSet (MIT/ast-finetuned-audioset, BSD-3) : respiration, halètement,
           ronflement, sifflement, gémissement, cris, pleurs, coups de feu, sirène...
  clap     plongement audio CLAP normalisé (laion/clap-htsat-unfused, Apache 2.0) ; les 30 questions de sons.py
           sont encodées une fois (infos.json) et posées sans GPU (son_acoustique_evaluer.py)
  wavlm    moyenne des états cachés de WavLM-large (microsoft/wavlm-large, MIT), couches 6, 12, 18 et 24
  emo      activation, dominance, valence, et le vecteur moyen du modèle d'émotion de la voix
           (audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim, CC-BY-NC-SA 4.0, usage de recherche)

et pour l'appel entier : egemaps_appel, les 88 mesures sur tout l'enregistrement (pauses longues comprises).
Les fenêtres permettent ensuite les lectures « pendant l'appel » (seules les fenêtres finies avant t).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import son_seul as S
from materiel import DEVICE, autocast, modele
from telecharger_modeles import LISTE

SR, LARG, MIN_DERNIERE = 16000, 10, 2
SORTIE = S.DATA / "acoustique"
AST, CLAP = "MIT/ast-finetuned-audioset-10-10-0.4593", "laion/clap-htsat-unfused"
WAVLM, EMO = "microsoft/wavlm-large", "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
COUCHES = (6, 12, 18, 24)
LOCAL = {AST: "ast", CLAP: "clap", WAVLM: "wavlm-large", EMO: "emotion"}  # dossiers models/<nom>


def local(m):
    return str(modele(LOCAL[m]))
LOT = int(os.environ.get("ACOU_LOT", 16))
# les mêmes questions que src/sons.py (fixées avant tout résultat)
QUESTIONS = [
    "a gunshot", "gunfire and shots", "a person screaming", "a woman screaming in panic", "a man yelling angrily",
    "a person crying and sobbing", "a person gasping for breath", "loud labored breathing", "snoring or gurgling breathing",
    "a person moaning in pain", "someone groaning", "a person coughing", "silence on a phone line",
    "a calm conversation on the phone", "a person speaking calmly", "a person shouting", "a siren", "a dog barking",
    "a baby crying", "a television in the background", "someone counting out loud", "chest compressions",
    "a crowd of people", "glass breaking", "a car crash", "banging on a door", "a fire alarm", "fire crackling",
    "a person whispering", "a person who cannot speak",
]


def journal(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# CPU : décodage et eGeMAPS (processus séparés)
# ---------------------------------------------------------------------------------------------------------------------
_SMILE = None


def preparer(c):
    """(appel, signal mono 16 kHz, débuts des fenêtres, eGeMAPS par fenêtre, eGeMAPS de l'appel)."""
    global _SMILE
    import opensmile

    if _SMILE is None:
        _SMILE = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals,
                                 num_workers=1)
    try:
        x = S.lire_pyav(c)
    except Exception:  # call_239 (QuickTime) : le repli de son_seul.lire
        x = S.lire(c)
    x = np.clip(x, -1, 1).astype(np.float32)
    debuts = [d for d in range(0, max(1, len(x) // SR), LARG) if len(x) - d * SR >= MIN_DERNIERE * SR] or [0]
    g = np.stack([_SMILE.process_signal(x[d * SR:(d + LARG) * SR], SR).values[0] for d in debuts]).astype(np.float32)
    ga = _SMILE.process_signal(x, SR).values[0].astype(np.float32)
    return c, x, np.array(debuts), g, ga


# ---------------------------------------------------------------------------------------------------------------------
# GPU : les quatre réseaux
# ---------------------------------------------------------------------------------------------------------------------
def modele_emotion():
    import torch
    from torch import nn
    from transformers import Wav2Vec2Model, Wav2Vec2PreTrainedModel

    class Tete(nn.Module):  # la tête de régression de la fiche du modèle
        def __init__(self, config):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        def forward(self, x):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

    class Emotion(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.wav2vec2 = Wav2Vec2Model(config)
            self.classifier = Tete(config)
            self.post_init()

        def forward(self, input_values):
            h = self.wav2vec2(input_values)[0].mean(1)
            return h, self.classifier(h)

    return Emotion


class Reseaux:
    def __init__(self):
        import torch
        from transformers import (ASTFeatureExtractor, ASTForAudioClassification, AutoFeatureExtractor, ClapModel,
                                  ClapProcessor, WavLMModel)

        self.t = torch
        d = DEVICE
        self.fa, self.ma = ASTFeatureExtractor.from_pretrained(local(AST)), ASTForAudioClassification.from_pretrained(local(AST)).to(d).eval()
        self.pc, self.mc = ClapProcessor.from_pretrained(local(CLAP)), ClapModel.from_pretrained(local(CLAP)).to(d).eval()
        self.fw, self.mw = AutoFeatureExtractor.from_pretrained(local(WAVLM)), WavLMModel.from_pretrained(local(WAVLM)).to(d).eval()
        self.fe = AutoFeatureExtractor.from_pretrained(local(EMO))
        self.me = modele_emotion().from_pretrained(local(EMO)).to(d).eval()
        # ordre des sorties du modèle d'émotion (fiche : arousal, dominance, valence)
        self.adv = [self.me.config.id2label[k] for k in range(3)] if getattr(self.me.config, "id2label", None) else None

    def lot(self, fen):
        """fen : liste de fenêtres de même longueur (pas de remplissage, donc moyennes exactes)."""
        import soxr

        t = self.t
        with t.no_grad(), autocast(t.float16):
            a = self.fa(fen, sampling_rate=SR, return_tensors="pt")
            pa = t.sigmoid(self.ma(**{k: v.to(DEVICE) for k, v in a.items()}).logits.float())
            c = self.pc(audio=[soxr.resample(w, SR, 48000) for w in fen], sampling_rate=48000, return_tensors="pt")
            e = self.mc.get_audio_features(**{k: v.to(DEVICE) for k, v in c.items()})
            e = t.nn.functional.normalize(getattr(e, "pooler_output", e).float(), dim=-1)
            w = self.fw(fen, sampling_rate=SR, return_tensors="pt")
            hs = self.mw(input_values=w["input_values"].to(DEVICE), output_hidden_states=True).hidden_states
            wl = t.stack([hs[k].float().mean(1) for k in COUCHES], 1)
            q = self.fe(fen, sampling_rate=SR, return_tensors="pt")
            he, adv = self.me(q["input_values"].to(DEVICE))
        R = {"ast": pa, "clap": e, "wavlm": wl, "emo_h": he.float(), "emo": adv.float()}
        for k, v in R.items():
            assert t.isfinite(v).all(), k
        return {k: v.cpu().numpy() for k, v in R.items()}

    def appel(self, x, debuts):
        fen = [x[d * SR:(d + LARG) * SR] for d in debuts]
        pleines = [k for k, w in enumerate(fen) if len(w) == LARG * SR]
        autres = [k for k in range(len(fen)) if k not in pleines]
        out = {}
        groupes = [pleines[i:i + LOT] for i in range(0, len(pleines), LOT)] + [[k] for k in autres]
        for g in groupes:
            r = self.lot([fen[k] for k in g])
            for k, v in r.items():
                out.setdefault(k, [None] * len(fen))
                for j, kk in enumerate(g):
                    out[k][kk] = v[j]
        return {k: np.stack(v) for k, v in out.items()}


def modeles():
    """Écrit infos.json : révisions, licences, noms des classes et
    des mesures, plongements texte des questions CLAP."""
    import opensmile
    import torch
    from transformers import ASTForAudioClassification, ClapModel, ClapProcessor

    SORTIE.mkdir(parents=True, exist_ok=True)
    I = {"modeles": {}}
    for m in (AST, CLAP, WAVLM, EMO):
        revision, licence = LISTE[LOCAL[m]][1], LISTE[LOCAL[m]][6]
        I["modeles"][m] = {"revision": revision, "licence": licence}
        journal(f"{m} {revision}")
    p, mod = ClapProcessor.from_pretrained(local(CLAP)), ClapModel.from_pretrained(local(CLAP)).eval()
    with torch.no_grad():
        t = mod.get_text_features(**p(text=QUESTIONS, return_tensors="pt", padding=True))
        t = getattr(t, "pooler_output", t)
    I["questions"] = QUESTIONS
    I["clap_textes"] = torch.nn.functional.normalize(t, dim=-1).numpy().astype(float).tolist()
    I["clap_echelle"] = float(mod.logit_scale_a.exp())
    a = ASTForAudioClassification.from_pretrained(local(AST))
    I["ast_classes"] = [a.config.id2label[k] for k in range(527)]
    sm = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
    I["egemaps"] = list(sm.feature_names)
    I["couches_wavlm"] = list(COUCHES)
    I["fenetre_s"], I["derniere_min_s"] = LARG, MIN_DERNIERE
    E = modele_emotion().from_pretrained(local(EMO))
    I["emo_sorties"] = [E.config.id2label[k] for k in range(3)] if getattr(E.config, "id2label", None) else None
    (SORTIE / "infos.json").write_text(json.dumps(I, ensure_ascii=False))
    journal(f"infos.json : sorties du modèle d'émotion {I['emo_sorties']}")


def sauver(t, **a):
    with open(t, "wb") as h:  # un nom en .tmp : np.savez ajouterait .npz à un chemin
        np.savez_compressed(h, **a)


def extraire(appels, workers):
    SORTIE.mkdir(parents=True, exist_ok=True)
    appels = appels or S.liste()
    appels = [c for c in sorted(appels, key=lambda c: -(S.AUDIO / f"{c}.mp3").stat().st_size)
              if not (SORTIE / f"{c}.npz").exists()]
    journal(f"{len(appels)} appels à traiter")
    R = Reseaux()
    t0, fait, secondes = time.time(), 0, 0.0
    import multiprocessing as mp

    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:  # pas de fork après CUDA
        en_cours, i = [], 0
        while i < len(appels) or en_cours:
            while i < len(appels) and len(en_cours) < 2 * workers:  # limite la mémoire : pas plus de 2 appels par cœur
                en_cours.append(ex.submit(preparer, appels[i]))
                i += 1
            f = en_cours.pop(0)
            c, x, debuts, g, ga = f.result()
            r = R.appel(x, debuts)
            S.ecrire_atomique(SORTIE / f"{c}.npz", lambda t: sauver(
                t, debuts=debuts, duree=np.float32(len(x) / SR), egemaps=g, egemaps_appel=ga,
                ast=r["ast"].astype(np.float16), clap=r["clap"].astype(np.float16), wavlm=r["wavlm"].astype(np.float16),
                emo_h=r["emo_h"].astype(np.float16), emo=r["emo"].astype(np.float32)))
            fait, secondes = fait + 1, secondes + len(x) / SR
            if fait % 10 == 0 or fait <= 3:
                journal(f"{fait}/{len(appels)} {c} : {len(debuts)} fenêtres ; {secondes / (time.time() - t0):.0f} x temps réel")
    journal("fin")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("etape")
    p.add_argument("--appels", default="")
    p.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 4) - 2)), help="processus de décodage")
    a = p.parse_args()
    if a.etape == "modeles":
        modeles()
    elif a.etape == "extraire":
        extraire([c for c in a.appels.split(",") if c], a.workers)
