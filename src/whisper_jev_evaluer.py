"""Whisper-Jev évalué : le son seul (sans transcription) prédit-il le décès, et ajoute-t-il quelque chose au texte ?

    python src/whisper_jev_evaluer.py      (CPU, quelques minutes)  ->  tableau à l'écran

Entrées : data/processed/whisper_jev.npz (src/whisper_jev.py plis 5), bert_100.npy et bert_200.npy (texte, 100 mots
à 30 et 60 s, 200 mots à 90 s), audio_infos.csv. Facultatives : audio_whisper-small.npy (ligne de base « encodeur
moyenné », 2,4 Go, recalculée par src/audio_encoder.py) et les mp3 (contrôle : le format du fichier trahit-il l'issue ?).

Whisper-Jev : réponse « oui » à la question « deces_reel », hors pli (5 plis de la répétition 0). Texte : régression du
projet (comparer.NOMBRES), 25 plis, probabilités moyennées sur les 5 répétitions. Combinaison : somme des log-cotes.
IC 95 % : 1000 tirages d'événements entiers (commun.tirages).
"""
import sys

import numpy as np
import pandas as pd

from commun import PROCESSED, RAW, auc, auc_intra, charger, tirages
from comparer import NOMBRES, hors_pli, ic


def L(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    b = charger()
    y, g, t = b.y.values, b.groupe.values, b.type.values
    tir = tirages(g)
    Z = np.load(PROCESSED / "whisper_jev.npz")
    bert = {n: hors_pli(NOMBRES, np.load(PROCESSED / f"bert_{n}.npy"), y, g).mean(0) for n in (100, 200)}
    V = PROCESSED / "audio_whisper-small.npy"
    V = np.load(V, mmap_mode="r") if V.exists() else None
    lignes = [f"{'':10s} {'Whisper-Jev [IC 95 %]':>24s} {'intra-type':>10s} {'encodeur moyenné':>16s} "
              f"{'texte':>6s} {'texte + son':>11s} {'gain [IC 95 %]':>26s}"]
    for k, n in ((1, 100), (2, 100), (3, 200)):
        a = Z[f"complet|{k}|deces_reel"][:, 0]
        r = ic(lambda i: auc(y[i], a[i]), tir)
        d = ic(lambda i: auc(y[i], L(a[i]) + L(bert[n][i])) - auc(y[i], bert[n][i]), tir)
        enc = ""
        if V is not None:  # moyenne et écart-type des mêmes états de l'encodeur, sur les k premières fenêtres de 30 s
            X = np.stack([np.concatenate([v.mean(0), v.std(0)]) for v in
                          (np.asarray(V[j, :k], dtype=np.float32).reshape(-1, V.shape[-1]) for j in range(len(y)))])
            enc = f"{auc(y, hors_pli(NOMBRES, X, y, g).mean(0)):.3f}"
        lignes.append(f"{30 * k:>3d} s     {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]   {auc_intra(y, a, t):10.3f} {enc:>16s} "
                      f"{auc(y, bert[n]):6.3f} {auc(y, L(a) + L(bert[n])):11.3f}   {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
    lignes.append(f"issue, modèle appris sans 3 questions, 90 s : {auc(y, Z['sans3|3|deces_reel'][:, 0]):.3f}")
    audio = RAW / "kaggle" / "911_recordings"
    if audio.exists():  # contrôle : durée, débit binaire et fréquence d'échantillonnage du fichier
        from mutagen.mp3 import MP3

        F = []
        for c in b.call:
            try:
                i = MP3(audio / f"{c}.mp3").info
                F.append((i.length, i.bitrate, i.sample_rate))
            except Exception:
                F.append((np.nan, np.nan, np.nan))
        F = pd.DataFrame(F, columns=["durée", "débit binaire", "fréquence d'échantillonnage"])
        ok = F.notna().all(1).values
        lignes.append("format du fichier, AUC de chaque caractéristique seule : "
                      + ", ".join(f"{c} {auc(y[ok], F[c].values[ok]):.3f}" for c in F))
    print("\n".join(lignes))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
