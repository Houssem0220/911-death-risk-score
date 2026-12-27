"""Le son sans les mots ajoute-t-il quelque chose au texte ? Modèle résiduel de src/sons_residuel.py.

    python src/son_acoustique_residuel.py   (après src/son_acoustique_evaluer.py)  ->  data/processed/son_acoustique/residuel.txt

Score = log-cote du texte hors pli (fixée) + correction ; la correction est une logistique pénalisée (L2, pénalité
choisie par validation interne groupée, « pas de correction » possible) sur les log-cotes hors pli des familles
acoustiques (moyenne des 5 répétitions : chaque valeur vient de modèles qui n'ont pas vu l'appel). Elle remplace la
somme des log-cotes, prévue d'avance, qui écrase le texte (voir resultats.txt) : les modèles acoustiques donnent des
log-cotes de grande amplitude pour un signal faible. Limite connue (comme sons_residuel.py) : sur les appels
d'entraînement d'un pli, ces log-cotes viennent de modèles qui ont vu le pli de test.
"""
import sys

import numpy as np

from commun import PROCESSED, auc, charger, tirages
from comparer import ic, logit
from sons_residuel import residuel

S = PROCESSED / "son_acoustique"
JEUX = {"WavLM": ["WavLM"],
        "5 familles": ["voix (eGeMAPS)", "sons (AST)", "CLAP", "émotion (vecteur)", "WavLM"],
        "9 familles": ["durée", "voix (eGeMAPS)", "respiration (AST)", "sons (AST)", "questions (CLAP)", "CLAP",
                       "émotion (A/D/V)", "émotion (vecteur)", "WavLM"]}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    b = charger()
    y, g = b.y.values, b.groupe.values
    tir = tirages(g)
    Z = dict(np.load(S / "scores.npz"))
    lignes = []
    for ref in ("texte de notre Whisper", "texte fourni", "élève audio (son vers harrier)"):
        T = logit(Z[f"complet|{ref}"])
        a = ic(lambda i: auc(y[i], T[:, i]), tir)
        lignes.append(f"=== {ref} : AUC {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]")
        for nom, fam in JEUX.items():
            X = np.stack([logit(Z[f"complet|{f}"]).mean(0) for f in fam], 1)
            corr, lams = residuel(X, y, T, g)
            Sc = T + corr
            s = ic(lambda i: auc(y[i], Sc[:, i]), tir)
            d = ic(lambda i: auc(y[i], Sc[:, i]) - auc(y[i], T[:, i]), tir)
            lignes.append(f"  + {nom:<12} AUC {s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}]  gain {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"
                          f"  ; pas de correction choisie dans {sum(np.isinf(l) for l in lams)}/25 plis")
            print(lignes[-1], flush=True)
    (S / "residuel.txt").write_text("\n".join(lignes), encoding="utf-8")
    print("\n".join(lignes))


if __name__ == "__main__":
    main()
