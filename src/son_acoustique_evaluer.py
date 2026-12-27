"""Le son sans les mots prédit-il le décès ? Évaluation sans GPU des signaux de src/son_acoustique.py.

    python src/son_acoustique_evaluer.py   ->  data/processed/son_acoustique/resultats.txt, scores.npz

Même protocole que tout le projet (700 appels, 25 plis groupés par événement, 1000 tirages d'événements, écarts
appariés), mêmes classifieurs : comparer.NOMBRES pour les mesures choisies à la main, evaluer_embeddings.VECTEURS pour
les plongements. Tout ce qui suit est fixé avant de voir un résultat ; rien n'est re-sélectionné.

Lecture « complet » : toutes les fenêtres de 10 s ; lecture « tN » : les fenêtres finies avant N secondes.
Familles (résumé des fenêtres d'une lecture) :
  durée                 log de la durée lue (référence : ce que n'importe quel signal sonore peut refléter)
  voix (eGeMAPS)        moyenne et écart-type des 88 mesures par fenêtre ; pour l'appel complet, plus les 88 mesures
                        sur l'enregistrement entier
  respiration (AST)     moyenne et maximum des 15 classes « sons du corps en détresse » de src/trous.py
                        (respiration, halètement, ronflement, sifflement, gémissements, pleurs, cris, toux...)
  sons (AST)            moyenne et maximum des 527 classes AudioSet
  questions (CLAP)      cosinus moyen et maximal avec les 30 questions de src/sons.py
  CLAP                  plongement audio moyen (512)
  émotion (A/D/V)       activation, dominance, valence : moyenne, écart-type, minimum, maximum, fin moins début
  émotion (vecteur)     vecteur moyen du modèle d'émotion (1024)
  WavLM                 moyenne des fenêtres, couches 6, 12, 18 et 24 mises bout à bout (4096)
  tout le son           somme des log-cotes de voix, sons, CLAP, émotion (vecteur) et WavLM, sans paramètre
Puis : texte de notre Whisper (recette exacte, harrier + JEV16) plus « tout le son », somme des log-cotes.
Exploratoire, signalé comme tel : WavLM couche par couche.
"""
import json
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
from joblib import Parallel, delayed

from commun import PROCESSED, auc, charger, plis, tirages
from comparer import NOMBRES, ic, logit
from evaluer_embeddings import VECTEURS
from son_seul_evaluer import oof, sigmoide

D = PROCESSED / "son_seul" / "calcul" / "acoustique"
SORTIE = PROCESSED / "son_acoustique"
TEMPS = (60, 120, 300)
DETRESSE = ["Groan", "Gasp", "Breathing", "Wheeze", "Snoring", "Pant", "Whimper", "Crying, sobbing", "Screaming",
            "Cough", "Sigh", "Grunt", "Moan", "Whimper (dog)", "Wail, moan"]
FAMILLES = {"durée": NOMBRES, "voix (eGeMAPS)": NOMBRES, "respiration (AST)": NOMBRES, "sons (AST)": VECTEURS,
            "questions (CLAP)": NOMBRES, "CLAP": VECTEURS, "émotion (A/D/V)": NOMBRES, "émotion (vecteur)": VECTEURS,
            "WavLM": VECTEURS}
TOUT = ["voix (eGeMAPS)", "sons (AST)", "CLAP", "émotion (vecteur)", "WavLM"]


def resumer(z, I, lim):
    """Les familles d'un appel pour une lecture (lim None : appel complet)."""
    d = z["debuts"]
    fin = np.minimum(d + I["fenetre_s"], float(z["duree"]))
    s = np.ones(len(d), bool) if lim is None else (fin <= lim)
    if not s.any():
        s = np.zeros(len(d), bool)
        s[0] = True  # appel déjà commencé : au moins la première fenêtre (lue en entier seulement si elle est finie)
    f = lambda k: z[k][s].astype(np.float64)
    cl = I["ast_classes"]
    idx = [cl.index(k) for k in DETRESSE if k in cl]
    g = np.nan_to_num(f("egemaps"))
    voix = np.r_[g.mean(0), g.std(0)] if lim is not None else np.r_[g.mean(0), g.std(0), np.nan_to_num(z["egemaps_appel"])]
    a = f("ast")
    cos = f("clap") @ np.array(I["clap_textes"]).T
    e = f("emo")
    tiers = max(1, len(e) // 3)
    duree = float(z["duree"]) if lim is None else min(float(z["duree"]), lim)
    return {"durée": np.array([np.log1p(duree)]), "voix (eGeMAPS)": voix,
            "respiration (AST)": np.r_[a[:, idx].mean(0), a[:, idx].max(0)], "sons (AST)": np.r_[a.mean(0), a.max(0)],
            "questions (CLAP)": np.r_[cos.mean(0), cos.max(0)], "CLAP": f("clap").mean(0),
            "émotion (A/D/V)": np.r_[e.mean(0), e.std(0), e.min(0), e.max(0), e[-tiers:].mean(0) - e[:tiers].mean(0)],
            "émotion (vecteur)": f("emo_h").mean(0), "WavLM": f("wavlm").mean(0).reshape(-1),
            **{f"WavLM couche {k}": f("wavlm")[:, j].mean(0) for j, k in enumerate(I["couches_wavlm"])}}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    SORTIE.mkdir(parents=True, exist_ok=True)
    base = charger()
    calls, y, g = list(base.call), base.y.values, base.groupe.values
    P, tir = plis(y, g), tirages(g)
    I = json.loads((D / "infos.json").read_text(encoding="utf-8"))
    manque = [c for c in calls if not (D / f"{c}.npz").exists()]
    assert not manque, manque[:5]
    Z = [dict(np.load(D / f"{c}.npz")) for c in calls]
    print("fenêtres :", sum(len(z["debuts"]) for z in Z), flush=True)
    son = dict(np.load(PROCESSED / "son_seul" / "scores.npz"))
    texte = {"complet": son["large-v3-exact|complet|harrier + JEV16"], "fournie": son["fournie|complet|harrier + JEV16"]}
    scores, lignes = {}, [f"Modèles : {json.dumps(I['modeles'], ensure_ascii=False)}"]
    with Parallel(n_jobs=6, max_nbytes=None) as pool:
        for lec, lim in [("complet", None), *((f"t{t}", t) for t in TEMPS)]:
            R = [resumer(z, I, lim) for z in Z]
            fam = [*FAMILLES, *(f"WavLM couche {k}" for k in I["couches_wavlm"])] if lec == "complet" else list(FAMILLES)
            for nom in fam:
                X = np.stack([r[nom] for r in R])
                scores[lec, nom] = oof(FAMILLES.get(nom, VECTEURS), X, y, P, pool)
                print(lec, nom, X.shape, round(auc(y, scores[lec, nom]), 3), flush=True)
            scores[lec, "tout le son"] = sigmoide(sum(logit(scores[lec, n]) for n in TOUT))
        for lec in ("complet",):
            for nom_t, t in [("texte de notre Whisper", texte["complet"]), ("texte fourni", texte["fournie"])]:
                scores[lec, nom_t] = t
                scores[lec, f"{nom_t} + tout le son"] = sigmoide(logit(t) + logit(scores[lec, "tout le son"]))
            el = son["élève audio|complet|harrier"]
            scores[lec, "élève audio (son vers harrier)"] = el
            scores[lec, "élève audio + tout le son"] = sigmoide(logit(el) + logit(scores[lec, "tout le son"]))

        REF = {"texte de notre Whisper + tout le son": "texte de notre Whisper", "texte fourni + tout le son": "texte fourni",
               "élève audio + tout le son": "élève audio (son vers harrier)"}

        def mesure(cle):
            s = scores[cle]
            a = ic(lambda i: auc(y[i], s[:, i]), tir)
            ref = REF.get(cle[1], None if cle[1] in ("durée", *REF.values()) else "durée")
            e = None
            if ref is not None:
                r = scores[cle[0], ref]
                e = (ref, *ic(lambda i: auc(y[i], s[:, i]) - auc(y[i], r[:, i]), tir))
            return cle, a, e

        res = pool(delayed(mesure)(c) for c in scores)
    lec0 = None
    for (lec, nom), a, e in res:
        if lec != lec0:
            lignes.append(f"=== {lec}")
            lec0 = lec
        t = "" if e is None else f"   écart avec {e[0]} {e[1]:+.3f} [{e[2]:+.3f}, {e[3]:+.3f}]"
        lignes.append(f"  {nom:<34} AUC {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]{t}")
    np.savez_compressed(SORTIE / "scores.npz", **{"|".join(c): v for c, v in scores.items()})
    (SORTIE / "resultats.txt").write_text("\n".join(lignes), encoding="utf-8")
    print("\n".join(lignes))


if __name__ == "__main__":
    main()
