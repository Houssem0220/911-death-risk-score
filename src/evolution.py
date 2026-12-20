"""Suivi du score pendant l'appel : chaque appel est relu tous les 20 mots, jusqu'au mot 400.

    python src/evolution.py bert        ->  data/processed/evolution_bert.npz      (BERT gelé, toutes les étapes)
    python src/evolution.py phrases     ->  data/processed/evolution_phrases.npz   (phrases ajoutées après 100 mots)
    python src/evolution.py harrier     ->  data/processed/evolution_harrier.npz   (harrier 0.6B, étapes repères)
    python src/evolution.py jev         ->  data/processed/evolution_jev.npz       (les 16 questions, étapes repères)
    python src/evolution.py questions   ->  data/processed/evolution_questions.csv (réponses étape par étape, 2 appels)

V : vecteurs du BERT gelé de bert_embeddings.py ; appel : indice dans appels.jsonl ; mots : nombre de mots lus.
"""
import json
import time
from pathlib import Path

import numpy as np

PAS, MAXI = 20, 400
REPERES = (40, 100, 200, 400)  # longueurs vues à l'entraînement, pour que les scores soient comparables tout au long de l'appel
PHRASES = {  # ajoutées après les 100 premiers mots, pour mesurer l'effet d'une information (et de sa négation)
    "neutre_adresse": "The house is on the corner of the street.", "neutre_ligne": "Okay, stay on the line with me.",
    "tir": "He has been shot.", "tir_non": "He has not been shot.",
    "respire_pas": "She is not breathing.", "respire_pas_non": "She is breathing normally.",
    "mort": "I think he is dead.", "mort_non": "He is not dead, he is talking to me.",
    "sang": "There is blood everywhere.", "sang_non": "There is no blood.",
    "inconscient": "He is unconscious.", "inconscient_non": "He is awake and talking.",
    "arme": "He has a gun.", "arme_non": "Nobody has a gun.",
    "rcp": "They are doing CPR.", "feu": "The house is on fire.", "vol": "My car was stolen."}


def etapes(n):
    """20, 40, ... puis la fin de l'appel (ou le mot 400)."""
    fin = min(n, MAXI)
    return [*range(PAS, fin, PAS), fin]


def debuts(textes):
    """(indice de l'appel, nombre de mots lus, début de l'appel)."""
    return [(a, k, " ".join(t.split()[:k])) for a, t in enumerate(textes) for k in etapes(len(t.split()))]


def avec_phrases(textes, mots=100):
    """(indice de l'appel, nom de la phrase, texte), pour les appels d'au moins 100 mots."""
    return [(a, nom, " ".join(t.split()[:mots]) + " " + p) for a, t in enumerate(textes) if len(t.split()) >= mots for nom, p in PHRASES.items()]


def etapes_reduites(textes, complets):
    """Étapes suivies pour les modèles plus lourds : tous les 20 mots jusqu'à 200, puis le mot 400 (ou la fin).

    complets : indices des appels suivis à toutes les étapes."""
    fin = [min(len(t.split()), MAXI) for t in textes]
    return [d for d in debuts(textes) if d[1] <= 200 or d[1] == fin[d[0]] or d[0] in complets]


def echantillon_phrases(textes, n=150):
    """Les phrases ajoutées, pour n appels tirés au hasard."""
    D = avec_phrases(textes)
    garde = set(np.random.default_rng(0).choice(sorted({d[0] for d in D}), n, replace=False).tolist())
    return [d for d in D if d[0] in garde]


def scores_hors_pli(V, appel, mots, y, groupes, jeux, Cs=np.logspace(-5, -1, 6)):
    """Note chaque ligne avec des modèles qui n'ont vu ni l'appel ni son événement.

    Entraînement sur les débuts de 40, 100, 200 et 400 mots (ou la fin de l'appel s'il est plus court).
    jeux : liste de (vecteurs, indice de l'appel). Rend, pour chaque jeu, les logits (5 répétitions x lignes).
    """
    from joblib import Parallel, delayed
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from commun import plis

    fin = np.array([mots[appel == a].max() for a in range(len(y))])
    choisi = np.isin(mots, REPERES) | (mots == fin[appel])

    def un_pli(tr, te):
        i = np.where(choisi & np.isin(appel, tr))[0]
        cv = list(GroupKFold(5).split(i, groups=groupes[appel[i]]))
        m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=Cs, cv=cv, scoring="roc_auc", max_iter=3000)).fit(V[i], y[appel[i]])
        return [(k, m.decision_function(X[k])) for X, a in jeux for k in [np.where(np.isin(a, te))[0]]]

    taches = plis(y, groupes)
    sorties = [np.zeros((taches[-1][0] + 1, len(a))) for _, a in jeux]
    for (rep, _, _), res in zip(taches, Parallel(n_jobs=3, max_nbytes=None)(delayed(un_pli)(tr, te) for _, tr, te in taches)):
        for s, (k, v) in zip(sorties, res):
            s[rep, k] = v
    return sorties


def vecteurs(dossier, textes, max_tokens=6000):
    """Vecteurs [CLS] normalisés, par lots de longueurs voisines."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    from materiel import DEVICE, autocast

    tok = AutoTokenizer.from_pretrained(dossier)
    modele = AutoModel.from_pretrained(dossier, attn_implementation="sdpa", dtype=torch.float32).to(DEVICE).eval()
    modele.config.reference_compile = False
    ids = [tok(t)["input_ids"] for t in textes]
    ordre = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    V, i, dernier = np.zeros((len(ids), 768), dtype=np.float32), 0, time.time()
    while i < len(ordre):
        j = i + 1
        while j < len(ordre) and len(ids[ordre[j]]) * (j + 1 - i) <= max_tokens:
            j += 1
        e = tok.pad({"input_ids": [ids[k] for k in ordre[i:j]]}, padding_side="right", return_tensors="pt").to(DEVICE)
        with torch.no_grad(), autocast(torch.float16):
            v = modele(**e).last_hidden_state[:, 0].float()
        V[ordre[i:j]] = torch.nn.functional.normalize(v, dim=1).cpu().numpy()
        i = j
        if time.time() - dernier > 60:
            dernier = time.time()
            print(f"  {i}/{len(ordre)}", flush=True)
    assert np.isfinite(V).all() and (np.abs(np.linalg.norm(V, axis=1) - 1) < 1e-3).all()
    return V

EXEMPLES = "call_133,call_168,call_196,call_224,call_357,call_250,call_694,call_587"  # suivis à toutes les étapes


if __name__ == "__main__":
    import argparse
    import csv
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("quoi", nargs="?", default="bert", choices=["bert", "phrases", "harrier", "jev", "questions"])
    ap.add_argument("--appels", default="call_299,call_587", help="pour « questions » : appels suivis question par question")
    a = ap.parse_args()
    RACINE = Path(__file__).resolve().parent.parent
    sorties = RACINE / "data" / "processed"
    lignes = [json.loads(l) for l in open(sorties / "appels.jsonl", encoding="utf-8")]
    textes = [x["text"] for x in lignes]
    if a.quoi in ("bert", "phrases"):  # BERT gelé, toutes les étapes de tous les appels
        D, nom, cle = (debuts(textes), "evolution_bert", "mots") if a.quoi == "bert" else (avec_phrases(textes), "evolution_phrases", "phrase")
        V = vecteurs(RACINE / "models" / "gte-modernbert-base", [d[2] for d in D], max_tokens=32000)
        np.savez(sorties / f"{nom}.npz", **{"V": V, "appel": np.array([d[0] for d in D]), cle: np.array([d[1] for d in D])})
    elif a.quoi in ("harrier", "jev"):  # étapes réduites (repères + exemples) et phrases ajoutées
        D = etapes_reduites(textes, {i for i, x in enumerate(lignes) if x["call"] in EXEMPLES.split(",")})
        E = echantillon_phrases(textes)
        tout = [d[2] for d in [*D, *E]]
        if a.quoi == "harrier":
            import embeddings as Em  # mêmes réglages et même consigne que embeddings.py

            nom_m = "harrier-oss-v1-0.6b"
            V, noms = Em.encoder(Em.charger_modele(nom_m), tout, Em.CONSIGNES[nom_m])[0], []
        else:
            from ultrabert_signaux import UltraJev

            Q = json.load(open(RACINE / "src" / "questions.json", encoding="utf-8"))
            R = UltraJev(str(RACINE / "models" / "ultrabert-jev")).signaux(tout, Q)
            V, noms = np.array([list(x.values()) for x in R], dtype=np.float64), list(R[0])
        np.savez(sorties / f"evolution_{a.quoi}.npz", V=V, appel=np.array([d[0] for d in [*D, *E]]),
                 mots=np.array([*(d[1] for d in D), *[100] * len(E)]), phrase=np.array([*[""] * len(D), *(d[1] for d in E)]),
                 noms=np.array(noms, dtype=str))
        D = [*D, *E]
    else:  # les 16 réponses d'UltraBERT-JEV à chaque étape, pour quelques appels
        from ultrabert_signaux import UltraJev

        choisis = a.appels.split(",")
        D = [d for d in debuts(textes) if lignes[d[0]]["call"] in choisis]
        Q = json.load(open(RACINE / "src" / "questions.json", encoding="utf-8"))
        R = UltraJev(str(RACINE / "models" / "ultrabert-jev")).signaux([d[2] for d in D], Q)
        with open(sorties / "evolution_questions.csv", "w", encoding="utf-8", newline="") as s:
            w = csv.DictWriter(s, ["call", "mots", *R[0]])
            w.writeheader()
            w.writerows({"call": lignes[i]["call"], "mots": k, **{c: f"{v:.6g}" for c, v in r.items()}} for (i, k, _), r in zip(D, R))
    print("écrit", len(D), "étapes", flush=True)
