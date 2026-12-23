"""Sélection imbriquée et calibration : quelle AUC peut-on annoncer après avoir essayé une vingtaine de modèles sur les
mêmes 700 appels, et le score peut-il se lire comme une probabilité ?

    python src/selection_imbriquee.py preparer   -> data/processed/selection_base.npz (étiquettes, plis, sorties des modèles)
    python src/selection_imbriquee.py calculer   -> data/processed/selection_predictions.npz (CPU, tous les cœurs)
    python src/selection_imbriquee.py analyser   -> data/processed/selection_resultats.txt,
                                                    selection_choix.csv, calibration_resultats.csv

Les calculs sont des régressions, sans GPU.

Plan fixé avant tout calcul (2026-12-23) :
- Candidats : toutes les configurations des notebooks 01 à 05 et 08 qui auraient pu être annoncées comme « le meilleur
  modèle », pour chaque lecture (100 mots, 200 mots, appel complet), avec leurs réglages d'origine (CANDIDATS).
- Boucle externe : les 25 plis habituels (5 x 5, groupés par événement, commun.plis).
- Boucle interne : dans chaque pli d'entraînement, 5 plis groupés par événement. Chaque candidat est noté par son AUC
  hors pli interne ; on garde le meilleur, réentraîné sur tout le pli d'entraînement, et on note le pli de test.
- Optimisme = AUC du meilleur candidat choisi après coup sur les 25 plis externes - AUC de la procédure imbriquée ;
  IC 95 % apparié sur les mêmes tirages d'événements que tous les notebooks.
- Calibration : sur les prédictions hors pli internes du pli d'entraînement, on apprend Platt (régression logistique
  sur le logit) et une régression isotone, appliquées au pli de test. Mesures : Brier, log-loss, ECE (10 paquets
  d'effectif égal), ordonnée et pente de calibration.
- Prévalence : le corpus a 59 % de décès. Correction du logit vers 1 %, 5 % et 20 %, vérifiée en repondérant les
  appels (hypothèse : seule la part de décès change, pas la façon dont un appel avec décès se présente), et valeur
  prédictive positive aux seuils qui repèrent 80, 90 et 95 % des décès.
"""
import io
import json
import os
import pathlib
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # le parallélisme est entre les tâches
    os.environ.setdefault(v, "1")


ici = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ici))
LECTURES = {100: "100 premiers mots", 200: "200 premiers mots", 0: "Appel complet"}
EMB = {"EmbeddingGemma 2": "embeddinggemma-2", "EmbeddingGemma 2, consigne décès": "embeddinggemma-2_consigne-deces",
       "harrier 0.6B": "harrier-oss-v1-0.6b", "harrier sans consigne": "harrier-oss-v1-0.6b_sans-consigne"}
PREVALENCES = (0.01, 0.05, 0.20)
SENSIBILITES = (0.80, 0.90, 0.95)
def suivis(n):
    """Modèles dont on mesure la calibration, en plus de la procédure imbriquée."""
    return ["TF-IDF (référence)", "harrier 0.6B" if n else "harrier 0.6B, blocs", "UltraBERT-JEV, 16 signaux", "harrier + UltraBERT-JEV 16"]


def candidats(n, cles):
    """{nom: (classifieur, clé des données)} ; classifieur parmi TEXTE, NOMBRES, VECTEURS (réglages d'origine), BRUT."""
    C = {"TF-IDF (référence)": ("TEXTE", f"texte_{n}")}
    for nom, f in EMB.items():
        for r in (["m100"] if n == 100 else ["m200"] if n == 200 else ["blocs", "entier"]):
            if f"emb_{f}_{r}" in cles:
                C[nom if n else f"{nom}, {r}"] = ("VECTEURS", f"emb_{f}_{r}")
    C["gte-modernbert (grille du notebook 02)"] = ("VECTEURS", f"bert_{n}")
    C["gte-modernbert (grille du notebook 03)"] = ("NOMBRES", f"bert_{n}")
    C["UltraBERT-Embed"] = ("NOMBRES", f"bert_ultra_{n}")
    C["Laya anglais, 16 signaux"] = ("NOMBRES", f"laya_{n}")
    C["Laya multilingue, 16 signaux"] = ("NOMBRES", f"layam_{n}")
    C["UltraBERT-JEV, 16 signaux"] = ("NOMBRES", f"jev_{n}")
    C["UltraBERT-JEV, 36 questions"] = ("NOMBRES", f"jev36_{n}")
    C["UltraBERT-JEV, 44 questions"] = ("NOMBRES", f"jev44_{n}")
    C["Laya anglais, question directe"] = ("BRUT", f"laya_deces_{n}")
    C["Laya multilingue, question directe"] = ("BRUT", f"layam_deces_{n}")
    C["UltraBERT-JEV, question directe"] = ("BRUT", f"jev_deces_{n}")
    return C


def combinaisons(n):
    """Sommes de log-cotes testées dans les notebooks 02 et 05 (aucun paramètre appris)."""
    h = "harrier 0.6B" if n else "harrier 0.6B, blocs"
    g = "EmbeddingGemma 2" if n else "EmbeddingGemma 2, blocs"
    return {"UltraBERT-JEV 16 + TF-IDF": ("UltraBERT-JEV, 16 signaux", "TF-IDF (référence)"),
            "harrier + UltraBERT-JEV 16": (h, "UltraBERT-JEV, 16 signaux"),
            "TF-IDF + EmbeddingGemma 2": ("TF-IDF (référence)", g)}


def plis_internes(y, g, tr, k):
    from sklearn.model_selection import StratifiedGroupKFold

    return [(tr[a], tr[b]) for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=1000 + k).split(tr, y[tr], g[tr])]


# ---------------------------------------------------------------------------------------------------------------------
# Préparation (local)
# ---------------------------------------------------------------------------------------------------------------------
def preparer():
    import numpy as np
    import pandas as pd

    from commun import PROCESSED, RACINE, charger, plis, premiers_mots

    b = charger()
    D = {"call": b.call.values.astype(str), "y": b.y.values, "groupe": b.groupe.values, "types": b.type.values.astype(str)}
    v2 = json.loads((RACINE / "src" / "questions_v2.json").read_text(encoding="utf-8"))
    precis = [q for q, d in v2.items() if not q.startswith("_") and d["groupe"].startswith("precis")]
    for n in LECTURES:
        D[f"texte_{n}"] = np.array(premiers_mots(b.text, n) if n else list(b.text), dtype=object)
        for f in EMB.values():
            z = np.load(PROCESSED / f"emb_{f}.npz")
            assert (z["call"] == b.call.values).all()
            for r in (["m100"] if n == 100 else ["m200"] if n == 200 else ["blocs", "entier"]):
                if r in z.files:
                    D[f"emb_{f}_{r}"] = z[r]
        D[f"bert_{n}"] = np.load(PROCESSED / f"bert_{n}.npy")
        D[f"bert_ultra_{n}"] = np.load(PROCESSED / f"bert_ultra_{n}.npy")
        lire = lambda f: pd.read_csv(PROCESSED / f, index_col="call").loc[b.call]
        la, lm = lire(f"laya_512_{n}.csv"), lire(f"laya-multilingual_1024_{n}.csv")
        j1, j2 = lire(f"ultrabert-jev_{n}.csv"), lire(f"ultrabert-jev-v2_{n}.csv")
        D[f"laya_{n}"], D[f"layam_{n}"] = la.values, lm.values
        D[f"laya_deces_{n}"], D[f"layam_deces_{n}"] = la["deces__max"].values, lm["deces__max"].values
        D[f"jev_{n}"], D[f"jev_deces_{n}"] = j1.values, j1["deces"].values
        c36 = [c for c in j2.columns if c.split("=")[0] in precis]
        D[f"jev36_{n}"] = np.hstack([j1.values, j2[c36].values])
        D[f"jev44_{n}"] = np.hstack([j1.values, j2.values])
    P = plis(D["y"], D["groupe"])
    D["plis"] = np.array([(r, tr, te) for r, tr, te in P], dtype=object)
    np.savez(PROCESSED / "selection_base.npz", **D)
    print("selection_base.npz :", len(D["y"]), "appels,", len(P), "plis,", len(D), "tableaux")


# ---------------------------------------------------------------------------------------------------------------------
# Calcul (CPU, tous les cœurs)
# ---------------------------------------------------------------------------------------------------------------------
def une_tache(n, nom, clf, cle, k, D):
    """Prédictions hors pli internes sur le pli d'entraînement k, et prédictions sur son pli de test."""
    import numpy as np
    from sklearn.base import clone

    from comparer import NOMBRES, TEXTE
    from evaluer_embeddings import VECTEURS

    y, g, X = D["y"], D["groupe"], D[cle]
    _, tr, te = D["plis"][k]
    if clf == "BRUT":
        return n, nom, k, X[tr].astype(float), X[te].astype(float)
    m = {"TEXTE": TEXTE, "NOMBRES": NOMBRES, "VECTEURS": VECTEURS}[clf]
    interne = np.zeros(len(y))
    for a, b in plis_internes(y, g, tr, k):
        interne[b] = clone(m).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    externe = clone(m).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return n, nom, k, interne[tr], externe


def calculer_local(chemin, n_jobs):
    import time

    import numpy as np
    from joblib import Parallel, delayed

    t0 = time.time()
    D = dict(np.load(chemin, allow_pickle=True))
    taches = [(n, nom, clf, cle, k) for n in LECTURES for nom, (clf, cle) in candidats(n, D).items() for k in range(len(D["plis"]))]
    print(f"{len(taches)} tâches, {n_jobs} cœurs", flush=True)
    res = Parallel(n_jobs=n_jobs, max_nbytes=None, verbose=5)(delayed(une_tache)(*t, D) for t in taches)
    sortie = {}
    for n, nom, k, a, b in res:
        sortie[f"{n}|{nom}|{k}|interne"], sortie[f"{n}|{nom}|{k}|externe"] = a, b
    print(f"terminé en {time.time() - t0:.0f} s", flush=True)
    tampon = io.BytesIO()
    np.savez_compressed(tampon, **sortie)
    return tampon.getvalue()




# ---------------------------------------------------------------------------------------------------------------------
# Analyse (local)
# ---------------------------------------------------------------------------------------------------------------------
def logit(p):
    import numpy as np

    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoide(z):
    import numpy as np

    return 1 / (1 + np.exp(-z))


def ece(y, p, w=None, paquets=10):
    import numpy as np

    w = np.ones_like(p) if w is None else w
    o = np.argsort(p)
    e = 0.0
    for i in np.array_split(o, paquets):
        e += w[i].sum() * abs(np.average(p[i], weights=w[i]) - np.average(y[i], weights=w[i]))
    return e / w.sum()


def mesures_calibration(y, p, w=None):
    """Brier, log-loss, ECE, ordonnée et pente de calibration (y ~ a + b logit p), avec poids éventuels."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    w = np.ones_like(p) if w is None else w
    pc = np.clip(p, 1e-4, 1 - 1e-4)
    brier = np.average((p - y) ** 2, weights=w)
    ll = -np.average(y * np.log(pc) + (1 - y) * np.log(1 - pc), weights=w)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y, sample_weight=w)
    return {"brier": brier, "logloss": ll, "ece": ece(y, p, w), "ordonnee": lr.intercept_[0], "pente": lr.coef_[0, 0],
            "moyenne_predite": np.average(p, weights=w), "taux_observe": np.average(y, weights=w)}


def analyser():
    import numpy as np
    import pandas as pd
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    from commun import PROCESSED, auc, tirages
    from comparer import ic

    D = dict(np.load(PROCESSED / "selection_base.npz", allow_pickle=True))
    R = dict(np.load(PROCESSED / "selection_predictions.npz"))
    y, g, P = D["y"], D["groupe"], D["plis"]
    K, N = len(P), len(y)
    tir = tirages(g)
    lignes, choix, calib = [], [], []
    w_ = lambda pi: np.where(y == 1, pi / y.mean(), (1 - pi) / (1 - y.mean()))

    for n, lec in LECTURES.items():
        C = list(candidats(n, D)) + list(combinaisons(n))
        interne = {(c, k): None for c in C for k in range(K)}
        externe = {c: np.zeros((5, N)) for c in C}
        ext_k = {}
        for c in candidats(n, D):
            for k in range(K):
                interne[c, k] = R[f"{n}|{c}|{k}|interne"]
                ext_k[c, k] = R[f"{n}|{c}|{k}|externe"]
        for c, (a, b) in combinaisons(n).items():
            for k in range(K):
                interne[c, k] = sigmoide(logit(interne[a, k]) + logit(interne[b, k]))
                ext_k[c, k] = sigmoide(logit(ext_k[a, k]) + logit(ext_k[b, k]))
        for c in C:
            for k, (r, tr, te) in enumerate(P):
                externe[c][r, te] = ext_k[c, k]

        # sélection imbriquée
        sel, sel_platt, sel_iso = np.zeros((5, N)), np.zeros((5, N)), np.zeros((5, N))
        cal = {c: (np.zeros((5, N)), np.zeros((5, N))) for c in suivis(n) + ["sélection imbriquée"]}
        pi_tr = np.zeros((5, N))
        for k, (r, tr, te) in enumerate(P):
            notes = {c: roc_auc_score(y[tr], interne[c, k]) for c in C}
            best = max(notes, key=notes.get)
            choix.append({"lecture": lec, "pli": k, "choisi": best, "auc_interne": notes[best]})
            sel[r, te] = ext_k[best, k]
            pi_tr[r, te] = y[tr].mean()
            for c in suivis(n) + ["sélection imbriquée"]:
                cc = best if c == "sélection imbriquée" else c
                platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(interne[cc, k])[:, None], y[tr])
                iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3).fit(interne[cc, k], y[tr])
                cal[c][0][r, te] = platt.predict_proba(logit(ext_k[cc, k])[:, None])[:, 1]
                cal[c][1][r, te] = iso.predict(ext_k[cc, k])
        externe["sélection imbriquée"] = sel

        # AUC : procédure imbriquée, meilleur après coup, optimisme
        aucs = {c: auc(y, externe[c]) for c in C}
        best_apres = max(aucs, key=aucs.get)
        ref = externe["TF-IDF (référence)"]
        a_sel = ic(lambda i: auc(y[i], sel[:, i]), tir)
        a_best = ic(lambda i: auc(y[i], externe[best_apres][:, i]), tir)
        opt = ic(lambda i: auc(y[i], externe[best_apres][:, i]) - auc(y[i], sel[:, i]), tir)
        vs_ref = ic(lambda i: auc(y[i], sel[:, i]) - auc(y[i], ref[:, i]), tir)
        frequence = pd.Series([c["choisi"] for c in choix if c["lecture"] == lec]).value_counts()
        lignes += [f"=== {lec} : {len(C)} candidats",
                   f"  procédure imbriquée (choix dans chaque pli d'entraînement) : AUC {a_sel[0]:.3f} [{a_sel[1]:.3f}, {a_sel[2]:.3f}]",
                   f"  meilleur candidat choisi après coup : {best_apres} : AUC {a_best[0]:.3f} [{a_best[1]:.3f}, {a_best[2]:.3f}]",
                   f"  optimisme (après coup - imbriquée) : {opt[0]:+.3f} [{opt[1]:+.3f}, {opt[2]:+.3f}]",
                   f"  imbriquée - TF-IDF : {vs_ref[0]:+.3f} [{vs_ref[1]:+.3f}, {vs_ref[2]:+.3f}]",
                   "  candidats choisis sur les 25 plis : " + ", ".join(f"{c} ({v})" for c, v in frequence.items()),
                   "  AUC de chaque candidat (plis externes) :"]
        lignes += [f"    {aucs[c]:.3f}  {c}" for c in sorted(C, key=lambda c: -aucs[c])]

        # calibration au taux du corpus, puis à des taux réalistes
        for c in suivis(n) + ["sélection imbriquée"]:
            for meth, S in (("brut", externe[c]), ("Platt", cal[c][0]), ("isotone", cal[c][1])):
                m = pd.DataFrame([mesures_calibration(y, S[r]) for r in range(5)]).mean()
                calib.append({"lecture": lec, "modele": c, "methode": meth, "prevalence": round(y.mean(), 3), "correction": "aucune", **m})
            for pi in PREVALENCES:
                w = w_(pi)
                for corr in ("aucune", "logit décalé"):
                    S = cal[c][0] if corr == "aucune" else sigmoide(logit(cal[c][0]) + logit(np.full_like(pi_tr, pi)) - logit(pi_tr))
                    m = pd.DataFrame([mesures_calibration(y, S[r], w) for r in range(5)]).mean()
                    calib.append({"lecture": lec, "modele": c, "methode": "Platt", "prevalence": pi, "correction": corr, **m})

        # valeur prédictive positive : seuils qui repèrent 80, 90, 95 % des décès
        lignes.append("  coût d'une alerte (procédure imbriquée) : % d'appels sans décès alertés, puis valeur prédictive positive selon la part réelle de décès")
        for s in SENSIBILITES:
            def fpr_a(i, s=s):
                f = []
                for r in range(5):
                    p1, p0 = np.sort(sel[r, i][y[i] == 1]), sel[r, i][y[i] == 0]
                    seuil = p1[int(np.floor((1 - s) * len(p1)))]
                    f.append((p0 >= seuil).mean())
                return np.mean(f)
            f = ic(fpr_a, tir)
            vpp = lambda pi, fp: s * pi / (s * pi + fp * (1 - pi))
            lignes.append(f"    {s:.0%} des décès repérés : {f[0]:.0%} [{f[1]:.0%}, {f[2]:.0%}] des appels sans décès alertés ; VPP "
                          + ", ".join(f"à {pi:.0%} de décès {vpp(pi, f[0]):.1%} (1 vraie alerte sur {1 / vpp(pi, f[0]):.0f})" for pi in PREVALENCES))
        lignes.append("")

    # contrôle : les candidats retrouvent les AUC déjà publiées
    E = pd.read_csv(PROCESSED / "embeddings_resultats.csv")
    lignes.append("=== contrôle : AUC recalculées contre embeddings_resultats.csv (doivent être identiques)")
    for n, lec in LECTURES.items():
        for nom in ("TF-IDF (référence)", "harrier 0.6B" if n else "harrier 0.6B, blocs"):
            ext = np.zeros((5, N))
            for k, (r, tr, te) in enumerate(P):
                ext[r, te] = R[f"{n}|{nom}|{k}|externe"]
            ancien = E[(E.lecture == lec) & (E.modele == nom)].auc
            lignes.append(f"  {lec}, {nom} : {auc(y, ext):.4f} contre {ancien.iloc[0]:.4f}")
    texte = "\n".join(lignes)
    print(texte)
    (PROCESSED / "selection_resultats.txt").write_text(texte, encoding="utf-8")
    pd.DataFrame(choix).to_csv(PROCESSED / "selection_choix.csv", index=False, encoding="utf-8")
    pd.DataFrame(calib).to_csv(PROCESSED / "calibration_resultats.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["preparer"]:
        preparer()
    elif sys.argv[1:] == ["analyser"]:
        analyser()
    elif sys.argv[1:] == ["calculer"]:
        b = calculer_local(str(ici.parent / "data" / "processed" / "selection_base.npz"), (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()))
        (ici.parent / "data" / "processed" / "selection_predictions.npz").write_bytes(b)
