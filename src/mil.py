"""Apprentissage multi-instances : noter chaque passage, puis garder les pires, au lieu de moyenner l'appel.

    python src/mil.py preparer     ->  data/processed/mil_base.npz (étiquettes, plis, tirages)
    python src/mil.py              (lit blocs_harrier.npz, mil_base.npz, emb_harrier-oss-v1-0.6b.npz dans data/processed)
    -> data/processed/mil_resultats.txt et mil_scores.npz   (CPU, tous les cœurs ; 34 min sur 32 cœurs)

Méthodes fixées avant de voir les résultats, mêmes 25 plis (5 x 5, groupés par événement) et mêmes tirages d'événements :
  harrier (référence)   vecteur d'appel déjà calculé (m100, m200, entier) -> régression logistique, comme evaluer_embeddings.py
  moyenne des passages  moyenne des vecteurs de passages -> même régression
  passages : max / top-3 / softmax
                        une régression sur les passages (chaque passage reçoit l'étiquette de son appel, poids 1/nombre de
                        passages de l'appel, C choisi par validation croisée groupée par appel), puis on garde par appel :
                        le pire passage, la moyenne des 3 pires, ou log(moyenne(exp)) (max adouci, sans biais de longueur)
  attention             MIL à attention (Ilse et al. 2018) : ACP 64 sur les passages d'entraînement, porte tanh x sigmoïde,
                        tête linéaire ; hyperparamètres fixes (Adam 1e-3, décroissance 1e-3, 80 époques)
Lectures : 100 premiers mots, 200 premiers mots (passages finissant au plus tard au mot N, plus le passage de queue
qui finit exactement au mot N), appel complet.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CS = np.logspace(-6, 0, 9)
LECTURES = {"100 premiers mots": (100, "m100"), "200 premiers mots": (200, "m200"), "Appel complet": (0, "entier")}
METHODES = ["harrier (référence)", "moyenne des passages", "passages : max", "passages : top-3", "passages : softmax", "attention"]


def auc1(y, s):
    from scipy.stats import rankdata
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


def auc(y, S):
    return np.mean([auc1(y, s) for s in S])


def auc_intra(y, S, types):
    out = []
    for s in S:
        num = den = 0.0
        for t in np.unique(types):
            k = types == t
            n1, n0 = y[k].sum(), (1 - y[k]).sum()
            if n1 and n0:
                num += auc1(y[k], s[k]) * n1 * n0
                den += n1 * n0
        out.append(num / den)
    return np.mean(out)


def ic(f, tir):
    v = np.array([f(i) for i in tir])
    return v.mean(), np.percentile(v, 2.5), np.percentile(v, 97.5)


def passages(B, N):
    q, fin = B["queue"], B["fin"]
    return np.where(q == 0)[0] if N == 0 else np.where(((q == 0) & (fin <= N)) | ((q == 1) & (fin == N)))[0]


def regression():
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=CS, cv=5, scoring="roc_auc", max_iter=5000))


def attention_mil(Xtr, sacs_tr, ytr, Xte, sacs_te, graine=0):
    import torch

    torch.manual_seed(graine)
    pca = PCA(64, random_state=0).fit(Xtr)
    mu, sd = None, None

    def tenseurs(X, sacs):
        Z = pca.transform(X)
        L = max(len(s) for s in sacs)
        T = np.zeros((len(sacs), L, 64), np.float32)
        M = np.zeros((len(sacs), L), bool)
        for i, s in enumerate(sacs):
            T[i, :len(s)] = Z[s]
            M[i, :len(s)] = True
        return torch.tensor(T), torch.tensor(M)

    Ttr, Mtr = tenseurs(Xtr, sacs_tr)
    mu, sd = Ttr[Mtr].mean(0), Ttr[Mtr].std(0) + 1e-6
    Ttr = (Ttr - mu) / sd * Mtr[..., None]
    Tte, Mte = tenseurs(Xte, sacs_te)
    Tte = (Tte - mu) / sd * Mte[..., None]
    V, U, w = torch.nn.Linear(64, 32), torch.nn.Linear(64, 32), torch.nn.Linear(32, 1)
    tete = torch.nn.Linear(64, 1)
    params = [*V.parameters(), *U.parameters(), *w.parameters(), *tete.parameters()]
    opt = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-3)

    def avant(T, M):
        a = w(torch.tanh(V(T)) * torch.sigmoid(U(T))).squeeze(-1).masked_fill(~M, -1e9)
        z = (torch.softmax(a, 1)[..., None] * T).sum(1)
        return tete(z).squeeze(-1)

    yt = torch.tensor(ytr, dtype=torch.float32)
    for _ in range(80):
        opt.zero_grad()
        perte = torch.nn.functional.binary_cross_entropy_with_logits(avant(Ttr, Mtr), yt)
        perte.backward()
        opt.step()
    with torch.no_grad():
        return avant(Tte, Mte).numpy()


def un_pli(lecture, r, tr, te, D):
    N, rep = LECTURES[lecture]
    y, B, H = D["y"], D["B"], D["H"]
    idx = passages(B, N)
    appel = B["appel"][idx]
    X = B["v"][idx].astype(np.float32)
    sacs = {c: np.where(appel == c)[0] for c in np.unique(appel)}
    out = {}
    # référence : vecteur d'appel Harrier existant
    m = regression().fit(H[rep][tr], y[tr])
    out["harrier (référence)"] = m.decision_function(H[rep][te])
    # moyenne des passages
    Mv = np.stack([X[sacs[c]].mean(0) for c in range(len(y))])
    Mv /= np.linalg.norm(Mv, axis=1, keepdims=True)
    m = regression().fit(Mv[tr], y[tr])
    out["moyenne des passages"] = m.decision_function(Mv[te])
    # régression sur les passages, C choisi par validation croisée groupée par appel
    i_tr = np.concatenate([sacs[c] for c in tr])
    g_tr = appel[i_tr]
    poids = np.concatenate([np.full(len(sacs[c]), 1 / len(sacs[c])) for c in tr])
    sc = StandardScaler().fit(X[i_tr])
    cv = list(GroupKFold(5).split(i_tr, y[g_tr], g_tr))
    lr = LogisticRegressionCV(Cs=CS, cv=cv, scoring="roc_auc", max_iter=5000).fit(sc.transform(X[i_tr]), y[g_tr], sample_weight=poids)
    s = lr.decision_function(sc.transform(X))
    out["passages : max"] = np.array([s[sacs[c]].max() for c in te])
    out["passages : top-3"] = np.array([np.sort(s[sacs[c]])[-3:].mean() for c in te])
    out["passages : softmax"] = np.array([np.log(np.mean(np.exp(s[sacs[c]] - s[sacs[c]].max()))) + s[sacs[c]].max() for c in te])
    out["attention"] = attention_mil(X[i_tr], [np.searchsorted(i_tr, sacs[c]) for c in tr], y[tr], X, [sacs[c] for c in te])
    return lecture, r, te, out, float(np.atleast_1d(lr.C_)[0])


def main(d):
    d = Path(d)
    t0 = time.time()
    base = np.load(d / "mil_base.npz", allow_pickle=True)
    y, types = base["y"], base["types"]
    P = [(int(r), tr, te) for r, tr, te in base["plis"]]
    tir = list(base["tirages"])
    B = dict(np.load(d / "blocs_harrier.npz"))
    E = np.load(d / "emb_harrier-oss-v1-0.6b.npz")
    assert (E["call"] == base["call"]).all() and (B["call"] == base["call"]).all()
    D = {"y": y, "B": B, "H": {k: E[k] for k in ("m100", "m200", "entier")}}
    taches = [(l, r, tr, te) for l in LECTURES for r, tr, te in P]
    res = Parallel(n_jobs=min(32, (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count())), max_nbytes=None, verbose=5)(delayed(un_pli)(l, r, tr, te, D) for l, r, tr, te in taches)
    S = {(l, m): np.zeros((5, len(y))) for l in LECTURES for m in METHODES}
    Cs = []
    for l, r, te, out, c in res:
        Cs.append(c)
        for m, v in out.items():
            S[l, m][r, te] = v
    lignes = [f"Apprentissage multi-instances, Harrier 0.6B, {len(y)} appels, 25 plis groupés par événement ({time.time() - t0:.0f} s)",
              f"C choisi pour la régression sur les passages : médiane {np.median(Cs):.2g}", ""]
    for l in LECTURES:
        ref = S[l, "harrier (référence)"]
        lignes.append(f"=== {l}")
        lignes.append(f"{'méthode':24s} {'AUC [IC 95 %]':>24s} {'écart vs harrier [IC]':>28s} {'AUC intra-type':>16s} {'écart intra [IC]':>26s}")
        for m in METHODES:
            v = S[l, m]
            a = ic(lambda i: auc(y[i], v[:, i]), tir)
            ai = ic(lambda i: auc_intra(y[i], v[:, i], types[i]), tir)
            ligne = f"{m:24s} {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]"
            if m != "harrier (référence)":
                e = ic(lambda i: auc(y[i], v[:, i]) - auc(y[i], ref[:, i]), tir)
                ei = ic(lambda i: auc_intra(y[i], v[:, i], types[i]) - auc_intra(y[i], ref[:, i], types[i]), tir)
                ligne += f"   {e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]   {ai[0]:.3f}   {ei[0]:+.3f} [{ei[1]:+.3f}, {ei[2]:+.3f}]"
            else:
                ligne += f"   {'':28s}{ai[0]:.3f}"
            lignes.append(ligne)
        lignes.append("")
    texte = "\n".join(lignes)
    print(texte, flush=True)
    (d / "mil_resultats.txt").write_text(texte, encoding="utf-8")
    np.savez_compressed(d / "mil_scores.npz", **{f"{l}|{m}": v for (l, m), v in S.items()})


def preparer(d):
    """mil_base.npz : étiquettes, types, plis et tirages de commun.py (mêmes que tout le projet)."""
    from commun import charger, plis, tirages

    b = charger()
    y, g = b.y.values, b.groupe.values
    pl = plis(y, g)
    np.savez(Path(d) / "mil_base.npz", call=b.call.values, y=y, types=b.type.values,
             plis=np.array([(r, tr, te) for r, tr, te in pl], dtype=object), tirages=np.array(tirages(g, B=1000), dtype=object))
    print("mil_base.npz écrit :", len(y), "appels,", len(pl), "plis")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    dossier = Path(__file__).resolve().parent.parent / "data" / "processed"
    if sys.argv[1:] == ["preparer"]:
        preparer(dossier)
    else:
        main(sys.argv[1] if sys.argv[1:] else dossier)
