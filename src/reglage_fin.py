"""Réglage fin (fine-tuning) de gte-modernbert-base sur le décès : le modèle gelé + régression laisse-t-il de la
performance de côté ?

    python src/reglage_fin.py entrainer    45 entraînements (3 lectures x 5 plis x 3 graines) -> data/processed/reglage_fin/
                                           GPU de 8 Go au moins (7,2 Go au plus) ; sur une A10G, 25 s à 6 min chacun,
                                           environ 1 h 40 en tout ; reprise possible :
                                           un entraînement déjà écrit est sauté
    python src/reglage_fin.py analyser     -> data/processed/reglage_fin_resultats.txt (CPU, quelques minutes)

Plan fixé avant tout calcul (2026-12-23) :
- Modèle : gte-modernbert-base, les mêmes poids que le « BERT simple » gelé (empreinte vérifiée au téléchargement),
  vecteur [CLS] comme la version gelée, abandon 0,1 puis une couche linéaire. Tout le modèle est réglé.
- Lectures : 100 premiers mots, 200 premiers mots, appel complet tronqué à 8 192 tokens (comme la version gelée).
- Plis : les 5 plis de la première répétition de commun.plis (groupés par événement). Dans chaque pli d'entraînement,
  1/5 des événements est mis de côté pour la validation (StratifiedGroupKFold, graine 2000 + pli).
- Réglages fixés d'avance, non optimisés : AdamW, 3e-5 pour l'encodeur et 1e-3 pour la tête, décroissance 0,01,
  10 % de montée puis décroissance linéaire, 6 époques, écrêtage du gradient à 1, bf16.
- Époque retenue : meilleure AUC de validation (à égalité, la plus tôt). Le pli de test ne sert à aucun choix.
- Comparaison : le BERT simple gelé + régression (grille du notebook 03) sur les mêmes plis, entraîné (a) sur tout le pli
  d'entraînement comme dans le tableau principal, (b) sur la même partie que le modèle réglé, sans la validation.
  Écarts d'AUC appariés, IC 95 % par tirage d'événements. Dispersion entre graines, et moyenne des 3 graines.
"""
import json
import sys
from pathlib import Path

ici = Path(__file__).resolve().parent
sys.path.insert(0, str(ici))

from commun import PROCESSED  # noqa: E402

DEPOT = "Alibaba-NLP/gte-modernbert-base"  # models/gte-modernbert-base (src/telecharger_modeles.py vérifie l'empreinte)
GTE = ici.parent / "models" / "gte-modernbert-base"
LECTURES = {100: "100 premiers mots", 200: "200 premiers mots", 0: "Appel complet"}
GRAINES = (0, 1, 2)
EPOQUES, LR_ENC, LR_TETE, DECROISSANCE, MONTEE = 6, 3e-5, 1e-3, 0.01, 0.10
SORTIE = PROCESSED / "reglage_fin"


def preparer():
    """Plis, validation et étiquettes, en listes simples."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    from commun import charger, plis

    b = charger()
    y, g = b.y.values, b.groupe.values
    out = []
    for k, (r, tr, te) in enumerate([p for p in plis(y, g) if p[0] == 0]):
        a, v = next(StratifiedGroupKFold(5, shuffle=True, random_state=2000 + k).split(tr, y[tr], g[tr]))
        out.append({"pli": k, "ajust": tr[a].tolist(), "valid": tr[v].tolist(), "test": te.tolist()})
    return b.call.tolist(), y.tolist(), out


def entrainer(n, pli, y, calls, graine):
    import random
    import time

    import numpy as np
    import torch

    from materiel import DEVICE, autocast, memoire_max_go
    from sklearn.metrics import roc_auc_score
    from transformers import AutoModel, AutoTokenizer

    nom = SORTIE / f"{n}_{pli['pli']}_{graine}.json"
    if nom.exists():
        return json.load(open(nom))
    t0 = time.time()
    random.seed(graine), np.random.seed(graine), torch.manual_seed(graine)
    appels = {json.loads(l)["call"]: json.loads(l)["text"] for l in open(PROCESSED / "appels.jsonl", encoding="utf-8")}
    textes = [" ".join(appels[c].split()[:n]) if n else appels[c] for c in calls]
    tok = AutoTokenizer.from_pretrained(str(GTE))
    ids = [tok(t, truncation=True, max_length=8192)["input_ids"] for t in textes]
    y = np.array(y, dtype=np.float32)

    class Modele(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = AutoModel.from_pretrained(str(GTE), attn_implementation="sdpa", dtype=torch.float32)
            self.enc.config.reference_compile = False
            self.tete = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(768, 1))

        def forward(self, i, m):
            return self.tete(self.enc(input_ids=i, attention_mask=m).last_hidden_state[:, 0]).squeeze(-1)

    m = Modele().to(DEVICE)
    if n == 0:
        m.enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def lots(indices, melanger, budget=16384, maxi=16):
        """Lots de longueur proche, au plus `budget` tokens rembourrés et `maxi` appels."""
        idx = list(indices)
        if melanger:
            random.shuffle(idx)
            idx = [i for b in range(0, len(idx), 64) for i in sorted(idx[b:b + 64], key=lambda i: len(ids[i]))]
        else:
            idx = sorted(idx, key=lambda i: len(ids[i]))
        out, cur = [], []
        for i in idx:
            if cur and (max(len(ids[j]) for j in cur + [i]) * (len(cur) + 1) > budget or len(cur) == maxi):
                out.append(cur)
                cur = []
            cur.append(i)
        out.append(cur)
        if melanger:
            random.shuffle(out)
        return out

    def tenseurs(b):
        L = max(len(ids[i]) for i in b)
        I = torch.full((len(b), L), tok.pad_token_id, dtype=torch.long)
        M = torch.zeros((len(b), L), dtype=torch.long)
        for k, i in enumerate(b):
            I[k, :len(ids[i])], M[k, :len(ids[i])] = torch.tensor(ids[i]), 1
        return I.to(DEVICE), M.to(DEVICE)

    @torch.no_grad()
    def predire(indices):
        m.eval()
        s = {}
        for b in lots(indices, False):
            with autocast(torch.bfloat16):
                z = m(*tenseurs(b)).float().cpu().numpy()
            s.update(zip(b, z))
        m.train()
        return np.array([s[i] for i in indices])

    groupes = [{"params": m.enc.parameters(), "lr": LR_ENC}, {"params": m.tete.parameters(), "lr": LR_TETE}]
    opt = torch.optim.AdamW(groupes, weight_decay=DECROISSANCE)
    pas_total = EPOQUES * len(lots(pli["ajust"], True))
    montee = max(1, int(MONTEE * pas_total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / montee, max(0.0, (pas_total - s) / (pas_total - montee))))
    perte = torch.nn.BCEWithLogitsLoss()
    hist = []
    m.train()
    for e in range(EPOQUES):
        pertes = []
        for b in lots(pli["ajust"], True):
            with autocast(torch.bfloat16):
                z = m(*tenseurs(b))
            l = perte(z.float(), torch.tensor(y[b]).to(DEVICE))
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            pertes.append(l.item() * len(b))
        zv, zt = predire(pli["valid"]), predire(pli["test"])
        yv = y[pli["valid"]]
        pv = 1 / (1 + np.exp(-zv))
        hist.append({"epoque": e + 1, "perte_ajust": float(np.sum(pertes) / len(pli["ajust"])),
                     "auc_valid": float(roc_auc_score(yv, zv)),
                     "logloss_valid": float(-np.mean(yv * np.log(np.clip(pv, 1e-6, 1)) + (1 - yv) * np.log(np.clip(1 - pv, 1e-6, 1)))),
                     "logit_test": [float(v) for v in zt]})
        print(f"lecture {n} pli {pli['pli']} graine {graine} époque {e + 1} : perte {hist[-1]['perte_ajust']:.3f}, "
              f"AUC valid {hist[-1]['auc_valid']:.3f} ({time.time() - t0:.0f} s)", flush=True)
    res = {"lecture": n, "pli": pli["pli"], "graine": graine, "test": pli["test"], "historique": hist,
           "tronques": int(sum(len(i) >= 8192 for i in ids)), "secondes": time.time() - t0,
           "memoire_max_go": memoire_max_go()}
    SORTIE.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(nom, "w"))
    return {k: v for k, v in res.items() if k != "historique"}


def analyser():
    import numpy as np
    from sklearn.base import clone

    from commun import PROCESSED, auc, charger, tirages
    from comparer import NOMBRES, ic

    _, y, P = preparer()
    y = np.array(y)
    tir = tirages(charger().groupe.values)
    lignes = ["Réglage fin de gte-modernbert-base contre la version gelée + régression (5 plis de la répétition 0)", ""]
    for n, lec in LECTURES.items():
        R = [json.load(open(SORTIE / f"{n}_{p['pli']}_{s}.json")) for p in P for s in GRAINES]
        X = np.load(PROCESSED / f"bert_{n}.npy")
        gel_tout, gel_ajust = np.zeros(len(y)), np.zeros(len(y))
        for p in P:
            tr = np.array(p["ajust"] + p["valid"])
            gel_tout[p["test"]] = clone(NOMBRES).fit(X[tr], y[tr]).predict_proba(X[p["test"]])[:, 1]
            gel_ajust[p["test"]] = clone(NOMBRES).fit(X[p["ajust"]], y[p["ajust"]]).predict_proba(X[p["test"]])[:, 1]
        par_graine, derniere = {s: np.zeros(len(y)) for s in GRAINES}, {s: np.zeros(len(y)) for s in GRAINES}
        epoques = []
        for r in R:
            h = r["historique"]
            meilleure = max(range(len(h)), key=lambda e: (h[e]["auc_valid"], -e))
            epoques.append(meilleure + 1)
            par_graine[r["graine"]][r["test"]] = h[meilleure]["logit_test"]
            derniere[r["graine"]][r["test"]] = h[-1]["logit_test"]
        moyenne = np.mean([par_graine[s] for s in GRAINES], 0)
        S = {"gelé + régression, tout le pli d'entraînement": gel_tout, "gelé + régression, même partie que le réglé": gel_ajust,
             **{f"réglé, graine {s}": par_graine[s] for s in GRAINES}, "réglé, moyenne des 3 graines": moyenne,
             **{f"réglé, graine {s}, dernière époque": derniere[s] for s in GRAINES}}
        lignes.append(f"=== {lec} ; époques retenues : {sorted(epoques)} ; tronqués à 8 192 tokens : {R[0]['tronques']}")
        for nom, s in S.items():
            a = ic(lambda i: auc(y[i], s[i]), tir)
            l = f"  {nom:52s} AUC {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]"
            if nom.startswith("réglé"):
                e = ic(lambda i: auc(y[i], s[i]) - auc(y[i], gel_tout[i]), tir)
                l += f"   écart vs gelé {e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]"
            lignes.append(l)
        a3 = [auc(y, par_graine[s]) for s in GRAINES]
        lignes.append(f"  dispersion entre graines : {min(a3):.3f} à {max(a3):.3f} (écart-type {np.std(a3):.3f})")
        lignes.append(f"  temps GPU moyen par entraînement : {np.mean([r['secondes'] for r in R]):.0f} s ; mémoire max "
                      f"{max(r['memoire_max_go'] for r in R):.1f} Go")
        lignes.append("")
    texte = "\n".join(lignes)
    print(texte)
    (PROCESSED / "reglage_fin_resultats.txt").write_text(texte, encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["entrainer"]:
        calls, y, P = preparer()
        for n in (100, 200, 0):
            for p in P:
                for s in GRAINES:
                    r = entrainer(n, p, y, calls, s)
                    print(f"fini : lecture {r['lecture']} pli {r['pli']} graine {r['graine']} ({r['secondes']:.0f} s)", flush=True)
    elif sys.argv[1:] == ["analyser"]:
        analyser()
    else:
        print(__doc__)
