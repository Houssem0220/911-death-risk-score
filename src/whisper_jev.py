"""Whisper-Jev : des questions fermées posées directement au son d'un appel, sans transcription.

L'encodeur de Whisper-small (gelé, déjà appliqué par audio_encoder.py) décrit le son. Son décodeur, au lieu de transcrire,
lit la question et les réponses possibles ; chaque réponse est suivie d'une case <|nocaptions|>. En un seul passage, il regarde
le son par attention croisée et l'état de chaque case donne un score : softmax sur les réponses, comme un modèle Jev.
Le nombre de questions et de réponses est libre.

Appris : des adaptateurs LoRA dans le décodeur, une tête linéaire et un vecteur par fenêtre. Deux sources d'apprentissage :
- l'issue réelle de l'appel (question « deces_reel ») ;
- les 16 réponses d'UltraBERT-JEV sur le texte des 200 premiers mots (le professeur), à retrouver à partir du son seul.

    python src/whisper_jev.py preparer           ->  data/processed/audio_cibles.npz (après audio_encoder.py)
    python src/whisper_jev.py essai 12   (GPU)   choix du nombre de passages, sur un contrôle pris dans le pli 0
    python src/whisper_jev.py plis 5     (GPU)   les 5 plis -> data/processed/whisper_jev.npz (5 passages retenus)
    python src/whisper_jev_evaluer.py            les AUC du deck
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
REEL = {"type": "noul", "instructions": "Is this call linked to at least one death?"}
NOUVELLES = ("blesse_balle", "ne_respire_pas", "saignement")  # retirées de l'apprentissage dans l'essai « questions jamais vues »


def options(q):
    if q["type"] == "noul":
        return ["Yes", "No"]
    return list(q["criteria"]) if q["type"] == "score" else [f"{c}: {d}" for c, d in q["criteria"].items()]


def preparer():
    """Cibles et plis : mêmes 700 appels et mêmes plis que les autres notebooks."""
    import pandas as pd

    from commun import PROCESSED, charger, plis

    b = charger()
    T = pd.read_csv(PROCESSED / "ultrabert-jev_200.csv", index_col="call").loc[b.call]
    infos = pd.read_csv(PROCESSED / "audio_infos.csv", index_col="call").loc[b.call]
    pli = np.zeros((5, len(b)), dtype=np.int8)
    for k, (r, _, te) in enumerate(plis(b.y.values, b.groupe.values)):
        pli[r, te] = k % 5
    np.savez(PROCESSED / "audio_cibles.npz", y=b.y.values, groupe=b.groupe.values, pli=pli, professeur=T.values.astype(np.float32),
             colonnes=np.array(list(T.columns), dtype=str), secondes=infos.secondes.values)
    print(len(b), "appels, dont", int((infos.secondes == 0).sum()), "illisible(s)")


if len(sys.argv) < 2 or sys.argv[1] != "preparer":
    import torch
    import torch.nn.functional as F
    from torch import nn
    from transformers import AutoTokenizer, WhisperModel

    from materiel import DEVICE, autocast

    class Lora(nn.Module):
        def __init__(self, base, r=8, alpha=16):
            super().__init__()
            self.base, self.k = base, alpha / r
            self.a = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
            self.b = nn.Parameter(torch.zeros(base.out_features, r))
            self.drop = nn.Dropout(0.1)

        def forward(self, x):
            return self.base(x) + self.k * F.linear(F.linear(self.drop(x), self.a), self.b)

    class WhisperJev(nn.Module):
        def __init__(self, dossier, fenetres=3):
            super().__init__()
            self.tok = AutoTokenizer.from_pretrained(dossier)
            self.dec = WhisperModel.from_pretrained(dossier, dtype=torch.float32).decoder
            self.dec.requires_grad_(False)
            for c in self.dec.layers:
                for att in (c.self_attn, c.encoder_attn):
                    for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
                        setattr(att, n, Lora(getattr(att, n)))
                c.fc1, c.fc2 = Lora(c.fc1), Lora(c.fc2)
            d = self.dec.config.d_model
            self.fenetre = nn.Parameter(torch.zeros(fenetres, d))
            self.tete = nn.Linear(d, 1)
            self.debut, self.case = (self.tok.convert_tokens_to_ids(t) for t in ("<|startofprev|>", "<|nocaptions|>"))
            assert len({self.debut, self.case, self.tok.unk_token_id}) == 3, "jeton spécial absent du vocabulaire"

        def sequence(self, q, ordre=None):
            """Tokens d'une question, et position de la case de chaque réponse (dans l'ordre d'origine)."""
            o = options(q)
            ids = [self.debut] + self.tok(f" Question: {q['instructions']} Answers:", add_special_tokens=False)["input_ids"]
            cases = [0] * len(o)
            for k in (ordre if ordre is not None else range(len(o))):
                ids += self.tok(f" {o[k]}", add_special_tokens=False)["input_ids"] + [self.case]
                cases[k] = len(ids) - 1
            return ids, cases

        def _attention(self, m, x, kv, causal=False):
            f = lambda t: t.unflatten(-1, (m.num_heads, -1)).transpose(1, 2)
            h = F.scaled_dot_product_attention(f(m.q_proj(x)), f(m.k_proj(kv)), f(m.v_proj(kv)), is_causal=causal)
            return m.out_proj(h.transpose(1, 2).flatten(2))

        def forward(self, son, sequences):
            """son : (A, fenêtres, 750, 768). Les Q questions sont posées à chacun des A appels : le son n'est projeté qu'une fois.
            Rend (A, Q, réponses), -inf pour les réponses inexistantes."""
            A, W, Q, T = son.shape[0], son.shape[1], len(sequences), max(len(s[0]) for s in sequences)
            e = (son + self.fenetre[:W, None]).flatten(1, 2)
            ids = torch.full((Q, T), self.case, device=son.device)
            for i, (s, _) in enumerate(sequences):
                ids[i, :len(s)] = torch.tensor(s, device=son.device)
            x = self.dec.embed_tokens(ids) + self.dec.embed_positions.weight[:T]
            x = x[None].expand(A, -1, -1, -1).flatten(0, 1)  # (A x Q, T, d)
            for c in self.dec.layers:
                h = c.self_attn_layer_norm(x)
                x = x + self._attention(c.self_attn, h, h, causal=True)
                h = c.encoder_attn_layer_norm(x).unflatten(0, (A, Q)).flatten(1, 2)  # (A, Q x T, d)
                x = x + self._attention(c.encoder_attn, h, e).unflatten(1, (Q, T)).flatten(0, 1)
                x = x + c.fc2(F.gelu(c.fc1(c.final_layer_norm(x))))
            s = self.tete(self.dec.layer_norm(x))[..., 0].unflatten(0, (A, Q)).float()
            R = max(len(p) for _, p in sequences)
            pos = torch.tensor([p + [0] * (R - len(p)) for _, p in sequences], device=son.device)
            vide = torch.tensor([[k >= len(p) for k in range(R)] for _, p in sequences], device=son.device)
            return s.gather(2, pos[None].expand(A, -1, -1)).masked_fill(vide[None], -torch.inf)

    def cibles(Q, D, appr):
        """{question: distribution visée (appels, réponses)}. Le professeur est peu tranché (tout autour de 0,5) : on étale ses
        réponses avec la moyenne et l'écart-type des appels d'entraînement, pour garder son classement des appels."""
        cols, P, C = list(D["colonnes"]), D["professeur"], {}
        for qid, q in Q.items():
            if qid == "deces_reel":
                p = D["y"].astype(np.float32)
                C[qid] = np.stack([p, 1 - p], 1)
            elif q["type"] == "choice":
                p = P[:, [cols.index(f"{qid}={c}") for c in q["criteria"]]]
                C[qid] = p / p.sum(1, keepdims=True)
            else:
                v = np.clip(P[:, cols.index(qid)], 1e-5, 1 - 1e-5)
                l = np.log(v / (1 - v))
                p = 1 / (1 + np.exp(-1.5 * (l - l[appr].mean()) / l[appr].std()))
                if q["type"] == "noul":
                    C[qid] = np.stack([p, 1 - p], 1)
                else:  # échelle ordonnée : masse partagée entre les deux niveaux voisins
                    n = len(q["criteria"]) - 1
                    C[qid] = np.maximum(0, 1 - np.abs(p[:, None] * n - np.arange(n + 1)[None]))
        return {k: torch.tensor(v, dtype=torch.float32) for k, v in C.items()}

    def entrainer(modele, V, D, Q, appr, passages, graine=0, par_lot=4, par_appel=6, lr=3e-4, suivi=None):
        """À chaque pas : quelques appels, 1 à 3 fenêtres de son (pour savoir répondre tôt), l'issue réelle et des questions tirées au sort."""
        torch.manual_seed(graine)
        rng, C = np.random.default_rng(graine), cibles(Q, D, appr)
        params = [p for p in modele.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        pas = math.ceil(len(appr) / par_lot)
        plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / pas, max(0.02, 1 - i / (pas * passages))))
        autres = [q for q in Q if q != "deces_reel"]
        for p in range(passages):
            modele.train()
            for lot in np.array_split(rng.permutation(appr), pas):
                qs = ["deces_reel", *rng.choice(autres, min(par_appel - 1, len(autres)), replace=False)]
                son = torch.tensor(V[lot][:, :rng.integers(1, V.shape[1] + 1)], device=DEVICE).float()
                with autocast(torch.float16):
                    z = modele(son, [modele.sequence(Q[q], rng.permutation(len(options(Q[q])))) for q in qs])
                perte = 0
                for k, q in enumerate(qs):
                    c = C[q][lot].to(DEVICE)
                    perte = perte - (c * F.log_softmax(z[:, k, :c.shape[1]], -1)).sum(1).mean() * (2 if q == "deces_reel" else 1)
                echelle.scale(perte / len(qs)).backward()
                echelle.unscale_(opt)
                nn.utils.clip_grad_norm_(params, 1.0)
                echelle.step(opt)
                echelle.update()
                opt.zero_grad(set_to_none=True)
                plan.step()
            if suivi:
                suivi(p + 1)

    @torch.no_grad()
    def repondre(modele, V, Q, qui, fenetres):
        """{question: probabilités (appels, réponses)} en n'écoutant que les premières fenêtres."""
        modele.eval()
        seq, R = [modele.sequence(q) for q in Q.values()], []
        for lot in np.array_split(qui, math.ceil(len(qui) / 8)):
            with autocast(torch.float16):
                z = modele(torch.tensor(V[lot][:, :fenetres], device=DEVICE).float(), seq)
            R.append(torch.softmax(z, -1).cpu().numpy())
        R = np.concatenate(R)
        assert np.isfinite(R).all()
        return {q: R[:, k, :len(options(Q[q]))] for k, q in enumerate(Q)}

    def valeur(q, p):
        """Une valeur par appel : P(oui), ou gravité entre 0 et 1."""
        return p[:, 0] if q["type"] == "noul" else p @ np.linspace(0, 1, p.shape[1])

    def auc(y, s):
        r = np.argsort(np.argsort(s)) + 1
        return (r[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (1 - y).sum())

    echelle = torch.amp.GradScaler("cuda", init_scale=2.0 ** 12, enabled=DEVICE == "cuda")

    def questions(chemin):
        return {"deces_reel": REEL, **json.load(open(chemin, encoding="utf-8"))}


def essai(V, D, Q, dossier, passages, limite=None):
    """Sur l'entraînement du pli 0 seulement : 1/5 des événements servent de contrôle pour fixer le nombre de passages."""
    appr = np.where((D["pli"][0] != 0) & (D["secondes"] > 0))[0]
    controle = np.isin(D["groupe"][appr], np.random.default_rng(0).permutation(np.unique(D["groupe"][appr]))[::5])
    tr, va = appr[~controle], appr[controle]
    m, t0, cols = WhisperJev(dossier).to(DEVICE), time.time(), list(D["colonnes"])
    print("paramètres appris :", sum(p.numel() for p in m.parameters() if p.requires_grad), "|", len(tr), "appels, contrôle", len(va), flush=True)
    journal = []

    def suivi(p):
        R = repondre(m, V, Q, va, V.shape[1])
        rho = {q: np.corrcoef(np.argsort(np.argsort(valeur(Q[q], R[q]))), np.argsort(np.argsort(D["professeur"][va, cols.index(q)])))[0, 1]
               for q in Q if q in cols}
        journal.append((p, round(float(auc(D["y"][va], R["deces_reel"][:, 0])), 3), round(float(np.mean(list(rho.values()))), 3)))
        print(f"passage {p} : AUC décès {journal[-1][1]}, accord moyen avec le professeur {journal[-1][2]}, {time.time() - t0:.0f} s, "
              f"{(torch.cuda.max_memory_allocated() if DEVICE == 'cuda' else 0) / 1e9:.1f} Go", flush=True)

    entrainer(m, V, D, Q, tr[:limite], passages, suivi=suivi)
    return journal


def plis(V, D, Q, dossier, passages):
    """Les 5 plis de la répétition 0 : modèle complet, puis modèle appris sans les 3 questions NOUVELLES.
    Réponses hors pli à 30, 60 et 90 s, pour toutes les questions (même celles jamais apprises)."""
    n, res = len(D["y"]), {}
    for sans in (False, True):
        for k in range(5):
            appr = np.where((D["pli"][0] != k) & (D["secondes"] > 0))[0]
            test = np.where(D["pli"][0] == k)[0]
            Qa = {q: v for q, v in Q.items() if not (sans and q in NOUVELLES)}
            m = WhisperJev(dossier).to(DEVICE)
            entrainer(m, V, D, Qa, appr, passages, graine=k)
            for f in (1, 2, 3):
                for q, p in repondre(m, V, Q, test, f).items():
                    cle = f"{'sans3' if sans else 'complet'}|{f}|{q}"
                    res.setdefault(cle, np.full((n, p.shape[1]), np.nan, dtype=np.float32))[test] = p
            print("pli", k, "sans 3 questions" if sans else "complet", flush=True)
            del m
    assert all(np.isfinite(v).all() for v in res.values())
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    P = RACINE / "data" / "processed"
    if sys.argv[1] == "preparer":
        preparer()
    else:
        V = np.load(P / "audio_whisper-small.npy", mmap_mode="r")
        D, Q, dossier = dict(np.load(P / "audio_cibles.npz")), questions(RACINE / "src" / "questions.json"), RACINE / "models" / "whisper-small"
        if sys.argv[1] == "essai":  # nombre de passages, sur un contrôle pris dans l'entraînement du pli 0
            essai(np.ascontiguousarray(V), D, Q, dossier, int(sys.argv[2]) if len(sys.argv) > 2 else 12)
        elif sys.argv[1] == "plis":
            res = plis(np.ascontiguousarray(V), D, Q, dossier, int(sys.argv[2]) if len(sys.argv) > 2 else 5)
            np.savez(P / "whisper_jev.npz", **res)
            print("écrit", len(res), "tableaux", flush=True)
