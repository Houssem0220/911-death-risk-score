"""UltraBERT (Apache 2.0) : les 16 questions de questions.json, et un vecteur par appel.

- Questions : UltraBERT-JEV 380M, modèle de décision. Chaque réponse possible est précédée d'un masque, et le modèle
  dit si « yes » ou « no » irait à cette place. Contexte de 32 768 tokens : l'appel est lu d'un seul bloc.
- Vecteurs : UltraBERT-Embed 150M, équivalent direct de gte-modernbert-base (bert_embeddings.py).

Demande transformers >= 5.20. GPU conseillé (sur CPU : environ 25 fois plus lent).

    python src/ultrabert_signaux.py                                  -> data/processed/ultrabert-jev_<mots>.csv et bert_ultra_<mots>.npy
    python src/ultrabert_signaux.py --questions questions_v2.json    -> data/processed/ultrabert-jev-v2_<mots>.csv (36 questions)

Lots de 100 appels gardés dans data/processed/_lots/ : relancer la commande reprend où elle s'était arrêtée.
"""
import numpy as np
import torch
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

from materiel import DEVICE


def couper(texte, mots):
    return " ".join(texte.split()[:mots]) if mots else texte


def _lots(longueurs, max_tokens):
    """Indices groupés par longueur voisine, sans dépasser max_tokens par lot (remplissage compris)."""
    lot = []
    for i in sorted(range(len(longueurs)), key=lambda i: longueurs[i]):
        if lot and longueurs[i] * (len(lot) + 1) > max_tokens:
            yield lot
            lot = []
        lot.append(i)
    if lot:
        yield lot


def options(q):
    """Réponses proposées au modèle, dans l'ordre."""
    if q["type"] == "noul":
        return ["Yes", "No"]
    return list(q["criteria"]) if q["type"] == "score" else [f"{c}: {d}" for c, d in q["criteria"].items()]


class UltraJev:
    """Poids en fp32 et tête en fp32 : les logits valent environ 200, une précision plus faible fausse les réponses."""

    def __init__(self, dossier, device=DEVICE):
        self.tok = AutoTokenizer.from_pretrained(dossier)
        self.m = AutoModelForMaskedLM.from_pretrained(dossier, dtype=torch.float32, attn_implementation="sdpa").to(device).eval()
        self.oui, self.non = (self.tok(t, add_special_tokens=False)["input_ids"][0] for t in (" yes", " no"))
        self.device, self.autocast = device, True

    def prompt(self, texte, question, opts):
        """Format exact de la fiche du modèle."""
        texte = texte.replace(self.tok.mask_token, " ")
        return (f"State: {texte}\n\n{question}\nMark the correct option with yes and every other option with no.\nOptions:\n"
                + "\n".join(f"[{k}] {self.tok.mask_token} {o}" for k, o in enumerate(opts, 1)))

    @torch.no_grad()
    def scores(self, prompts, max_tokens=16384):
        """Pour chaque prompt, « yes » moins « no » au masque de chaque option."""
        ids = [self.tok(p)["input_ids"] for p in prompts]
        assert max(map(len, ids)) <= 32768, "appel plus long que le contexte"
        sortie, poids = [None] * len(ids), self.m.head.decoder.weight
        for lot in _lots([len(x) for x in ids], max_tokens):
            e = self.tok.pad({"input_ids": [ids[i] for i in lot]}, padding_side="right", return_tensors="pt").to(self.device)
            e["attention_mask"] = (torch.arange(e["input_ids"].shape[1])[None] < torch.tensor([len(ids[i]) for i in lot])[:, None]).long().to(self.device)
            with torch.autocast("cuda" if self.device == "cuda" else "cpu", dtype=torch.bfloat16, enabled=self.autocast and self.device == "cuda"):
                h = self.m.model(**e).last_hidden_state
            for r, i in enumerate(lot):
                masques = (e["input_ids"][r] == self.tok.mask_token_id).nonzero()[:, 0]
                z = self.m.head(h[r, masques].float())
                sortie[i] = (z[:, self.oui] - z[:, self.non]).double().cpu().numpy()
        assert poids.dtype == torch.float32 and all(np.isfinite(s).all() for s in sortie)
        return sortie

    @staticmethod
    def probas(s):
        """Normalisation de cette version du modèle : sigmoïde de chaque score, divisée par la somme."""
        l = -np.logaddexp(0, -s)
        p = np.exp(l - l.max())
        return p / p.sum()

    def signaux(self, textes, questions, **k):
        """Une ligne par appel : une valeur par question fermée, la gravité entre 0 et 1, une probabilité par type."""
        cles = [(a, qid) for a in range(len(textes)) for qid in questions]
        s = self.scores([self.prompt(textes[a], questions[q]["instructions"], options(questions[q])) for a, q in cles], **k)
        lignes = [{} for _ in textes]
        for (a, qid), x in zip(cles, s):
            q, p = questions[qid], self.probas(x)
            assert len(p) == len(options(q))
            if q["type"] == "noul":
                lignes[a][qid] = float(p[0])
            elif q["type"] == "score":
                lignes[a][qid] = float((np.arange(len(p)) * p).sum() / (len(p) - 1))
            else:
                lignes[a].update({f"{qid}={c}": float(v) for c, v in zip(q["criteria"], p)})
        return lignes


@torch.no_grad()
def vecteurs(dossier, textes, device=DEVICE):
    """Vecteur [CLS] normalisé de chaque texte, sans instruction, comme pour gte-modernbert-base."""
    tok = AutoTokenizer.from_pretrained(dossier)
    m = AutoModel.from_pretrained(dossier, dtype=torch.float32, attn_implementation="sdpa").to(device).eval()
    V = []
    for t in textes:
        e = tok(t, truncation=True, max_length=32768, return_tensors="pt").to(device)
        V.append(torch.nn.functional.normalize(m(**e).last_hidden_state[0, 0].float(), dim=0).cpu().numpy())
    V = np.stack(V)
    assert np.isfinite(V).all()
    return V


if __name__ == "__main__":
    import argparse
    import csv
    import hashlib
    import json
    import sys
    import time
    from pathlib import Path

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="questions.json")
    ap.add_argument("--mots", type=int, nargs="+", default=[0, 200, 100], help="0 : appel complet")
    a = ap.parse_args()
    ici = Path(__file__).resolve().parent
    sorties = ici.parent / "data" / "processed"
    LOT = 100
    appels = [json.loads(l) for l in open(sorties / "appels.jsonl", encoding="utf-8")]
    Q = {k: v for k, v in json.load(open(ici / a.questions, encoding="utf-8")).items() if not k.startswith("_")}
    h = hashlib.sha256()
    for f in (ici / "ultrabert_signaux.py", ici / a.questions, sorties / "appels.jsonl"):
        h.update(f.read_bytes())
    lots = sorties / "_lots" / "ultrabert" / h.hexdigest()[:12]  # empreinte des données : pas de mélange si elles changent
    suffixe = "" if a.questions == "questions.json" else "-" + Path(a.questions).stem.removeprefix("questions_")
    noms = ["ultrabert-jev", "ultrabert-embed"] if not suffixe else ["ultrabert-jev"]  # autre jeu de questions : mêmes vecteurs
    for mots in a.mots:
        for nom in noms:
            d, jev = ici.parent / "models" / nom, None
            for debut in range(0, len(appels), LOT):
                f = lots / f"{nom}_{mots}_{debut:04d}.json"
                if f.exists():
                    continue
                t0, lot = time.time(), appels[debut:debut + LOT]
                textes = [couper(x["text"], mots) for x in lot]
                if nom == "ultrabert-jev":
                    jev = jev or UltraJev(str(d))
                    valeurs = jev.signaux(textes, Q)
                else:
                    valeurs = [[float(x) for x in v] for v in vecteurs(str(d), textes)]
                f.parent.mkdir(parents=True, exist_ok=True)
                f.with_suffix(".tmp").write_text(json.dumps({"appels": [x["call"] for x in lot], "valeurs": valeurs}))
                f.with_suffix(".tmp").replace(f)
                print(f"{nom}, {mots or 'tous les'} mots, appels {debut}+ : {time.time() - t0:.0f} s", flush=True)
            R = [json.loads((lots / f"{nom}_{mots}_{d0:04d}.json").read_text()) for d0 in range(0, len(appels), LOT)]
            ordre, valeurs = [c for r in R for c in r["appels"]], [v for r in R for v in r["valeurs"]]
            assert ordre == [x["call"] for x in appels]
            if nom == "ultrabert-embed":
                np.save(sorties / f"bert_ultra_{mots}.npy", np.array(valeurs, dtype=np.float32))
            else:
                with open(sorties / f"ultrabert-jev{suffixe}_{mots}.csv", "w", encoding="utf-8", newline="") as s:
                    w = csv.DictWriter(s, ["call", *valeurs[0]])
                    w.writeheader()
                    w.writerows({"call": c, **{k: f"{v:.8g}" for k, v in l.items()}} for c, l in zip(ordre, valeurs))
            print("écrit", nom, mots, flush=True)
            del jev
