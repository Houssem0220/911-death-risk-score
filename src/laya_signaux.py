"""Pose les questions de questions.json à chaque appel avec Laya (GPU conseillé, CPU possible).

Laya (Apache 2.0) est un encodeur bidirectionnel de type ModernBERT suivi d'une tête de décision :
il lit le texte et une question fermée, et rend une probabilité par réponse. Aucun appel réseau.

    python src/laya_signaux.py --modele laya --mots 0 100 200              fenêtres de 512 tokens
    python src/laya_signaux.py --modele laya-multilingual --mots 0 100 200  fenêtres de 1024 tokens
    python src/laya_signaux.py --modele laya-multilingual --max_len 8192   appel lu d'un seul bloc

Un appel plus long que la fenêtre est découpé. On garde, pour chaque question, le maximum et la moyenne
des fenêtres. Sortie : data/processed/<modele>_<max_len>_<mots>.csv
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from materiel import DEVICE

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "models" / "laya"))
from rl_common import QTYPES, build_model, build_sequence, collate_items, temp_bucket  # noqa: E402  (code de Laya, relu)

CHEVAUCHEMENT = 64  # tokens communs à deux fenêtres voisines


class Laya:
    def __init__(self, nom, max_len=None, precision="fp16", device=DEVICE):
        d = RACINE / "models" / nom
        self.cfg = json.loads((d / "rl_agent_config.json").read_text())
        self.max_len = max_len or self.cfg["max_len"]
        self.tok = AutoTokenizer.from_pretrained(d / "tokenizer")
        self.modele = build_model(self.cfg, encoder_dir=str(d / "encoder"))
        self.modele.load_state_dict(load_file(d / "model.safetensors"), strict=True)
        self.modele.to(device).eval()
        self.modele.encoder.config.reference_compile = False  # comme dans le code de Laya : pas de torch.compile
        self.device, self.amp = torch.device(device), precision == "fp16" and device == "cuda"

    def preparer(self, textes, questions):
        """Une séquence par (appel, fenêtre, question). Toutes les questions voient les mêmes fenêtres."""
        tetes = {}
        for qid, q in questions.items():
            q = {"t": q["type"], "ins": q["instructions"], "crit": q.get("criteria")}
            ids, marques = build_sequence(self.tok, "", q, self.max_len, self.cfg["head_max_len"])
            tetes[qid] = (ids[:-1], marques, QTYPES[q["t"]])
        place = self.max_len - max(len(t[0]) for t in tetes.values()) - 1
        items, coupes = [], 0
        for a, texte in enumerate(textes):
            t = self.tok(texte.replace(self.tok.mask_token, " "), add_special_tokens=False)["input_ids"]
            debuts = [0] if len(t) <= place else list(range(0, len(t) - CHEVAUCHEMENT, place - CHEVAUCHEMENT))
            coupes += len(debuts) > 1
            for f, i in enumerate(debuts):
                for qid, (tete, marques, qt) in tetes.items():
                    items.append({"ids": tete + t[i:i + place] + [self.tok.sep_token_id], "markers": marques, "qtype": qt,
                                  "target": [0.0] * len(marques), "label": -1, "episode": 0, "ep_step": 0, "cle": (a, f, qid)})
        return items, coupes

    @torch.no_grad()
    def predire(self, items, max_tokens=8192, suivi=True):
        """Probabilités calibrées par Laya, dans l'ordre des items."""
        ordre = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
        sortie, i, t0, vus = [None] * len(items), 0, time.time(), 0
        total, dernier = sum(len(x["ids"]) for x in items), t0
        while i < len(ordre):
            j = i + 1
            while j < len(ordre) and j - i < 64 and len(items[ordre[j]]["ids"]) * (j + 1 - i) <= max_tokens:
                j += 1
            lot = [items[k] for k in ordre[i:j]]
            b = collate_items([lot], self.tok.pad_token_id)
            x = [b[c].to(self.device) for c in ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")]
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                logits = self.modele(*x)[0].float().cpu().numpy()
            for k, it, z in zip(ordre[i:j], lot, logits):
                n, qt = len(it["markers"]), it["qtype"]
                z = z[:n] / self.cfg["temperature_by_options"].get(temp_bucket(qt, n), self.cfg["temperature"][qt])
                p = np.exp(z - z.max())
                sortie[k] = p / p.sum()
                vus += len(it["ids"])
            i = j
            if suivi and (time.time() - dernier > 60 or i == len(ordre)):
                dernier = time.time()
                print(f"  {i}/{len(ordre)} séquences, {vus / (dernier - t0):.0f} tokens/s, reste {(total - vus) * (dernier - t0) / vus / 60:.1f} min", flush=True)
        assert all(np.isfinite(p).all() for p in sortie), "valeurs non finies"
        return sortie


def resumer(items, probas, questions, n_appels):
    """Une ligne par appel : maximum et moyenne sur les fenêtres."""
    vals = [{} for _ in range(n_appels)]
    for it, p in zip(items, probas):
        a, _, qid = it["cle"]
        q = questions[qid]
        if q["type"] == "noul":
            r = {qid: p[1]}
        elif q["type"] == "score":
            r = {qid: float((np.arange(len(p)) * p).sum() / (len(p) - 1))}
        else:
            r = {f"{qid}={c}": v for c, v in zip(q["criteria"], p)}
        for c, v in r.items():
            vals[a].setdefault(c, []).append(float(v))
    return [{f"{c}__{nom}": round(float(f(v)), 5) for c, v in ligne.items() for nom, f in (("max", np.max), ("moy", np.mean))} for ligne in vals]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", required=True, choices=["laya", "laya-multilingual"])
    ap.add_argument("--max_len", type=int)
    ap.add_argument("--mots", type=int, nargs="+", default=[0], help="nombre de premiers mots lus, 0 = appel complet")
    a = ap.parse_args()
    questions = json.loads((RACINE / "src" / "questions.json").read_text(encoding="utf-8"))
    appels = [json.loads(l) for l in open(RACINE / "data" / "processed" / "appels.jsonl", encoding="utf-8")]
    m = Laya(a.modele, a.max_len)
    for n in a.mots:
        f = RACINE / "data" / "processed" / f"{a.modele}_{m.max_len}_{n}.csv"
        partiel = f.with_suffix(".partiel.jsonl")  # une ligne par appel terminé, pour reprendre après une coupure
        faits = [json.loads(l) for l in open(partiel, encoding="utf-8")] if partiel.exists() else []
        assert [x["call"] for x in faits] == [x["call"] for x in appels[:len(faits)]], f"{partiel} ne correspond pas aux appels"
        print(f"{a.modele}, fenêtre {m.max_len}, {n or 'tous les'} mots : reprise à {len(faits)}/{len(appels)}", flush=True)
        t0, debut = time.time(), len(faits)
        while len(faits) < len(appels):
            lot = appels[len(faits):len(faits) + 50]
            items, _ = m.preparer([" ".join(x["text"].split()[:n]) if n else x["text"] for x in lot], questions)
            lignes = [{"call": x["call"], **l} for x, l in zip(lot, resumer(items, m.predire(items, suivi=False), questions, len(lot)))]
            with open(partiel, "a", encoding="utf-8") as h:
                h.writelines(json.dumps(l) + "\n" for l in lignes)
            faits += lignes
            reste = (time.time() - t0) / (len(faits) - debut) * (len(appels) - len(faits)) / 60
            print(f"  {len(faits)}/{len(appels)} appels, reste {reste:.0f} min", flush=True)
        with open(f, "w", encoding="utf-8", newline="") as h:
            w = csv.DictWriter(h, list(faits[0]))
            w.writeheader()
            w.writerows(faits)
        partiel.unlink(missing_ok=True)
        print("écrit", f.name, flush=True)
