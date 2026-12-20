"""Un vecteur par appel avec un BERT bidirectionnel gelé (gte-modernbert-base, Apache 2.0, 8192 tokens).

Sert de témoin : même famille d'encodeur que Laya, mais sans questions ni tête de décision.

    python src/bert_embeddings.py --mots 0 100 200      ->  data/processed/bert_<mots>.npy
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from materiel import DEVICE, autocast

RACINE = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--mots", type=int, nargs="+", default=[0])
a = ap.parse_args()

d = RACINE / "models" / "gte-modernbert-base"
tok = AutoTokenizer.from_pretrained(d)
modele = AutoModel.from_pretrained(d, attn_implementation="sdpa", dtype=torch.float32).to(DEVICE).eval()
modele.config.reference_compile = False  # pas de torch.compile
appels = [json.loads(l) for l in open(RACINE / "data" / "processed" / "appels.jsonl", encoding="utf-8")]

for n in a.mots:
    partiel = RACINE / "data" / "processed" / f"bert_{n}.partiel.npy"  # reprise après une coupure
    V, coupes = list(np.load(partiel)) if partiel.exists() else [], 0
    print(f"{n or 'tous les'} mots : reprise à {len(V)}/{len(appels)}", flush=True)
    for x in appels[len(V):]:
        t = " ".join(x["text"].split()[:n]) if n else x["text"]
        e = tok(t, truncation=True, max_length=8192, return_tensors="pt").to(DEVICE)
        coupes += e["input_ids"].shape[1] == 8192
        with torch.no_grad(), autocast(torch.float16):
            v = modele(**e).last_hidden_state[0, 0].float()  # vecteur [CLS], comme prévu par le modèle
        V.append(torch.nn.functional.normalize(v, dim=0).cpu().numpy())
        if len(V) % 50 == 0:
            np.save(partiel, np.stack(V))
            print(len(V), flush=True)
    V = np.stack(V)
    assert np.isfinite(V).all()
    np.save(RACINE / "data" / "processed" / f"bert_{n}.npy", V)
    partiel.unlink(missing_ok=True)
    print(f"bert, {n or 'tous les'} mots : {V.shape}, {coupes} appels tronqués à 8192 tokens", flush=True)
