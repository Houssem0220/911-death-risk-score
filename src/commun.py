"""Données et évaluation partagées par les notebooks.

Reprend exactement les choix du notebook 01 : 700 appels, événements regroupés, mêmes plis.
"""
import html
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

RACINE = Path(__file__).resolve().parents[1]
RAW = RACINE / "data" / "raw"
PROCESSED = RACINE / "data" / "processed"

# Même événement, textes différents : paires validées à la lecture des descriptions (notebook 01)
MEME_EVENEMENT = [("call_260", "call_263"), ("call_24", "call_25"), ("call_281", "call_288"),
                  ("call_539", "call_569"), ("call_388", "call_477"), ("call_359", "call_363")]
# call_363 : témoignage, pas un appel. call_474 et call_724 : audio d'un autre événement.
EXCLUS = ["call_363", "call_474", "call_724"]

# Type approximatif, déduit du titre puis de la description. Analyse seulement, jamais une entrée du modèle.
TYPES = [
    ("Violence, arme", r"shoot|shot|murder|stab|homicid|gunman|with gun|sniper|beat|strangl|assault|officer down|killing|hostage|massacre|slay"),
    ("Noyade, eau", r"drown|sinking|swept|water rescue"),
    ("Feu, explosion, gaz", r"\bfire\b|explosion|carbon monoxide|gas main|burning"),
    ("Accident, transport", r"crash|accident|collision|plane|train|pile-up|derail|wrong-way|run over|\bdui\b|stuck accelerator"),
    ("Médical", r"cpr|heart|chok|overdos|baby|infant|deliver|breath|unconscious|illness|seizure|medical|diabet|birth|collaps|not respond|poison|allerg|suicid|bite|attack"),
    ("Vol, intrusion, enlèvement", r"burglar|robber|intruder|invasion|kidnap|abduct|missing|carjack|pursuit|stolen|home alone|hiding|chase|break-in|lost"),
]


def _type(titre, description):
    for source in (titre, description):
        for nom, motif in TYPES:
            if re.search(motif, source, re.I):
                return nom
    return "Autre"


def charger():
    """Un appel par ligne : call, text, y (1 si deaths >= 1), groupe (événement), type, n_mots."""
    meta = pd.read_csv(RAW / "911_metadata.csv", dtype=str, keep_default_na=False)
    df = meta.merge(pd.read_csv(RAW / "transcriptions" / "transcripts.csv"), on="file_name")
    df = df[df.deaths != ""].reset_index(drop=True)
    df["call"] = df.file_name.str.removesuffix(".mp3")
    df["y"] = (df.deaths.astype(float) >= 1).astype(int)
    df["n_mots"] = df.text.str.split().str.len()
    df["type"] = [_type(html.unescape(a).strip(), html.unescape(b).strip(" –-")) for a, b in zip(df.title, df.description)]

    X = TfidfVectorizer(ngram_range=(3, 5), sublinear_tf=True).fit_transform(df.text)
    lien = np.triu((X @ X.T).toarray(), 1) > 0.5
    pos = {c: k for k, c in enumerate(df.call)}
    for a, b in MEME_EVENEMENT:
        lien[pos[a], pos[b]] = True
    df["groupe"] = connected_components(lien, directed=False)[1]
    df = df[~df.call.isin(EXCLUS)].reset_index(drop=True)
    return df[["call", "text", "y", "groupe", "type", "n_mots"]]


def premiers_mots(textes, n):
    return [" ".join(t.split()[:n]) for t in textes]


def coeurs():
    """Cœurs vraiment disponibles : sous Slurm ou taskset, moins que os.cpu_count()."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def plis(y, groupes, rep=5, k=5):
    """(répétition, indices d'entraînement, indices de test). Un événement n'est jamais des deux côtés."""
    return [(r, tr, te) for r in range(rep)
            for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=r).split(np.zeros(len(y)), y, groupes)]


def auc(y, s):
    """AUC de chaque répétition (une ligne de s par répétition), puis moyenne."""
    s = np.atleast_2d(s)
    n1, n0 = y.sum(), (1 - y).sum()
    return ((rankdata(s, axis=1)[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)).mean()


def auc_intra(y, s, types):
    """AUC en ne comparant que des appels du même type (moyenne pondérée par le nombre de paires)."""
    num = den = 0.0
    for t in np.unique(types):
        m = types == t
        paires = y[m].sum() * (1 - y[m]).sum()
        if paires:
            num += paires * auc(y[m], np.atleast_2d(s)[:, m])
            den += paires
    return num / den


def tirages(groupes, B=1000, graine=0):
    """Rééchantillonnages d'événements entiers. Les mêmes pour tous les modèles, pour des comparaisons appariées."""
    groupes, rng = np.asarray(groupes), np.random.default_rng(graine)
    u = np.unique(groupes)
    idx = {g: np.where(groupes == g)[0] for g in u}
    return [np.concatenate([idx[g] for g in rng.choice(u, len(u))]) for _ in range(B)]
