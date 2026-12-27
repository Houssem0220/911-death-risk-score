"""Latence de chaque modèle, un appel à la fois (lot de 1, modèles déjà chargés). Demande une carte NVIDIA.

    python src/latence.py          ->  data/processed/son_seul/calcul/latence.json
    python src/latence_tableau.py  ->  le tableau (copie publiée : data/processed/latence/latence.json)

Nos mesures : une tranche MIG 1g.10gb (1/7 d'A100) et 4 cœurs CPU ; sur une autre machine, les temps changent.
Échantillon : 24 appels
pris à rangs réguliers dans l'ordre des durées (du plus court au plus long), mêmes appels pour tous les modèles.
Textes : notre transcription du son (recette exacte, asr/large-v3-exact), lue comme dans le projet (100 mots, 200 mots,
appel complet). Chaque mesure est précédée d'un échauffement. Aucune étiquette n'est utilisée.

  asr_gpu    faster-whisper (float16), recette exacte, de large-v3 à tiny : appel entier, décodage compris
  morceau    faster-whisper sur 30 s d'audio déjà décodé : le pas de mise à jour d'un score en direct
  harrier    harrier 0.6B (float32 comme dans le projet) : m100, m200, complet (blocs de 256 mots)
  jev        UltraBERT-JEV, 16 questions (une passe par question) : m100, m200, complet
  cpu        les mêmes sur 4 cœurs : Whisper int8 (appels courts), harrier et JEV (appels de 10 min au plus)
  attente    sur les 700 appels : secondes d'audio avant le 100e et le 200e mot (fin du segment qui les contient)
"""
import json
import os
import sys
import time

import numpy as np

import son_seul as S

N_APPELS = 24
ASR = ["large-v3", "large-v3-turbo", "small", "base", "tiny"]
SORTIE = S.DATA / "latence.json"


def journal(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def echantillon():
    L = S.liste()
    d = {c: S.transcription("large-v3-exact", c)["duree"] for c in L}
    o = sorted(L, key=d.get)
    rangs = np.linspace(0, len(o) - 1, N_APPELS).round().astype(int)
    return [o[r] for r in rangs], d


def chrono(f, *a, sync=None):
    t0 = time.perf_counter()
    r = f(*a)
    if sync:
        sync()
    return time.perf_counter() - t0, r


def lectures(c):
    t = S.texte_complet(S.transcription("large-v3-exact", c))
    return {"m100": " ".join(t.split()[:100]), "m200": " ".join(t.split()[:200]), "complet": t}


def attente():
    out = {}
    for c in S.liste():
        n, r = 0, {}
        for s in S.transcription("large-v3-exact", c)["segments"]:
            n += len(s["text"].split())
            for k in (100, 200):
                if n >= k and k not in r:
                    r[k] = s["end"]
        out[c] = r
    return out


def mesurer_asr(R, appels, d, device):
    from faster_whisper import WhisperModel

    for nom in ASR if device == "cuda" else ["tiny", "base", "small", "large-v3-turbo", "large-v3"]:
        m = WhisperModel(S.whisper_rapide(nom), device=device, compute_type="float16" if device == "cuda" else "int8", cpu_threads=4)
        run = lambda c: list(m.transcribe(str(S.AUDIO / f"{c}.mp3"), language="en", vad_filter=False,
                                          condition_on_previous_text=False)[0])
        if device == "cuda":
            liste_ = appels
        else:  # sur CPU : appels de 3 min au plus, et seulement 2 pour large-v3 (plusieurs minutes par appel)
            liste_ = [c for c in appels if d[c] <= 180][:2 if nom in ("large-v3", "large-v3-turbo") else 6]
        run(liste_[0])  # échauffement
        for c in liste_:
            t, _ = chrono(run, c)
            R.setdefault(f"asr_{device}", {}).setdefault(nom, {})[c] = t
        if device == "cuda" and nom in ("large-v3", "large-v3-turbo", "small"):
            for c in appels[-10:]:  # appels longs : 10 morceaux de 30 s pris au milieu
                x = S.lire_pyav(c)
                mil = max(0, len(x) // 2 - 15 * S.SR)
                t, _ = chrono(lambda z: list(m.transcribe(z, language="en", vad_filter=False,
                                                          condition_on_previous_text=False)[0]), x[mil:mil + 30 * S.SR])
                R.setdefault("morceau_30s", {}).setdefault(nom, []).append(t)
        journal(device, nom, "médiane", round(float(np.median(list(R[f"asr_{device}"][nom].values()))), 2), "s")
        del m
        SORTIE.write_text(json.dumps(R))


def mesurer_texte(R, appels, d, device):
    """harrier d'abord, puis déchargé avant JEV16 (sur 10 Go, les deux ensemble ne laissent pas la place à un appel de 2 h)."""
    import torch

    import ultrabert_signaux as U

    torch.set_num_threads(4)
    sync = torch.cuda.synchronize if device == "cuda" else None
    T = {c: lectures(c) for c in appels}

    def serie(mod, f):
        for lec in ("m100", "m200", "complet"):
            liste_ = appels if (device == "cuda" or lec != "complet") else [c for c in appels if d[c] <= 600]
            f[lec](T[liste_[0]][lec])  # échauffement
            for c in liste_:
                t, _ = chrono(f[lec], T[c][lec], sync=sync)
                R.setdefault(f"{mod}_{device}", {}).setdefault(lec, {})[c] = t
            journal(device, mod, lec, "médiane", round(float(np.median(list(R[f"{mod}_{device}"][lec].values()))), 3), "s")
            SORTIE.write_text(json.dumps(R))

    E, m0, consigne = S.harrier()  # vérifie les poids ; cette copie est sur le GPU : la libérer
    del m0
    torch.cuda.empty_cache()
    m = E.charger_modele("harrier-oss-v1-0.6b", device=device)
    serie("harrier", {"m100": lambda t: E.encoder(m, [t], consigne), "m200": lambda t: E.encoder(m, [t], consigne),
                      "complet": lambda t: S.blocs(E, m, consigne, [t])})
    del m
    if device == "cuda":
        torch.cuda.empty_cache()
    Q = {k: v for k, v in json.load(open(S.CODE / "questions.json", encoding="utf-8")).items() if not k.startswith("_")}
    jev = U.UltraJev(str(S.poids(*S.JEV, S.RACINE / "models" / "ultrabert-jev", ["*.json", "model.safetensors"])), device=device)
    serie("jev", {k: (lambda t: jev.signaux([U.couper(t, 0)], Q)) for k in ("m100", "m200", "complet")})
    R.setdefault("mots", {}).update({c: {k: len(v.split()) for k, v in T[c].items()} for c in appels})
    R.setdefault("tokens_complet", {}).update({c: len(jev.tok(T[c]["complet"])["input_ids"]) for c in appels})
    del jev
    if device == "cuda":
        torch.cuda.empty_cache()


def main():
    import torch

    R = json.loads(SORTIE.read_text()) if SORTIE.exists() else {}
    appels, d = echantillon()
    R["appels"], R["duree"] = appels, {c: d[c] for c in appels}
    R["materiel"] = {"gpu": torch.cuda.get_device_name(0), "cpu": os.cpu_count(), "cpu_utilises": 4}
    R["attente"] = attente()
    SORTIE.write_text(json.dumps(R))
    journal("échantillon :", [round(d[c]) for c in appels])
    mesurer_texte(R, appels, d, "cuda")
    mesurer_asr(R, appels, d, "cuda")
    mesurer_texte(R, appels, d, "cpu")
    mesurer_asr(R, appels, d, "cpu")
    SORTIE.write_text(json.dumps(R))
    journal("fin")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
