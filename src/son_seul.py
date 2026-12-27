"""Le son seul suffit-il ? Toutes les étapes GPU. Aucune étiquette n'est utilisée ici.

Deux voies, comparées aux modèles texte sur les mêmes plis (évaluation sans GPU : src/son_seul_evaluer.py) :
  A. Le son, transcrit par nous (faster-whisper), puis les mêmes modèles texte : harrier 0.6B (blocs de 256 mots) et
     UltraBERT-JEV (16 questions). Recette principale « large-v3-exact » : celle de la transcription fournie
     (faster-whisper 1.2.1, CTranslate2 4.7.1, large-v3 en float16, language="en", vad_filter=False,
     condition_on_previous_text=False). Autres tailles de Whisper pour la latence.
  B. Aucun texte à la prédiction : un « élève » lit les états de l'encodeur Whisper large-v3 (fenêtres de 30 s) et
     apprend à produire le vecteur harrier du texte de la fenêtre. Le texte ne sert qu'à l'entraînement (distillation,
     sans étiquette). Validation croisée : le vecteur d'un appel vient d'un élève qui n'a jamais entendu son événement.

    python src/son_seul.py entrees                                  liste des appels, texte fourni, plis de l'élève
    python src/son_seul.py asr --modele large-v3-exact [--workers 2]  transcription (GPU, environ 5 s par minute de son)
    python src/son_seul.py asr --modele small|base|tiny|large-v3-turbo
    python src/son_seul.py traits --source large-v3-exact          harrier et UltraBERT-JEV sur notre transcription
    python src/son_seul.py traits --source fournie                 contrôle : le texte fourni par la même chaîne
    python src/son_seul.py traits --source large-v3                cibles de l'élève (transcription de src/complets.py)
    python src/son_seul.py encodeur                                 voie B : états de l'encodeur (environ 11 Go)
    python src/son_seul.py eleve [--plis 0,1,2,3,4]                 voie B : un élève par pli (GPU de 24 Go conseillé)
    python src/son_seul.py qualite                                  taux d'erreur de mots contre le texte fourni

Sorties dans data/processed/son_seul/calcul/ (asr/, feats/, enc/, eleve/) ; les mp3 sont lus dans data/raw/kaggle/.
La transcription « large-v3 » (mots horodatés, lectures à t secondes) est celle de src/complets.py.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
RACINE = CODE.parent
DATA = Path(os.environ.get("ESENSIA_DATA", RACINE / "data" / "processed" / "son_seul" / "calcul"))
ENTREES = DATA / "entrees"  # liste.json, fournies.jsonl, plis_eleve.json (étape « entrees »)
AUDIO = RACINE / "data" / "raw" / "kaggle" / "911_recordings"
COMPLETS = RACINE / "data" / "processed" / "complets"  # transcription large-v3 avec mots horodatés (src/complets.py)
ASR, FEATS, ENC, ELEVE = (DATA / d for d in ("asr", "feats", "enc", "eleve"))
SR = 16000
TEMPS = (30, 60, 90, 120, 180, 300)  # secondes écoulées
PREFIXES = tuple(int(x) for x in os.environ.get("SON_PREFIXES", "30,60,120,300").split(","))  # vrai direct : seul ce début est transcrit
FEN, PAS_FEN = 30, 10  # fenêtres de l'élève : 30 s, toutes les 10 s
REDUC = 4  # 4 trames de 20 ms -> une de 80 ms
TRAMES_FEN = FEN * 50 // REDUC  # 375
HARRIER = ("microsoft/harrier-oss-v1-0.6b", "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee",
           "6bb124227f33c3dbf7fbbd38119b2afa8be959e93666d3c9be7142b66708b66c")
JEV = ("Athekunal/ultrabert-jev-380m-sigmoid-norm", "2f333c6d8357032372d25a77b498632efdf771e7",
       "f018fc23d47f0186dfc9a1498efde89bd17066c207f94305f4db97d090cb1419")
sys.path.insert(0, str(CODE))
from materiel import DEVICE, modele, type_calcul_whisper, whisper_rapide  # noqa: E402


def liste():
    return json.loads((ENTREES / "liste.json").read_text())


def journal(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ecrire_atomique(f, ecrire):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    ecrire(tmp)
    tmp.rename(f)


# ---------------------------------------------------------------------------------------------------------------------
# Audio et transcription
# ---------------------------------------------------------------------------------------------------------------------
def lire(c):
    """Comme complets.py (soundfile, moyenne des canaux, soxr), avec repli sur PyAV pour call_239 (QuickTime)."""
    import soundfile as sf
    import soxr

    f = AUDIO / f"{c}.mp3"
    try:
        x, sr = sf.read(f, dtype="float32", always_2d=True)
        x = soxr.resample(x.mean(1), sr, SR)
    except Exception:
        from faster_whisper import decode_audio

        x = decode_audio(str(f), sampling_rate=SR)
    return np.clip(x, -1, 1).astype(np.float32)


def lire_pyav(c):
    """Comme faster_whisper.decode_audio (PyAV, s16 mono 16 kHz, /32768), mais un rééchantillonneur par format d'entrée :
    call_521 est fait de deux mp3 collés (48 kHz puis 44,1 kHz à 47,9 s), ce que la file de decode_audio refuse et que
    soundfile lit tout entier à 48 kHz (la fin devient inexploitable)."""
    import av

    morceaux, R = [], {}
    with av.open(str(AUDIO / f"{c}.mp3"), mode="r", metadata_errors="ignore") as ct:
        for fr in ct.decode(audio=0):
            k = (fr.sample_rate, fr.layout.name, fr.format.name)
            if k not in R:
                R[k] = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=SR)
            morceaux += [o.to_ndarray().reshape(-1) for o in R[k].resample(fr)]
        for r in R.values():
            morceaux += [o.to_ndarray().reshape(-1) for o in r.resample(None)]
    return (np.concatenate(morceaux).astype(np.float32) / 32768.0)


def _transcrire(modele, appels, prefixes, rang):
    from faster_whisper import WhisperModel

    m = WhisperModel(whisper_rapide(modele), device=DEVICE, compute_type=type_calcul_whisper(), cpu_threads=4)
    for c in appels:
        cibles = [(ASR / (modele if not p else f"{modele}_p{p}") / f"{c}.json", p) for p in prefixes]
        if all(f.exists() for f, _ in cibles):
            continue
        x = lire(c)
        for f, p in cibles:
            if f.exists():
                continue
            t0 = time.time()
            # réglages de complets.py : seuls la langue et l'horodatage des mots changent les défauts
            segs, _ = m.transcribe(x[:p * SR] if p else x, language="en", word_timestamps=True)
            S, M = [], []
            for s in segs:
                S.append({"start": s.start, "end": s.end, "text": s.text, "avg_logprob": s.avg_logprob,
                          "no_speech_prob": s.no_speech_prob, "compression_ratio": s.compression_ratio})
                M += [(w.start, w.end, w.word, w.probability) for w in (s.words or [])]
            d = (min(len(x), p * SR) if p else len(x)) / SR
            ecrire_atomique(f, lambda t: t.write_text(json.dumps({"segments": S, "mots": M, "duree": d}, ensure_ascii=False)))
            journal(f"[{rang}] {modele} {c} p={p}: {d:.0f} s audio en {time.time() - t0:.1f} s, {len(M)} mots")


def _transcrire_exact(appels, rang):
    """Recette de la transcription fournie (data/raw/transcriptions/README.txt) : faster-whisper 1.2.1, CTranslate2
    4.7.1, large-v3 en float16, le mp3 décodé par faster-whisper (PyAV), language="en", vad_filter=False,
    condition_on_previous_text=False, tout le reste par défaut, segments joints par des espaces. Pas de mots horodatés."""
    import ctranslate2
    import faster_whisper
    from faster_whisper import WhisperModel

    assert (faster_whisper.__version__, ctranslate2.__version__) == ("1.2.1", "4.7.1")
    m = WhisperModel(whisper_rapide("large-v3"), device=DEVICE, compute_type=type_calcul_whisper(), cpu_threads=4)
    for c in appels:
        f = ASR / "large-v3-exact" / f"{c}.json"
        if f.exists():
            continue
        t0 = time.time()
        decodage = "pyav"
        try:
            segs, info = m.transcribe(str(AUDIO / f"{c}.mp3"), language="en", vad_filter=False, condition_on_previous_text=False)
            S = [{"start": s.start, "end": s.end, "text": s.text, "avg_logprob": s.avg_logprob, "no_speech_prob": s.no_speech_prob,
                  "compression_ratio": s.compression_ratio} for s in segs]
        except ValueError as e:  # PyAV 13.1 : « Frame does not match AudioFifo parameters » sur quelques mp3
            journal(f"[{rang}] exact {c}: PyAV refuse ({e}), décodage PyAV morceau par morceau")
            decodage = "pyav-morceaux"
            segs, info = m.transcribe(lire_pyav(c), language="en", vad_filter=False, condition_on_previous_text=False)
            S = [{"start": s.start, "end": s.end, "text": s.text, "avg_logprob": s.avg_logprob, "no_speech_prob": s.no_speech_prob,
                  "compression_ratio": s.compression_ratio} for s in segs]
        ecrire_atomique(f, lambda t: t.write_text(json.dumps({"segments": S, "mots": [], "duree": info.duration,
                                                             "decodage": decodage}, ensure_ascii=False)))
        journal(f"[{rang}] exact {c}: {info.duration:.0f} s audio en {time.time() - t0:.1f} s ({decodage})")


def _transcrire_lot(modele, appels, rang):
    """Réglage de production, choisi d'avance : faster-whisper par lots (BatchedInferencePipeline, 16 morceaux à la
    fois), détection de parole Silero (par défaut dans ce mode), sans conditionnement sur le texte précédent ; mots
    horodatés. Les silences ne sont pas transcrits, ce qui évite les boucles d'hallucination de Whisper."""
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    m = BatchedInferencePipeline(model=WhisperModel(whisper_rapide(modele), device=DEVICE, compute_type=type_calcul_whisper(),
                                                    cpu_threads=4))
    for c in appels:
        f = ASR / f"{modele}-lot" / f"{c}.json"
        if f.exists():
            continue
        x, t0 = lire(c), time.time()
        segs, _ = m.transcribe(x, language="en", batch_size=16, word_timestamps=True)
        S, M = [], []
        for s in segs:
            S.append({"start": s.start, "end": s.end, "text": s.text, "avg_logprob": s.avg_logprob,
                      "no_speech_prob": s.no_speech_prob, "compression_ratio": s.compression_ratio})
            M += [(w.start, w.end, w.word, w.probability) for w in (s.words or [])]
        ecrire_atomique(f, lambda t: t.write_text(json.dumps({"segments": S, "mots": M, "duree": len(x) / SR}, ensure_ascii=False)))
        journal(f"[{rang}] {modele}-lot {c}: {len(x) / SR:.0f} s audio en {time.time() - t0:.1f} s, {len(M)} mots")


def asr(modele, prefixes, appels, workers):
    import multiprocessing as mp

    if appels and appels[0].startswith("courts"):  # les n plus courts (taille du fichier)
        appels = sorted(liste(), key=lambda c: (AUDIO / f"{c}.mp3").stat().st_size)[:int(appels[0].removeprefix("courts"))]
    appels = appels or liste()
    duree = {c: (AUDIO / f"{c}.mp3").stat().st_size for c in appels}  # taille du fichier ~ durée : longs d'abord
    appels = sorted(appels, key=lambda c: -duree[c])
    parts = [appels[k::workers] for k in range(workers)]
    ctx = mp.get_context("spawn")
    if modele == "large-v3-exact":
        P = [ctx.Process(target=_transcrire_exact, args=(p, k)) for k, p in enumerate(parts)]
    elif modele.endswith("-lot"):
        P = [ctx.Process(target=_transcrire_lot, args=(modele.removesuffix("-lot"), p, k)) for k, p in enumerate(parts)]
    else:
        P = [ctx.Process(target=_transcrire, args=(modele, p, prefixes, k)) for k, p in enumerate(parts)]
    [p.start() for p in P]
    [p.join() for p in P]
    assert all(p.exitcode == 0 for p in P), [p.exitcode for p in P]


# ---------------------------------------------------------------------------------------------------------------------
# Textes tirés d'une transcription
# ---------------------------------------------------------------------------------------------------------------------
def transcription(source, c):
    f = COMPLETS / f"{c}.json" if source == "large-v3" else ASR / source / f"{c}.json"
    return json.loads(f.read_text(encoding="utf-8"))


def texte_complet(j):
    return " ".join(s["text"].strip() for s in j["segments"]).strip()


def mots_jusqua(j, t):
    """Mots terminés avant t secondes, pris dans la transcription de l'appel entier."""
    return "".join(w for _, e, w, _ in j["mots"] if e <= t).strip()


def fenetres(j):
    """[(début, texte, nombre de mots)] pour les fenêtres de FEN s toutes les PAS_FEN s ; un mot va à la fenêtre qui
    contient son milieu."""
    W = []
    for d in range(0, max(1, int(np.ceil(j["duree"] - FEN + PAS_FEN))), PAS_FEN):
        mots = [w for s, e, w, _ in j["mots"] if d <= (s + e) / 2 < d + FEN]
        W.append((d, "".join(mots).strip(), len(mots)))
    return W


def textes(source):
    """{lecture: [texte par appel]} dans l'ordre de liste.json."""
    L = liste()
    if source == "fournie":
        f = {r["call"]: r["text"] for r in map(json.loads, open(ENTREES / "fournies.jsonl", encoding="utf-8"))}
        complet = [f[c] for c in L]
    elif source == "direct":  # vrai direct : seul le début de l'appel a été transcrit (large-v3)
        return {f"t{p}": [texte_complet(transcription(f"large-v3_p{p}", c)) for c in L] for p in PREFIXES}
    else:
        J = [transcription(source, c) for c in L]
        complet = [texte_complet(j) for j in J]
    T = {"m100": [" ".join(t.split()[:100]) for t in complet], "m200": [" ".join(t.split()[:200]) for t in complet],
         "complet": complet}
    if source in ("large-v3", "large-v3-lot"):
        T.update({f"t{p}": [mots_jusqua(j, p) for j in J] for p in TEMPS})
    return T


# ---------------------------------------------------------------------------------------------------------------------
# Modèles texte, réglages d'origine
# ---------------------------------------------------------------------------------------------------------------------
def poids(depot, revision, empreinte, dossier, motifs):
    from huggingface_hub import snapshot_download

    d = Path(snapshot_download(depot, revision=revision, local_dir=str(dossier), allow_patterns=motifs))
    assert hashlib.sha256((d / "model.safetensors").read_bytes()).hexdigest() == empreinte, depot
    return d


def harrier():
    import embeddings as E

    # dossier où embeddings.charger_modele lit les poids
    poids(*HARRIER, Path(E.__file__).resolve().parent.parent / "models" / "harrier-oss-v1-0.6b",
          ["*.json", "*.txt", "*.safetensors", "*.model", "1_Pooling/*", "modules.json"])
    return E, E.charger_modele("harrier-oss-v1-0.6b"), E.CONSIGNES["harrier-oss-v1-0.6b"]


def blocs(E, m, consigne, textes_):
    """Représentation « blocs » de embeddings.py : moyenne pondérée des blocs de 256 mots, normalisée."""
    B, appel, pds = [], [], []
    for k, t in enumerate(textes_):
        mots = t.split()
        for i in range(0, max(1, len(mots)), E.BLOC):
            B.append(" ".join(mots[i:i + E.BLOC]))
            appel.append(k)
            pds.append(max(1, len(mots[i:i + E.BLOC])))
    v, _ = E.encoder(m, B, consigne)
    s = np.zeros((len(textes_), v.shape[1]), dtype=np.float32)
    np.add.at(s, appel, v * np.array(pds)[:, None])
    return s / np.linalg.norm(s, axis=1, keepdims=True)


def traits(source):
    import torch

    import ultrabert_signaux as U

    T, dossier = textes(source), FEATS / source
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "textes.json").write_text(json.dumps(T, ensure_ascii=False))
    f = dossier / "harrier.npz"
    if not f.exists():
        E, m, consigne = harrier()
        res = {}
        for lec, tx in T.items():
            t0 = time.time()
            res[lec] = blocs(E, m, consigne, tx) if lec == "complet" else E.encoder(m, tx, consigne)[0]
            journal(f"harrier {source} {lec}: {res[lec].shape} en {time.time() - t0:.0f} s")
        if source == "large-v3":  # cibles de l'élève : le texte de chaque fenêtre de 30 s
            W = [(k, d, t, n) for k, c in enumerate(liste()) for d, t, n in fenetres(transcription(source, c))]
            v, _ = E.encoder(m, [t for _, _, t, _ in W], consigne)
            np.savez_compressed(dossier / "fenetres.npz", appel=np.array([w[0] for w in W]), debut=np.array([w[1] for w in W]),
                                mots=np.array([w[3] for w in W]), v=v.astype(np.float16))
            journal(f"harrier fenêtres: {v.shape}")
        ecrire_atomique(f, lambda t: np.savez_compressed(open(t, "wb"), call=np.array(liste()), **res))
        del m
        torch.cuda.empty_cache()
    Q = {k: v for k, v in json.load(open(CODE / "questions.json", encoding="utf-8")).items() if not k.startswith("_")}
    d = poids(*JEV, RACINE / "models" / "ultrabert-jev", ["*.json", "model.safetensors"])
    jev = None
    for lec, tx in T.items():
        f = dossier / f"jev_{lec}.json"
        if f.exists():
            continue
        jev = jev or U.UltraJev(str(d))
        t0 = time.time()
        lignes = jev.signaux([U.couper(t, 0) for t in tx], Q)
        ecrire_atomique(f, lambda t: t.write_text(json.dumps({"call": liste(), "lignes": lignes})))
        journal(f"jev {source} {lec}: {len(lignes)} appels en {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------------------------
# Voie B : encodeur Whisper, puis élève
# ---------------------------------------------------------------------------------------------------------------------
def _lire_lot(c):
    return c, lire(c)


def encodeur():
    """Par appel : états de la dernière couche de l'encodeur Whisper large-v3, moyennés par 4 trames (80 ms), float16.
    En plus, moyenne et écart-type sur l'appel de 4 couches (8, 16, 24, 32) : la ligne de base « encodeur moyenné »."""
    from concurrent.futures import ProcessPoolExecutor

    import torch
    from transformers import WhisperFeatureExtractor, WhisperModel

    ENC.mkdir(parents=True, exist_ok=True)
    nom = str(modele("whisper-large-v3"))  # openai/whisper-large-v3, révision et empreinte dans telecharger_modeles.py
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fe = WhisperFeatureExtractor.from_pretrained(nom)
    enc = WhisperModel.from_pretrained(nom, dtype=torch.float16 if dev == "cuda" else torch.float32,
                                       ).encoder.to(dev).eval()
    nc = enc.config.encoder_layers
    COUCHES = (nc // 4, nc // 2, 3 * nc // 4, nc)  # 8, 16, 24, 32 pour large-v3
    stats = {}
    f_stats = ENC / "stats.npz"
    reste = [c for c in liste() if not (ENC / f"{c}.npy").exists() or not f_stats.exists()]
    t0 = time.time()
    def decodes(pool):  # par paquets de 48 appels : le son décodé de tout le corpus ferait ~21 Go
        for i0 in range(0, len(reste), 48):
            yield from pool.map(_lire_lot, reste[i0:i0 + 48])

    with ProcessPoolExecutor(max(1, min(4, (os.cpu_count() or 4) - 2))) as pool:
        for i, (c, x) in enumerate(decodes(pool)):
            n = len(x)
            fen = [x[s:s + FEN * SR] for s in range(0, max(n, 1), FEN * SR)]
            seq, somme, carre, cpt = [], {k: 0 for k in COUCHES}, {k: 0 for k in COUCHES}, 0
            for b in range(0, len(fen), 16):
                lot = fen[b:b + 16]
                feats = fe(lot, sampling_rate=SR, return_tensors="pt").input_features.to(dev, enc.dtype)
                with torch.no_grad():
                    h = enc(feats, output_hidden_states=True).hidden_states
                for r, w in enumerate(lot):
                    utile = int(np.ceil(len(w) / SR * 50))  # trames de 20 ms qui contiennent du son
                    for k in COUCHES:
                        z = h[k][r, :utile].float()
                        somme[k] = somme[k] + z.sum(0)
                        carre[k] = carre[k] + (z ** 2).sum(0)
                    cpt += utile
                    z = h[-1][r, :utile - utile % REDUC or REDUC].float()
                    seq.append(z[: len(z) // REDUC * REDUC].reshape(-1, REDUC, z.shape[-1]).mean(1).half().cpu().numpy())
            seq = np.concatenate(seq)
            assert np.isfinite(seq).all(), c
            np.save(ENC / f"{c}.npy", seq)
            stats[c] = np.concatenate([np.concatenate([(somme[k] / cpt).cpu().numpy(),
                                                       ((carre[k] / cpt - (somme[k] / cpt) ** 2).clamp_min(0).sqrt()).cpu().numpy()])
                                       for k in COUCHES]).astype(np.float32)
            if i % 25 == 0:
                journal(f"encodeur {i + 1}/{len(reste)} {c}: {n / SR:.0f} s -> {seq.shape}, {time.time() - t0:.0f} s")
    L = liste()
    np.savez_compressed(f_stats, call=np.array(L), stats=np.stack([stats[c] for c in L]), couches=np.array(COUCHES))


def eleve(plis_):
    """Élève : états de l'encodeur d'une fenêtre de 30 s -> vecteur harrier (centré-réduit) du texte de la fenêtre, et
    nombre de mots. Un élève par pli (répétition 0 de commun.plis), entraîné sans les appels de ce pli."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(0)
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    L = liste()
    P = json.loads((ENTREES / "plis_eleve.json").read_text())  # call -> [pli, événement]
    W = dict(np.load(FEATS / "large-v3" / "fenetres.npz"))
    # toutes les séquences sur le GPU (~11 Go en float16), repérées par leur décalage
    seqs = [np.load(ENC / f"{c}.npy") for c in L]
    lon = np.array([len(s) for s in seqs])
    dec = np.concatenate([[0], np.cumsum(lon)[:-1]])
    journal(f"élève : {len(seqs)} séquences lues, appareil {DEV} ({torch.cuda.device_count()} GPU visibles, "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")
    X = torch.from_numpy(np.concatenate(seqs)).to(DEV)
    del seqs
    journal(f"élève : X {tuple(X.shape)} sur {X.device}, mémoire GPU {torch.cuda.memory_allocated() / 1e9 if DEV == 'cuda' else 0:.1f} Go")
    a, d0 = W["appel"], (W["debut"] * 50 // REDUC).astype(int)
    debut = dec[a] + d0
    long_ = np.minimum(TRAMES_FEN, lon[a] - d0).clip(1)
    ok = d0 < lon[a]
    V = torch.from_numpy(W["v"].astype(np.float32)).to(DEV)
    n_mots = torch.from_numpy(W["mots"].astype(np.float32)).to(DEV)
    pli = np.array([P[L[k]][0] for k in a])
    evt = np.array([P[L[k]][1] for k in a])
    idx_fen = torch.arange(TRAMES_FEN, device=DEV)

    def lot_x(ii):
        st, lg = torch.from_numpy(debut[ii]).to(DEV), torch.from_numpy(long_[ii]).to(DEV)
        pos = (st[:, None] + idx_fen[None]).clamp(max=len(X) - 1)
        masque = idx_fen[None] >= lg[:, None]  # True = remplissage
        x = X[pos].float().masked_fill(masque[..., None], 0)
        return x, masque

    class Eleve(nn.Module):
        def __init__(self, d=512, couches=4, sortie=V.shape[1]):
            super().__init__()
            self.entree = nn.Sequential(nn.LayerNorm(X.shape[1]), nn.Linear(X.shape[1], d))
            self.pos = nn.Parameter(torch.zeros(1, TRAMES_FEN, d))
            self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 4 * d, 0.1, batch_first=True, norm_first=True,
                                                                       activation="gelu"), couches)
            self.req = nn.Parameter(torch.randn(4, d) / d ** 0.5)
            self.tete = nn.Sequential(nn.LayerNorm(4 * d), nn.Linear(4 * d, sortie))
            self.mots = nn.Sequential(nn.LayerNorm(4 * d), nn.Linear(4 * d, 1))

        def forward(self, x, masque):
            h = self.tr(self.entree(x) + self.pos, src_key_padding_mask=masque)
            att = (h @ self.req.T).masked_fill(masque[..., None], -1e4).softmax(1)  # (B, T, 4)
            z = torch.einsum("btq,btd->bqd", att, h).flatten(1)
            return self.tete(z), self.mots(z)[:, 0]

    def predire(mod, ii):
        mod.eval()
        out_v, out_n = [], []
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
            for b in range(0, len(ii), 256):
                v, n = mod(*lot_x(ii[b:b + 256]))
                out_v.append(v.float())
                out_n.append(n.float())
        return torch.cat(out_v), torch.cat(out_n)

    ELEVE.mkdir(parents=True, exist_ok=True)
    for k in plis_:
        f = ELEVE / f"pli{k}.npz"
        if f.exists():
            continue
        t0 = time.time()
        tr_all = np.where((pli != k) & ok)[0]
        evts = np.unique(evt[tr_all])
        val_evt = set(np.random.default_rng(k).choice(evts, len(evts) // 10, replace=False))
        val = tr_all[np.isin(evt[tr_all], list(val_evt))]
        tr = tr_all[~np.isin(evt[tr_all], list(val_evt))]
        te = np.where((pli == k) & ok)[0]
        a_tr = tr[W["mots"][tr] >= 3]
        mu, sd = V[a_tr].mean(0), V[a_tr].std(0) + 1e-4  # cibles centrées-réduites, statistiques du pli d'entraînement
        Z = (V - mu) / sd
        mod = Eleve().to(DEV)
        EPOQUES, LOT = int(os.environ.get("ELEVE_EPOQUES", 14)), int(os.environ.get("ELEVE_LOT", 128))
        pas_total = max(1, EPOQUES * (len(tr) // LOT))
        opt = torch.optim.AdamW(mod.parameters(), lr=5e-4, weight_decay=0.05)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=pas_total, pct_start=0.06)
        rng, meilleur, etat = np.random.default_rng(k), np.inf, None
        hist = []
        for ep in range(EPOQUES):
            mod.train()
            ordre = rng.permutation(tr)
            for b in range(0, len(ordre) - LOT + 1, LOT):
                ii = ordre[b:b + LOT]
                x, m_ = lot_x(ii)
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    v, n = mod(x, m_)
                plein = n_mots[ii] >= 3
                perte = ((v.float() - Z[ii]) ** 2).mean(1)[plein].mean() + 0.1 * F.mse_loss(n.float(), torch.log1p(n_mots[ii]))
                opt.zero_grad(set_to_none=True)
                perte.backward()
                nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
                sch.step()
            vv, _ = predire(mod, val)
            pv = n_mots[val] >= 3
            mse = float(((vv - Z[val]) ** 2).mean(1)[pv].mean())
            cos = float(F.cosine_similarity(vv[pv] * sd + mu, V[val][pv]).mean())
            r2 = 1 - mse / float(Z[val][pv].var(0).mean())
            hist.append((ep, mse, cos, r2))
            journal(f"pli {k} époque {ep}: validation MSE {mse:.3f}, R² {r2:.3f}, cosinus avec harrier {cos:.3f}")
            if mse < meilleur:
                meilleur, etat = mse, {q: t.detach().clone() for q, t in mod.state_dict().items()}
        mod.load_state_dict(etat)
        vt, nt = predire(mod, te)
        pt = n_mots[te] >= 3
        cos_te = float(F.cosine_similarity(vt[pt] * sd + mu, V[te][pt]).mean())
        r2_te = 1 - float(((vt - Z[te]) ** 2).mean(1)[pt].mean()) / float(Z[te][pt].var(0).mean())
        vt, nt = (vt * sd + mu).cpu().numpy(), torch.expm1(nt).clamp_min(0).cpu().numpy()
        appels_te = sorted(set(a[te]))
        res = {"call": np.array([L[c] for c in appels_te]), "cos_test": cos_te, "r2_test": r2_te, "hist": np.array(hist)}
        # vecteur d'appel : moyenne des fenêtres pondérée par le nombre de mots prédit ; en direct, fenêtres finies avant t
        for nom, lim in [("complet", None)] + [(f"t{p}", p) for p in TEMPS]:
            M = np.zeros((len(appels_te), vt.shape[1]), dtype=np.float32)
            for j, c in enumerate(appels_te):
                s = (a[te] == c) & (True if lim is None else (W["debut"][te] + FEN <= max(lim, FEN)))
                M[j] = (vt[s] * (nt[s][:, None] + 1e-3)).sum(0) / (nt[s].sum() + 1e-3 * s.sum())
            res[nom] = M
        np.savez_compressed(f, **res)
        journal(f"pli {k} : {len(tr)} fenêtres d'entraînement, test cosinus {cos_te:.3f}, R² {r2_te:.3f}, {time.time() - t0:.0f} s")
        del mod, opt
        torch.cuda.empty_cache()


def entrees():
    """Liste des appels (ordre de commun.charger), texte fourni (contrôle de la chaîne) et pli de chaque appel pour
    l'élève (répétition 0 de commun.plis, et son événement). Aucune étiquette n'est écrite."""
    from commun import charger, plis

    b = charger()
    L = list(b.call)
    ENTREES.mkdir(parents=True, exist_ok=True)
    (ENTREES / "liste.json").write_text(json.dumps(L))
    with open(ENTREES / "fournies.jsonl", "w", encoding="utf-8") as f:
        for c, t in zip(b.call, b.text):
            f.write(json.dumps({"call": c, "text": t}, ensure_ascii=False) + "\n")
    pli = np.full(len(L), -1)
    for k, (_, _, te) in enumerate(p for p in plis(b.y.values, b.groupe.values) if p[0] == 0):
        pli[te] = k
    assert (pli >= 0).all()
    (ENTREES / "plis_eleve.json").write_text(json.dumps({c: [int(p), int(g)] for c, p, g in zip(L, pli, b.groupe.values)}))
    journal(f"entrées : {len(L)} appels dans {ENTREES}")


def qualite():
    """Taux d'erreur de mots (WER, minuscules, sans ponctuation), sur tout le corpus :
    - chaque transcription contre la transcription fournie, et contre notre large-v3 ;
    - vrai direct : la transcription des t premières secondes seules contre la transcription de l'appel entier coupée
      à t (mots finis avant t), sur les appels dont le début a été transcrit à part."""
    import jiwer

    norm = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemovePunctuation(), jiwer.RemoveMultipleSpaces(), jiwer.Strip(),
                          jiwer.ReduceToListOfListOfWords()])
    L = liste()
    f = {r["call"]: r["text"] for r in map(json.loads, open(ENTREES / "fournies.jsonl", encoding="utf-8"))}
    lv3 = {c: texte_complet(transcription("large-v3", c)) for c in L}
    res = {}

    def wer(ref, hyp):
        ok = [k for k in range(len(ref)) if ref[k].strip()]
        return jiwer.wer([ref[k] for k in ok], [hyp[k] for k in ok], reference_transform=norm, hypothesis_transform=norm)

    for src in ("large-v3", "large-v3-exact", "large-v3-lot", "large-v3-turbo", "small", "base", "tiny"):
        if all((COMPLETS if src == "large-v3" else ASR / src).joinpath(f"{c}.json").exists() for c in L):
            t = [texte_complet(transcription(src, c)) for c in L]
            res[src] = {"wer_fournie": wer([f[c] for c in L], t), "wer_large-v3": wer([lv3[c] for c in L], t),
                        "mots": sum(len(x.split()) for x in t)}
            journal(src, res[src])
    res["fournie"] = {"mots": sum(len(f[c].split()) for c in L)}
    for p in (30, 60, 120, 300):
        C = [c for c in L if (ASR / f"large-v3_p{p}" / f"{c}.json").exists()]
        if C:
            coupe = [mots_jusqua(transcription("large-v3", c), p) for c in C]
            seul = [texte_complet(transcription(f"large-v3_p{p}", c)) for c in C]
            res[f"direct_t{p}"] = {"appels": len(C), "wer_coupe": wer(coupe, seul),
                                   "mots_coupe": sum(len(x.split()) for x in coupe), "mots_seul": sum(len(x.split()) for x in seul)}
            journal(f"direct t{p}", res[f"direct_t{p}"])
    (DATA / "qualite.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("etape")
    p.add_argument("--modele", default="large-v3-exact")
    p.add_argument("--prefixes", default="0")
    p.add_argument("--appels", default="")
    p.add_argument("--workers", type=int, default=2, help="processus de transcription en parallèle sur la même carte")
    p.add_argument("--source", default="large-v3")
    p.add_argument("--plis", default="0,1,2,3,4")
    a = p.parse_args()
    if a.etape == "entrees":
        entrees()
    elif a.etape == "asr":
        asr(a.modele, [int(x) for x in a.prefixes.split(",")], [c for c in a.appels.split(",") if c], a.workers)
    elif a.etape == "traits":
        traits(a.source)
    elif a.etape == "encodeur":
        encodeur()
    elif a.etape == "eleve":
        eleve([int(x) for x in a.plis.split(",")])
    elif a.etape == "qualite":
        qualite()
