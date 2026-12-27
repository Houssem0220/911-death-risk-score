"""Donne à un appel d'urgence (en anglais) un score entre 0 et 1 : à quel point il ressemble aux appels liés à un décès.

    python score_appel.py appel.mp3                    un enregistrement (mp3, wav, m4a...)
    python score_appel.py transcription.txt            une transcription
    python score_appel.py appel.mp3 --suivi            rejoue l'appel : le score au fil du temps
    python score_appel.py debut.mp3 --en-cours         l'appel n'est pas terminé, seul son début est donné
    python score_appel.py a.mp3 b.mp3 --json sortie.json

Deux modes :
    complet  Whisper large-v3, puis harrier 0.6B + 16 questions d'UltraBERT-JEV. Demande un GPU (choix par défaut s'il y en a un).
    leger    Whisper small, puis harrier 0.6B seul. Fonctionne sur CPU, moins précis.

Le score vient d'un corpus où 59 % des appels sont liés à un décès : il sert à classer des appels, ce n'est pas une
probabilité de décès. Outil de démonstration, à ne pas utiliser pour décider d'un envoi de secours.

Les poids (modèles publics, versions figées, empreintes vérifiées) sont téléchargés dans models/ au premier lancement.
Aucun appel n'est envoyé sur Internet. Les têtes de classification sont dans modele/ (src/systeme_entrainer.py).
"""
import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent
MODELES, MODELE = RACINE / "models", RACINE / "modele"
# Téléchargements par HTTP simple : ils reprennent après une coupure ; hf-xet s'est bloqué sans rien écrire sous Windows.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(RACINE / "src"))

HARRIER = ("microsoft/harrier-oss-v1-0.6b", "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee",
           "6bb124227f33c3dbf7fbbd38119b2afa8be959e93666d3c9be7142b66708b66c", "harrier-oss-v1-0.6b",
           ["*.json", "*.txt", "*.safetensors", "*.model", "1_Pooling/*"])
JEV = ("Athekunal/ultrabert-jev-380m-sigmoid-norm", "2f333c6d8357032372d25a77b498632efdf771e7",
       "f018fc23d47f0186dfc9a1498efde89bd17066c207f94305f4db97d090cb1419", "ultrabert-jev", ["*.json", "model.safetensors"])
SR = 16000
MAX_MOTS = 20000  # le contexte d'UltraBERT-JEV est de 32 768 tokens
PREVALENCE = 0.05
RECONNU_PART, RECONNU_MIN = 0.10, 5  # part et nombre de suites de 5 mots communes pour reconnaître un appel du jeu
ANGLAIS = set("the a i you is to and it he she my in of that on what we have do okay your was are not".split())


# ---------------------------------------------------------------------------------------------------------------------
# Modèles gelés
# ---------------------------------------------------------------------------------------------------------------------
def poids(depot, revision, empreinte, nom, motifs):
    """Télécharge une fois, vérifie l'empreinte une fois."""
    d = MODELES / nom
    if not ((d / ".verifie").exists() and (d / ".verifie").read_text() == empreinte):
        if not (d / "model.safetensors").exists():
            from huggingface_hub import snapshot_download

            print(f"téléchargement de {depot} dans {d}", file=sys.stderr)
            snapshot_download(depot, revision=revision, local_dir=str(d), allow_patterns=motifs)
        h = hashlib.sha256()
        with open(d / "model.safetensors", "rb") as f:
            while m := f.read(1 << 24):
                h.update(m)
        if h.hexdigest() != empreinte:
            raise SystemExit(f"{d} : les poids ne sont pas ceux de la version {revision[:8]}. Supprimer ce dossier et relancer.")
        (d / ".verifie").write_text(empreinte)
    return d


def memoire_go():
    import torch

    return torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0


class Harrier:
    def __init__(self, device):
        import embeddings as E

        nom = poids(*HARRIER).name
        self.E, self.consigne, self.m = E, E.CONSIGNES[nom], E.charger_modele(nom, device)
        self.lus = {}  # bloc de texte -> vecteur : au fil d'un appel, les premiers blocs ne changent plus

    def vecteurs(self, textes):
        """Moyenne des vecteurs de blocs de 256 mots, pondérée par le nombre de mots, puis normalisée."""
        B, appel, n = [], [], []
        for k, t in enumerate(textes):
            mots = t.split()
            for i in range(0, max(1, len(mots)), self.E.BLOC):
                B.append(" ".join(mots[i:i + self.E.BLOC]))
                appel.append(k)
                n.append(max(1, len(mots[i:i + self.E.BLOC])))
        nouveaux = [x for x in dict.fromkeys(B) if x not in self.lus]
        if nouveaux:
            self.lus.update(zip(nouveaux, self.E.encoder(self.m, nouveaux, self.consigne)[0]))
        v = np.stack([self.lus[x] for x in B])
        if len(self.lus) > 5000:
            self.lus.clear()
        s = np.zeros((len(textes), v.shape[1]), dtype=np.float32)
        np.add.at(s, appel, v * np.array(n)[:, None])
        return s / np.linalg.norm(s, axis=1, keepdims=True)


class Jev:
    def __init__(self, device):
        import torch
        from ultrabert_signaux import UltraJev

        self.Q = {k: q for k, q in json.loads((RACINE / "src" / "questions.json").read_text(encoding="utf-8")).items() if not k.startswith("_")}
        self.colonnes = [c for k, q in self.Q.items() for c in ([f"{k}={o}" for o in q["criteria"]] if q["type"] == "choice" else [k])]
        self.j = UltraJev(str(poids(*JEV)), device)
        self.j.autocast = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        self.lot = 16384 if memoire_go() >= 8 else 4096

    def reponses(self, textes):
        l = self.j.signaux([" ".join(t.split()[:MAX_MOTS]) for t in textes], self.Q, max_tokens=self.lot)
        return np.array([[x[c] for c in self.colonnes] for x in l])


def liberer():
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------------------------
# Son
# ---------------------------------------------------------------------------------------------------------------------
def lire_son(f):
    """Signal mono à 16 kHz. Certains mp3 changent de format en cours de route : on les décode alors morceau par morceau."""
    from faster_whisper import decode_audio

    try:
        return decode_audio(str(f), sampling_rate=SR)
    except ValueError:
        import av

        morceaux, R = [], {}
        with av.open(str(f), mode="r", metadata_errors="ignore") as ct:
            for fr in ct.decode(audio=0):
                k = (fr.sample_rate, fr.layout.name, fr.format.name)
                if k not in R:
                    R[k] = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=SR)
                morceaux += [o.to_ndarray().reshape(-1) for o in R[k].resample(fr)]
            for r in R.values():
                morceaux += [o.to_ndarray().reshape(-1) for o in r.resample(None)]
        return np.concatenate(morceaux).astype(np.float32) / 32768.0


def bibliotheques_cuda():
    """CTranslate2 a besoin de cuBLAS et cuDNN : on lui donne ceux installés avec PyTorch."""
    import torch

    if sys.platform == "win32":
        os.add_dll_directory(str(Path(torch.__file__).parent / "lib"))
        return
    import ctypes

    for motif in ("cublas/lib/libcublasLt.so.*", "cublas/lib/libcublas.so.*", "cudnn/lib/libcudnn.so.*"):
        for f in sorted((Path(torch.__file__).resolve().parents[1] / "nvidia").glob(motif)):
            try:
                ctypes.CDLL(str(f), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


def charger_whisper(taille, device):
    """(modèle, précision des calculs). Un modèle neuf par enregistrement : quand Whisper hésite, il tire des mots au hasard,
    et la graine ne vaut que pour un modèle qui vient d'être chargé. Sans cela, le même son donne un autre texte à chaque fois."""
    if device == "cuda":
        bibliotheques_cuda()
    import ctranslate2
    from faster_whisper import WhisperModel

    ctranslate2.set_random_seed(0)

    precision = "int8" if device == "cpu" else "float16" if memoire_go() >= 6 else "int8_float16"
    coeurs = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    o = {"device": device, "compute_type": precision, "cpu_threads": min(coeurs, 16), "download_root": str(MODELES / "faster-whisper")}
    try:
        return WhisperModel(taille, local_files_only=True, **o), precision  # déjà téléchargé : aucun accès à Internet
    except Exception:  # absent, ou téléchargement interrompu
        return WhisperModel(taille, **o), precision


REGLAGES = {"language": "en", "vad_filter": False, "condition_on_previous_text": False}  # ceux de la transcription fournie


def segment(s):
    return {"debut": round(s.start, 2), "fin": round(s.end, 2), "texte": s.text.strip()}


def transcrire(fichiers, taille, device):
    out = []
    for f in fichiers:
        t0 = time.time()
        try:
            x = lire_son(f)
        except Exception as e:  # fichier abîmé, ou sans piste audio
            out.append({"erreur": f"son illisible ({type(e).__name__})"})
            continue
        if len(x) < SR:
            out.append({"erreur": "moins d'une seconde de son"})
            continue
        m = None  # libère le précédent avant de charger le suivant
        m, precision = charger_whisper(taille, device)
        langue, p = m.detect_language(x, language_detection_segments=3)[:2]
        S = [segment(s) for s in m.transcribe(x, **REGLAGES)[0]]
        out.append({"modele": f"Whisper {taille}", "precision": precision, "duree_s": round(len(x) / SR, 1), "langue": langue,
                    "langue_confiance": round(float(p), 3), "segments": S, "calcul_s": round(time.time() - t0, 2)})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Score
# ---------------------------------------------------------------------------------------------------------------------
def empreintes(texte):
    """Suites de 5 mots, en entiers de 32 bits : elles servent à reconnaître un appel du jeu sans stocker son texte."""
    m = re.findall(r"[a-z0-9']+", texte.lower())
    return np.unique(np.array([zlib.crc32(" ".join(m[i:i + 5]).encode()) for i in range(len(m) - 4)], dtype=np.uint32))


def reconnaitre(e, toutes, appel, n_appels):
    """(indice de l'appel du jeu ou None, part des suites de mots retrouvées)."""
    if not len(e):
        return None, 0.0
    c = np.bincount(appel[np.isin(toutes, e)], minlength=n_appels)
    k = int(c.argmax())
    return (k if c[k] >= RECONNU_MIN and c[k] >= RECONNU_PART * len(e) else None), float(c[k] / len(e))


def sigmoide(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def log_cote(X, w, b):
    """Sortie d'une tête, bornée comme dans tout le projet (probabilité entre 1e-4 et 1 - 1e-4)."""
    return np.clip(X @ w + b, logit(0.0), logit(1.0))


def calibrer(z, n_mots, table, ancres):
    """Platt : p = sigmoïde(a z + b), avec a et b interpolés selon le nombre de mots lus."""
    x = np.log(np.clip(n_mots, ancres[0], ancres[-1]))
    return sigmoide(np.interp(x, np.log(ancres), table[:, 0]) * z + np.interp(x, np.log(ancres), table[:, 1]))


class Tetes:
    """Contenu de modele/ : têtes logistiques, calibration, scores de référence, empreintes des 700 appels."""

    def __init__(self):
        f = MODELE / "modele.npz"
        if not f.exists():
            raise SystemExit(f"{f} manque : lancer src/systeme_entrainer.py, ou récupérer le dossier modele/.")
        self.infos = json.loads((MODELE / "infos.json").read_text(encoding="utf-8"))
        if hashlib.sha256(f.read_bytes()).hexdigest() != self.infos["sha256_modele"]:
            raise SystemExit("modele.npz et infos.json ne viennent pas du même entraînement.")
        self.d = dict(np.load(f))

    def version(self, texte):
        """0 : modèle appris sur les 700 appels. 1 à 5 : modèle appris sans l'événement d'un appel du jeu."""
        k, _ = reconnaitre(empreintes(texte), self.d["empreintes"], self.d["empreintes_appel"], len(self.d["pli"]))
        return (0, None) if k is None else (int(self.d["pli"][k]), self.infos["appels"][k])

    def score(self, regime, mode, H, J, n_mots, v):
        """regime : "fin" (appel terminé, tête du rapport) ou "cours" (début d'appel, tête apprise sur des débuts)."""
        z = log_cote(H.astype(np.float64), self.d[f"{regime}_harrier_w"][v], self.d[f"{regime}_harrier_b"][v])
        if mode == "complet":
            z = z + log_cote(J, self.d[f"{regime}_jev_w"][v], self.d[f"{regime}_jev_b"][v])
        return calibrer(z, n_mots, self.d[f"{regime}_platt_{mode}"], self.d["ancres"])

    def rang(self, mode, p):
        """Part des 700 appels du jeu (lus en entier, notés sans être appris) qui ont un score plus bas."""
        r = self.d[f"ref_{mode}"]
        return float(np.searchsorted(r, p) / len(r))

    def risque(self, p, prevalence=PREVALENCE):
        return float(sigmoide(logit(p) - logit(self.infos["part_deces"]) + logit(prevalence)))


def etapes_son(S, duree, pas=None):
    """[(secondes, texte connu à ce moment)]. Par défaut : toutes les 30 s pendant 5 min, chaque minute jusqu'à 10 min, puis
    toutes les 5 min. Avec pas : toutes les pas secondes. Un moment où rien de neuf n'a été transcrit est sauté."""
    T = range(pas, int(duree) + 1, pas) if pas else (*range(30, 301, 30), *range(360, 601, 60), *range(900, 36000, 300))
    E, avant = [], ""
    for t in (t for t in T if t < duree):
        x = " ".join(s["texte"] for s in S if s["fin"] <= t).strip()
        if x and x != avant:
            E.append((t, x))
        avant = x
    return E


def etapes_texte(texte):
    mots = texte.split()
    return [(None, " ".join(mots[:k])) for k in (40, 100, 200, 400, 800, 1600, 3200) if k < len(mots)]


def avertissements(texte, tr):
    """Raisons de se méfier du score, vérifiables sans connaître l'issue."""
    A, mots = [], re.findall(r"[a-z0-9']+", texte.lower())
    if len(texte.split()) < 40:
        A.append(f"texte très court ({len(texte.split())} mots) : le modèle n'a rien appris en dessous de 40 mots")
    if len(texte.split()) > MAX_MOTS:
        A.append(f"texte très long : UltraBERT-JEV n'a lu que les {MAX_MOTS} premiers mots")
    g = [tuple(mots[i:i + 4]) for i in range(len(mots) - 3)]
    if len(g) >= 40 and 1 - len(set(g)) / len(g) > 0.3:
        A.append("beaucoup de répétitions : comptage de massage cardiaque, ou transcription qui boucle ; à réécouter")
    if tr and tr["langue"] != "en" and tr["langue_confiance"] > 0.5:
        A.append(f"langue détectée : {tr['langue']} ; le modèle n'a été appris que sur des appels en anglais")
    elif not tr and len(mots) >= 40 and np.mean([m in ANGLAIS for m in mots]) < 0.15:
        A.append("le texte ne semble pas être en anglais ; le modèle n'a été appris que sur des appels en anglais")
    if tr:
        bords = [0.0, *(x for s in tr["segments"] for x in (s["debut"], s["fin"])), tr["duree_s"]]
        trous = [(a, b) for a, b in zip(bords[::2], bords[1::2]) if b - a >= 30]
        if trous:
            A.append("aucune parole transcrite : " + ", ".join(f"{minutes(a)} à {minutes(b)}" for a, b in trous[:5])
                     + (f" et {len(trous) - 5} autres passages" if len(trous) > 5 else ""))
    return A


# ---------------------------------------------------------------------------------------------------------------------
# Programme
# ---------------------------------------------------------------------------------------------------------------------
def minutes(s):
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def fr(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def lire_texte(f):
    try:
        return f.read_text(encoding="utf-8-sig").strip()
    except UnicodeDecodeError:
        return f.read_text(encoding="cp1252", errors="replace").strip()


def noter(fichiers, mode, whisper, device, suivi=False, en_cours=False):
    """Une fiche (dict) par fichier. Les modèles sont chargés l'un après l'autre, pour tenir sur un petit GPU."""
    T = Tetes()
    sons = [f for f in fichiers if f.suffix.lower() != ".txt"]
    tr = dict(zip(sons, transcrire(sons, whisper, device))) if sons else {}
    if sons:
        liberer()
    F, L = [], []  # L : (fiche, secondes, texte, régime) ; la dernière ligne de chaque fiche est tout le texte
    for k, f in enumerate(fichiers):
        t = tr.get(f)
        if t and "erreur" in t:
            F.append({"fichier": str(f), "erreur": t["erreur"]})
            continue
        texte = " ".join(s["texte"] for s in t["segments"]).strip() if t else lire_texte(f)
        v, connu = T.version(texte)
        F.append({"fichier": str(f), "mode": mode, "appareil": device, "transcription": t, "texte": texte, "mots": len(texte.split()),
                  "appel_du_jeu": connu, "version": v, "avertissements": avertissements(texte, t)})
        if not texte:
            continue
        if suivi:
            L += [(k, s, x, "cours") for s, x in (etapes_son(t["segments"], t["duree_s"]) if t else etapes_texte(texte)) if x != texte]
        L.append((k, t["duree_s"] if t else None, texte, "cours" if en_cours else "fin"))
    if not L:
        return F, T
    textes = [x for _, _, x, _ in L]
    temps = {}
    m, t0 = Harrier(device), time.time()
    H = m.vecteurs(textes)
    temps["harrier_s"] = round(time.time() - t0, 2)
    del m
    liberer()
    J = None
    if mode == "complet":
        m, t0 = Jev(device), time.time()
        assert m.colonnes == T.infos["colonnes_jev"], "questions.json a changé depuis l'entraînement"
        J = m.reponses(textes)
        temps["jev_s"] = round(time.time() - t0, 2)
        del m
        liberer()
    for q, (k, s, x, regime) in enumerate(L):
        n = len(x.split())
        p = float(T.score(regime, mode, H[q], None if J is None else J[q], n, F[k]["version"]))
        e = {"secondes": s, "mots": n, "regime": regime, "score": round(p, 4), "risque_si_5pct": round(T.risque(p), 4)}
        F[k].setdefault("etapes", []).append(e)
    for x in F:
        if "etapes" in x:
            x.update({c: x["etapes"][-1][c] for c in ("score", "risque_si_5pct")}, rang=None if en_cours else round(T.rang(mode, x["etapes"][-1]["score"]), 4))
        x["calcul_tous_fichiers"] = temps
    return F, T


def afficher(x, T):
    if "erreur" in x:
        print(f"\n{Path(x['fichier']).name} : PAS DE SCORE, {x['erreur']}")
        return
    t = x["transcription"]
    print(f"\n{Path(x['fichier']).name} : " + (f"{minutes(t['duree_s'])} min, " if t else "") + f"{x['mots']} mots, mode {x['mode']}"
          + (f" ({t['modele']}, transcrit en {fr(t['calcul_s'], 1)} s)" if t else ""))
    if x["appel_du_jeu"]:
        print(f"  Appel du jeu reconnu ({x['appel_du_jeu']}) : noté par un modèle qui n'a pas appris cet événement.")
    for a in x["avertissements"]:
        print(f"  ATTENTION : {a}")
    if "score" not in x:
        print("  Pas de score : aucune parole transcrite.")
    else:
        print(f"  SCORE {fr(x['score'])}   " + ("appel en cours, score provisoire" if x["rang"] is None else f"plus haut que {100 * x['rang']:.0f} % des 700 appels du jeu"))
        print(f"  Si 5 % des appels étaient liés à un décès, ce score correspondrait à un risque de {fr(100 * x['risque_si_5pct'], 1)} % (hypothèse, non vérifiée sur de vrais appels).")
        E = x["etapes"]
        if len(E) > 1:
            print("  Au fil de l'appel :")
            for e in E:
                quand = f"{minutes(e['secondes']):>6}" if e["secondes"] is not None else ""
                print(f"   {quand} {e['mots']:>6} mots   {fr(e['score'])}  {'#' * round(40 * e['score'])}" + ("   appel terminé" if e["regime"] == "fin" else ""))


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("fichiers", nargs="+", type=Path)
    p.add_argument("--mode", choices=("complet", "leger"), help="par défaut : complet avec un GPU, leger sinon")
    p.add_argument("--whisper", help="taille de Whisper : large-v3 (défaut du mode complet), large-v3-turbo, small (défaut du mode leger), base, tiny")
    p.add_argument("--suivi", action="store_true", help="rejoue l'appel et donne le score au fil du temps")
    p.add_argument("--en-cours", action="store_true", help="l'appel n'est pas terminé : utilise la tête apprise sur des débuts d'appel")
    p.add_argument("--json", type=Path, help="écrit aussi toutes les sorties dans ce fichier")
    p.add_argument("--appareil", choices=("cuda", "cpu"))
    a = p.parse_args()
    manque = [str(f) for f in a.fichiers if not f.is_file()]
    if manque:
        raise SystemExit("fichier introuvable : " + ", ".join(manque))
    import torch

    device = a.appareil or ("cuda" if torch.cuda.is_available() else "cpu")
    mode = a.mode or ("complet" if device == "cuda" else "leger")
    if mode == "complet" and device == "cpu":
        print("mode complet sans GPU : compter environ 2 min de calcul par minute d'appel.", file=sys.stderr)
    F, T = noter(a.fichiers, mode, a.whisper or ("large-v3" if mode == "complet" else "small"), device, a.suivi, a.en_cours)
    for x in F:
        afficher(x, T)
    print("\nLe score classe des appels, ce n'est pas une probabilité de décès. Démonstration, pas un outil de décision.")
    if a.json:
        a.json.write_text(json.dumps(F, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.exit(all("erreur" in x for x in F))


if __name__ == "__main__":
    main()
