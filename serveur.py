"""Page web locale : déposer un enregistrement ou coller un texte, et voir le score avancer pendant la transcription.

    python serveur.py                      ouvre http://127.0.0.1:8050 (CPU)
    python serveur.py --appareil cuda      avec un GPU
    python serveur.py --port 9000 --sans-navigateur

La page n'est accessible que depuis cet ordinateur et rien n'est envoyé sur Internet (sauf le téléchargement des modèles au
premier lancement). L'enregistrement déposé est écrit dans un fichier temporaire, effacé dès la fin de l'analyse.
Mêmes modèles et mêmes calculs que score_appel.py. Les modèles restent en mémoire entre deux appels (environ 4 Go, 6 en
score complet).
"""
import argparse
import json
import os
import queue
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import score_appel as A

PAGE = A.RACINE / "web" / "index.html"
TAILLE_MAX = 300 * 1024 * 1024
WHISPER = ("small", "base")
PAS = (10, 5, 30, 60)  # secondes d'appel entre deux points de courbe ; le premier par défaut (environ 1 s de calcul par point sur CPU)
FILE, ANALYSES = queue.Queue(), {}
MODELES_ETAT = {"etat": "chargement", "faits": "attente"}


class Modeles:
    """Chargés une seule fois, au premier besoin."""

    def __init__(self, device):
        self.device, self.tetes, self._harrier, self._jev, self._whisper = device, A.Tetes(), None, None, {}
        self.verrou = threading.Lock()  # UltraBERT-JEV : un seul calcul à la fois

    def harrier(self):
        self._harrier = self._harrier or A.Harrier(self.device)
        return self._harrier

    def jev(self):
        with self.verrou:
            self._jev = self._jev or A.Jev(self.device)
        return self._jev

    def whisper(self, taille):
        """Un modèle neuf à chaque appel (voir charger_whisper) ; celui du démarrage sert au premier."""
        return self._whisper.pop(taille, None) or A.charger_whisper(taille, self.device)


def nouvelle(nom, chemin, texte, options):
    """Toutes les clés existent dès le départ : la page peut lire l'analyse pendant que le calcul la remplit."""
    return {"id": uuid.uuid4().hex, "nom": nom, "etat": "attente", "message": "", "duree": None, "lu": 0.0, "segments": [], "texte": "",
            "mots": 0, "etapes": [], "resultat": None, "avertissements": [], "appel_du_jeu": None,
            "calcul_s": None, "options": options, "_chemin": chemin, "_texte": texte, "_h": [], "_stop": False}


class Arret(Exception):
    pass


def etape(j, M, secondes, texte, regime):
    n, (v, connu) = len(texte.split()), M.tetes.version(texte)
    h = M.harrier().vecteurs([texte])[0]
    j["_h"].append((secondes, n, h, regime))
    j["appel_du_jeu"] = connu
    j["etapes"] = [ligne(M, e, v) for e in j["_h"]]


def ligne(M, e, v):
    secondes, n, h, regime = e
    p = float(M.tetes.score(regime, "leger", h, None, n, v))
    return {"secondes": secondes, "mots": n, "score": round(p, 4), "regime": regime}


def transcrire(j, M):
    j["message"] = "Lecture du son"
    try:
        x = A.lire_son(j["_chemin"])
    except Exception as e:
        raise ValueError("Ce fichier n'est pas un enregistrement lisible.") from e
    if len(x) < A.SR:
        raise ValueError("L'enregistrement dure moins d'une seconde.")
    j["duree"] = round(len(x) / A.SR, 1)
    m, _ = M.whisper(j["options"]["whisper"])
    langue, p = m.detect_language(x, language_detection_segments=2)[:2]
    j["_langue"] = langue if p > 0.5 else "en"
    j["etat"], j["message"], faites = "transcription", "", 0
    for s in m.transcribe(x, **A.REGLAGES)[0]:
        if j["_stop"]:
            raise Arret
        j["segments"].append(A.segment(s))
        j["lu"] = min(round(s.end, 1), j["duree"])
        E = A.etapes_son(j["segments"], j["lu"], j["options"]["pas"])  # les moments entièrement transcrits
        for t, texte in E[faites:]:
            etape(j, M, t, texte, "cours")
        faites = len(E)
    j["lu"] = j["duree"]
    return " ".join(s["texte"] for s in j["segments"]).strip(), {"langue": langue, "langue_confiance": float(p), "segments": j["segments"], "duree_s": j["duree"]}


def reponses_jev(M, texte):
    """Réponses d'UltraBERT-JEV aux 16 questions (22 colonnes) : elles entrent dans le score complet, elles ne sont pas affichées."""
    with M.verrou:
        return M._jev.reponses([texte])[0]


def analyser(j, M):
    t0, o, tr = time.time(), j["options"], None
    if j["_chemin"]:
        texte, tr = transcrire(j, M)
    else:
        texte = j["_texte"].strip()
        j["etat"] = "score"
        for _, debut in A.etapes_texte(texte):
            if j["_stop"]:
                raise Arret
            etape(j, M, None, debut, "cours")
    j["texte"], j["mots"], j["avertissements"] = texte, len(texte.split()), A.avertissements(texte, tr)
    if not texte:
        raise ValueError("Aucune parole transcrite : pas de score.")
    j["etat"], fin = "score", "cours" if o["en_cours"] else "fin"
    etape(j, M, j["duree"], texte, fin)
    v, h = M.tetes.version(texte)[0], j["_h"][-1][2]

    def resultat(mode, J=None):
        p = float(M.tetes.score(fin, mode, h, J, j["mots"], v))
        return {"mode": mode, "score": round(p, 4), "rang": None if o["en_cours"] else round(M.tetes.rang(mode, p), 4), "risque": round(M.tetes.risque(p), 4)}

    j["resultat"] = resultat("leger")
    anglais = not any("que sur des appels en anglais" in a for a in j["avertissements"])
    if o["faits"] and not (anglais and j["mots"] >= 40):
        j["avertissements"] = [*j["avertissements"], "score complet impossible : il faut un texte en anglais d'au moins 40 mots ; score de harrier seul"]
    elif o["faits"]:
        neuf = not (A.MODELES / "ultrabert-jev" / ".verifie").exists()
        j["etat"], j["message"] = "faits", "Premier usage : téléchargement d'UltraBERT-JEV (1,7 Go), puis score complet" if neuf else "Score complet : UltraBERT-JEV lit l'appel"
        M.jev()
        j["resultat"] = resultat("complet", reponses_jev(M, texte))
    j["calcul_s"], j["message"], j["etat"] = round(time.time() - t0, 1), "", "fini"


def charger_faits(M):
    """UltraBERT-JEV dès le lancement (environ 20 s sur CPU) : la première analyse en score complet n'attend plus."""
    MODELES_ETAT["faits"] = "chargement"
    try:
        M.jev()
        MODELES_ETAT["faits"] = "prets"
        print("UltraBERT-JEV prêt (score complet)", flush=True)
    except BaseException as e:  # téléchargement impossible, par exemple : il sera retenté à la première analyse
        traceback.print_exc()
        MODELES_ETAT["faits"] = f"erreur : {e}"


def travailler(M):
    """Un seul calcul à la fois : il utilise déjà tous les cœurs."""
    try:
        M.harrier()
        M._whisper[WHISPER[0]] = M.whisper(WHISPER[0])
        MODELES_ETAT["etat"] = "prets"
        print("modèles prêts", flush=True)
        threading.Thread(target=charger_faits, args=(M,), daemon=True).start()  # la page est utilisable pendant ce chargement
    except BaseException as e:
        traceback.print_exc()
        MODELES_ETAT["etat"] = f"erreur : {e}"
    while True:
        j = FILE.get()
        try:
            if j["_stop"]:
                raise Arret
            j["etat"] = "preparation"
            analyser(j, M)
        except Arret:
            j["etat"], j["message"] = "arret", "Analyse arrêtée."
        except ValueError as e:
            j["etat"], j["message"] = "erreur", str(e)
        except BaseException as e:
            traceback.print_exc()
            j["etat"], j["message"] = "erreur", f"Le calcul a échoué ({type(e).__name__}). Le détail est dans la fenêtre du serveur."
        finally:
            if j["_chemin"]:
                Path(j["_chemin"]).unlink(missing_ok=True)
            j["_h"] = []


class Requete(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def repondre(self, corps, code=200, genre="application/json; charset=utf-8"):
        corps = corps if isinstance(corps, bytes) else json.dumps(corps, ensure_ascii=False).encode()
        self.send_response(code)
        for k, v in {"Content-Type": genre, "Content-Length": str(len(corps)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                     "Content-Security-Policy": "default-src 'self' 'unsafe-inline'; media-src blob:; img-src 'self' data:; frame-ancestors 'none'"}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(corps)

    def refuser(self, ecrit=False):
        """Seule cette page a le droit de parler au serveur : un autre site ouvert dans le navigateur ne peut pas le faire."""
        port = self.server.server_port
        ok = self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}") and (not ecrit or self.headers.get("X-Page") == "esensia")
        if not ok:
            self.close_connection = True
            self.repondre({"erreur": "refusé"}, 403)
        return not ok

    def do_GET(self):
        if self.refuser():
            return
        if self.path == "/":
            self.repondre(PAGE.read_bytes(), genre="text/html; charset=utf-8")
        elif self.path == "/infos":
            T = self.server.modeles.tetes
            self.repondre({"modeles": MODELES_ETAT["etat"], "faits": MODELES_ETAT["faits"], "appareil": self.server.modeles.device,
                           "paliers": {m: [float(np.quantile(T.d[f"ref_{m}"], q)) for q in (1 / 3, 2 / 3)] for m in ("leger", "complet")},
                           "auc": {f"{m}|{w}": T.infos["auc"].get(f"{m}|fin|son transcrit par {w}") for m in ("leger", "complet") for w in WHISPER}})
        elif self.path.startswith("/etat/") and self.path[6:] in ANALYSES:
            self.repondre({k: v for k, v in ANALYSES[self.path[6:]].items() if not k.startswith("_")})
        else:
            self.repondre({"erreur": "inconnu"}, 404)

    def do_POST(self):
        if self.refuser(ecrit=True):
            return
        u = urllib.parse.urlsplit(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        if u.path == "/arreter" and q.get("id") in ANALYSES:
            ANALYSES[q["id"]]["_stop"] = True
            return self.repondre({"ok": True})
        n = int(self.headers.get("Content-Length") or 0)
        if u.path != "/analyser" or not 0 < n <= TAILLE_MAX:
            self.close_connection = True
            return self.repondre({"erreur": f"Fichier vide ou de plus de {TAILLE_MAX >> 20} Mo."}, 400)
        o = {"whisper": q.get("whisper") if q.get("whisper") in WHISPER else WHISPER[0], "pas": int(q["pas"]) if q.get("pas") in map(str, PAS) else PAS[0], "faits": q.get("faits") == "1", "en_cours": q.get("en_cours") == "1"}
        nom, chemin, texte = Path(q.get("nom", "")).name[:200] or "appel", None, None
        if q.get("genre") == "texte":
            brut = self.rfile.read(n)
            try:
                texte = brut.decode("utf-8-sig")
            except UnicodeDecodeError:
                texte = brut.decode("cp1252", errors="replace")
        else:
            fd, chemin = tempfile.mkstemp(prefix="esensia_", suffix=".son")
            with os.fdopen(fd, "wb") as f:
                while n and (m := self.rfile.read(min(n, 1 << 20))):
                    f.write(m)
                    n -= len(m)
        j = nouvelle(nom, chemin, texte, o)
        for vieux in [k for k, a in ANALYSES.items() if a["etat"] in ("fini", "erreur", "arret")][:-10]:
            del ANALYSES[vieux]
        ANALYSES[j["id"]] = j
        FILE.put(j)
        self.repondre({"id": j["id"]})


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8050)
    p.add_argument("--appareil", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--sans-navigateur", action="store_true")
    a = p.parse_args()
    s = ThreadingHTTPServer(("127.0.0.1", a.port), Requete)
    for f in Path(tempfile.gettempdir()).glob("esensia_*.son"):  # restes d'un arrêt en pleine analyse
        f.unlink(missing_ok=True)
    s.daemon_threads, s.modeles = True, Modeles(a.appareil)
    threading.Thread(target=travailler, args=(s.modeles,), daemon=True).start()
    url = f"http://127.0.0.1:{a.port}"
    print(f"{url}   (Ctrl+C pour arrêter ; chargement des modèles en cours)", flush=True)
    if not a.sans_navigateur:
        webbrowser.open(url)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for j in ANALYSES.values():
            if j["_chemin"]:
                Path(j["_chemin"]).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
