"""Les figures du README (docs/images/), tracées à partir des sorties livrées. CPU, moins d'une minute.

    python src/figures_readme.py

Lit data/processed/selection_base.npz et selection_predictions.npz (src/selection_imbriquee.py), data/processed/cas/
(src/cas.py, src/cas_texte.py) et data/annotations/resultats.csv. Les deux figures tirées du rapport
(trajectoires.png, questions_au_fil.png) viennent des notebooks 06 et 07.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from commun import PROCESSED, RACINE, auc, tirages  # noqa: E402
from comparer import ic, logit  # noqa: E402
from trous import segments_douteux  # noqa: E402

SORTIE = RACINE / "docs" / "images"
ENCRE, GRIS, GRILLE = "#191919", "#666666", "#e6e6e6"
COMBI, VECTEUR, FAITS, REF, ALERTE = "#b0206e", "#6a4ce2", "#00b894", "#9e9e9e", "#e2574c"
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.family": ["Segoe UI", "Lato", "DejaVu Sans"], "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": GRIS, "xtick.color": GRIS, "ytick.color": ENCRE, "text.color": ENCRE,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlepad": 12,
    "axes.grid": True, "grid.color": GRILLE, "axes.axisbelow": True, "legend.frameon": False,
})


VIRGULE = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def enregistrer(fig, nom):
    SORTIE.mkdir(parents=True, exist_ok=True)
    fig.savefig(SORTIE / nom, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("écrit", SORTIE / nom)


def predictions_hors_pli():
    """Comme selection_imbriquee.analyser : prédictions des plis externes, 5 répétitions x 700 appels."""
    from selection_imbriquee import candidats, combinaisons, sigmoide

    D = dict(np.load(PROCESSED / "selection_base.npz", allow_pickle=True))
    R = dict(np.load(PROCESSED / "selection_predictions.npz"))
    y, P = D["y"], D["plis"]
    out = {}
    for n in (100, 200, 0):
        ext = {}
        for c in candidats(n, D):
            ext[c] = [R[f"{n}|{c}|{k}|externe"] for k in range(len(P))]
        for c, (a, b) in combinaisons(n).items():
            ext[c] = [sigmoide(logit(u) + logit(v)) for u, v in zip(ext[a], ext[b])]
        for c, liste in ext.items():
            M = np.zeros((5, len(y)))
            for (r, tr, te), p in zip(P, liste):
                M[r, te] = p
            out[n, c] = M
    return y, D["groupe"], out


def resultats(y, tir, X):
    modeles = [  # (nom affiché, candidat, famille)
        ("harrier + UltraBERT-JEV (16 questions)", "harrier + UltraBERT-JEV 16", COMBI),
        ("UltraBERT-JEV (16 questions) + TF-IDF", "UltraBERT-JEV 16 + TF-IDF", COMBI),
        ("harrier 0.6B", "harrier 0.6B, blocs", VECTEUR),
        ("UltraBERT-Embed", "UltraBERT-Embed", VECTEUR),
        ("gte-modernbert", "gte-modernbert (grille du notebook 03)", VECTEUR),
        ("EmbeddingGemma 2", "EmbeddingGemma 2, blocs", VECTEUR),
        ("UltraBERT-JEV, 16 questions", "UltraBERT-JEV, 16 signaux", FAITS),
        ("UltraBERT-JEV, « y a-t-il un mort ? »", "UltraBERT-JEV, question directe", FAITS),
        ("Laya, 16 questions", "Laya anglais, 16 signaux", FAITS),
        ("TF-IDF (référence)", "TF-IDF (référence)", REF),
    ]
    v = [ic(lambda i, c=c: auc(y[i], X[0, c][:, i]), tir) for _, c, _ in modeles]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ypos = np.arange(len(modeles))[::-1]
    for (nom, c, coul), (m, b, h), yy in zip(modeles, v, ypos):
        ax.barh(yy, m - 0.6, left=0.6, height=0.62, color=coul, alpha=0.9)
        ax.errorbar(m, yy, xerr=[[m - b], [h - m]], fmt="none", ecolor=ENCRE, elinewidth=1, capsize=3)
        ax.text(h + 0.004, yy, f"{m:.3f}".replace(".", ","), va="center", fontsize=9, color=ENCRE)
    ax.set_yticks(ypos, [m[0] for m in modeles])
    ax.set_xlim(0.6, 0.87)
    ax.xaxis.set_major_formatter(VIRGULE)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("AUC hors pli, appel complet (trait : intervalle de confiance à 95 %)")
    ax.set_title("Lire des faits et un vecteur, puis additionner : 0,822")
    for coul, nom in ((COMBI, "deux modèles combinés"), (VECTEUR, "vecteur du texte"), (FAITS, "réponses à des questions"),
                      (REF, "référence")):
        ax.barh(np.nan, 0, color=coul, label=nom)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.17), ncol=4, fontsize=9, handlelength=1.2)
    enregistrer(fig, "resultats.png")


def longueur(y, tir, X):
    modeles = [("harrier + UltraBERT-JEV", "harrier + UltraBERT-JEV 16", COMBI, "-"),
               ("harrier 0.6B", None, VECTEUR, "-"),
               ("UltraBERT-JEV, 16 questions", "UltraBERT-JEV, 16 signaux", FAITS, "-"),
               ("TF-IDF (référence)", "TF-IDF (référence)", REF, "--")]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(3)
    for nom, c, coul, st in modeles:
        cles = [c or ("harrier 0.6B" if n else "harrier 0.6B, blocs") for n in (100, 200, 0)]
        v = np.array([ic(lambda i, n=n, k=k: auc(y[i], X[n, k][:, i]), tir) for n, k in zip((100, 200, 0), cles)])
        if coul == COMBI:
            ax.fill_between(x, v[:, 1], v[:, 2], color=coul, alpha=0.12, linewidth=0)
        ax.plot(x, v[:, 0], st, color=coul, lw=2.4, marker="o", ms=6, label=nom)
        ax.annotate(f"{v[-1, 0]:.3f}".replace(".", ","), (2, v[-1, 0]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=coul)
    ax.set_xticks(x, ["100 mots\n(≈ 50 s)", "200 mots\n(≈ 1 min 35)", "appel complet"])
    ax.set_xlim(-0.2, 2.35)
    ax.set_ylabel("AUC hors pli")
    ax.yaxis.set_major_formatter(VIRGULE)
    ax.grid(axis="x", visible=False)
    ax.set_title("Plus on écoute, mieux on classe (bande : intervalle à 95 % du meilleur)")
    ax.legend(loc="upper left", fontsize=9)
    enregistrer(fig, "longueur.png")


def erreurs():
    r = pd.read_csv(RACINE / "data" / "annotations" / "resultats.csv")
    w = r.groupby("cause").poids.sum() / r.poids.sum()
    parts = [("bien classés", "bien classé", "#7fbf9e"), ("erreurs du modèle", "erreur du modèle", ALERTE),
             ("information absente de l'appel", "information absente de l'appel", REF),
             ("appel grave, issue différente", "appel grave, issue différente", "#f0a35e")]
    fig, ax = plt.subplots(figsize=(8.6, 2.2))
    g = 0
    # étiquettes des petites parts : au-dessus ou au-dessous, alignées pour ne pas se chevaucher
    place = {1: (0.29, 18, "bottom", "right"), 2: (-0.29, -18, "top", "center"), 3: (0.29, 18, "bottom", "left")}
    for i, (nom, cle, coul) in enumerate(parts):
        p = 100 * w.get(cle, 0)
        ax.barh(0, p, left=g, color=coul, height=0.55, edgecolor="white", linewidth=1.5)
        txt = f"{nom} : {p:.1f} %".replace(".", ",")
        if p > 20:
            ax.text(g + p / 2, 0, txt, ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
        else:
            yy, dy, va, ha = place[i]
            ax.annotate(txt, (g + p / 2, yy), xytext=(0, dy), textcoords="offset points", ha=ha, va=va, fontsize=9.5,
                        color=coul if coul != REF else GRIS, fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=GRIS, lw=0.8))
        g += p
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.9, 0.9)
    ax.axis("off")
    ax.set_title("D'où viennent les erreurs : 64 appels annotés à l'aveugle, repondérés", pad=4)
    enregistrer(fig, "erreurs.png")


def call_694():
    c = "call_694"
    z, j = np.load(PROCESSED / "cas" / f"{c}.npz"), json.load(open(PROCESSED / "cas" / f"{c}.json", encoding="utf-8"))
    T = np.load(PROCESSED / "cas" / "texte_evolution_modeles.npz")
    duree = float(z["duree"]) / 60
    douteux = segments_douteux(j["segments"])
    merci = sum("thank you" in s["text"].lower() for s in douteux)
    derniere = max(s["end"] for s in j["segments"] if s not in douteux) / 60
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 4.6), sharex=True, gridspec_kw={"height_ratios": [0.6, 1.5], "hspace": 0.12})
    a = axes[0]
    for s in j["segments"]:
        d = s in douteux
        a.barh(0, max((s["end"] - s["start"]) / 60, 0.03), left=s["start"] / 60, height=0.7,
               color=ALERTE if d else "#5b8def", linewidth=0)
    a.axvline(derniere, color=ENCRE, lw=1, ls=":")
    a.text(derniere - 0.15, 0.62, f"dernière phrase\nfiable : {int(derniere)} min {round(60 * (derniere % 1)):02d}", ha="right",
           va="bottom", fontsize=9, color="#3f6fd8")
    a.text((derniere + duree) / 2, 0.62, f"ensuite, Whisper écrit « Thank you. » {merci} fois", ha="center", va="bottom",
           fontsize=9, color=ALERTE)
    a.set_ylim(-0.6, 1.6)
    a.set_yticks([0], ["texte\ntranscrit"])
    a.tick_params(axis="y", length=0)
    a.grid(False)
    a.spines["left"].set_visible(False)
    a.spines["bottom"].set_visible(False)
    a.tick_params(axis="x", length=0)
    a.set_title(f"{c} : la parole s'arrête, le texte ne voit pas le décès")
    a = axes[1]
    fin = np.array([m[1] for m in j["mots"]]) / 60
    for nom, cle, coul in (("harrier 0.6B", "harrier", VECTEUR), ("UltraBERT-JEV", "jev", FAITS), ("BERT simple", "bert", REF)):
        mots, p = T[f"{c}|{cle}|mots"], T[f"{c}|{cle}|p"]
        t = np.append(fin[np.clip(mots - 1, 0, len(fin) - 1)], duree)
        a.step(t, np.append(p, p[-1]), where="post", color=coul, lw=2.2, label=nom)
    a.axhline(0.587, color=GRIS, ls="--", lw=1)
    a.text(duree * 0.3, 0.605, "part des décès dans le jeu (59 %)", fontsize=8.5, color=GRIS, va="bottom")
    a.set_ylim(0, 1)
    a.set_ylabel("score du texte")
    a.yaxis.set_major_formatter(VIRGULE)
    a.set_xlabel("minutes d'appel")
    a.set_xlim(0, duree)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=9, ncol=3)
    enregistrer(fig, "call_694.png")


if __name__ == "__main__":
    y, g, X = predictions_hors_pli()
    tir = tirages(g)
    resultats(y, tir, X)
    longueur(y, tir, X)
    erreurs()
    call_694()
