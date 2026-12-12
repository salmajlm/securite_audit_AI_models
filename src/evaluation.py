"""Phase 4 — Métriques et visualisations (matplotlib uniquement)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_curve, auc)

# Palette (ordre catégoriel fixe, validée daltonisme)
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
})


def classif_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "fpr": float(((y_pred == 1) & (y_true == 0)).sum() / max((y_true == 0).sum(), 1)),
    }


def plot_confusions(cases, path):
    """cases : liste de (titre, y_true, y_pred)."""
    fig, axes = plt.subplots(1, len(cases), figsize=(3.6 * len(cases), 3.4))
    for ax, (title, yt, yp) in zip(np.atleast_1d(axes), cases):
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum() / 2)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=13,
                        color="white" if cm[i, j] > cm.sum() / 4 else INK, fontweight="bold")
        ax.set_xticks([0, 1], ["Normal", "Attaque"])
        ax.set_yticks([0, 1], ["Normal", "Attaque"])
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        ax.set_title(title)
        ax.grid(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_eps_curves(eps, curves, path, title):
    """curves : dict nom -> (liste ASR, couleur, style)."""
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, (vals, color, ls) in curves.items():
        ax.plot(eps, np.array(vals) * 100, ls, color=color, lw=2, marker="o", ms=7,
                markeredgecolor="white", markeredgewidth=1.5, label=name)
    ax.set_xlabel("Budget de perturbation ε (norme L∞, espace normalisé)")
    ax.set_ylabel("Taux de succès de l'attaque (%)")
    ax.set_ylim(-3, 103)
    ax.set_title(title, loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.savefig(path)
    plt.close(fig)


def plot_feature_sensitivity(names, mean_abs_delta, freq, path, top=12):
    order = np.argsort(mean_abs_delta)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(np.array(names)[order], mean_abs_delta[order], color=BLUE, height=0.6)
    for y, i in enumerate(order):
        ax.text(mean_abs_delta[i], y, f"  modifiée dans {freq[i]*100:.0f} % des cas",
                va="center", fontsize=8, color=INK2)
    ax.set_xlabel("|δ| moyen (espace normalisé) sur les évasions réussies")
    ax.set_title("Variables exploitées par l'attaquant", loc="left")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, mean_abs_delta.max() * 1.6)
    fig.savefig(path)
    plt.close(fig)


def plot_pca(X_normal, X_attack, X_adv, path):
    pca = PCA(n_components=2, random_state=0).fit(np.vstack([X_normal, X_attack]))
    fig, ax = plt.subplots(figsize=(7, 5))
    for X, c, lab, m in [(X_normal, BLUE, "Trafic normal", "o"),
                         (X_attack, ORANGE, "Attaque d'origine (détectée)", "o"),
                         (X_adv, VIOLET, "Attaque perturbée (évasion réussie)", "^")]:
        Z = pca.transform(X)
        ax.scatter(Z[:, 0], Z[:, 1], s=14, c=c, marker=m, alpha=0.65, label=lab,
                   edgecolors="white", linewidths=0.3)
    ax.set_xlabel("Composante principale 1")
    ax.set_ylabel("Composante principale 2")
    ax.set_title("Déplacement des échantillons à travers la frontière (ACP)", loc="left")
    ax.legend(loc="best", markerscale=1.6)
    fig.savefig(path)
    plt.close(fig)


def plot_guard_roc(score_sets, path):
    """score_sets : dict nom -> (scores_légitimes, scores_adverses, couleur)."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for name, (s_leg, s_adv, color) in score_sets.items():
        y = np.r_[np.zeros(len(s_leg)), np.ones(len(s_adv))]
        fpr, tpr, _ = roc_curve(y, np.r_[s_leg, s_adv])
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "--", color=INK2, lw=1)
    ax.set_xlabel("Taux de faux positifs (trafic légitime bloqué)")
    ax.set_ylabel("Taux de détection des entrées adverses")
    ax.set_title("ROC des filtres de détection", loc="left")
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def plot_scenarios(rows, path):
    """rows : liste de (scénario, rappel attaques, FPR légitime)."""
    labels = [r[0] for r in rows]
    x = np.arange(len(rows))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.2))
    b1 = ax.bar(x - w / 2 - 0.01, [r[1] * 100 for r in rows], w, color=BLUE,
                label="Attaques détectées (rappel)")
    b2 = ax.bar(x + w / 2 + 0.01, [r[2] * 100 for r in rows], w, color=ORANGE,
                label="Trafic légitime bloqué (FPR)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
                    f"{b.get_height():.1f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylabel("%")
    ax.set_ylim(0, 110)
    ax.set_title("Comparaison des scénarios (ε = budget par défaut)", loc="left")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.14))
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)
