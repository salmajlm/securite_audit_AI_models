"""Phase 2 — Volet offensif : attaques par évasion sous contraintes de réalisme.

Trois scénarios :
  * FGSM / PGD  (boîte blanche)  : gradient du MLP, perturbation L-infini bornée.
  * Transfert   (boîte grise)    : exemples PGD générés sur le MLP, rejoués sur le RF.
  * Random Search (boîte noire)  : seules les probabilités du RF sont observées
                                   (requêtes à l'API du modèle), aucun gradient.

Toutes les attaques respectent le modèle de menace (`ThreatModel`) :
masque des variables contrôlables, contraintes monotones, budget epsilon,
puis projection sur un trafic physiquement réalisable.
"""
import numpy as np

from . import config as C
from .models import mlp_logit_and_grad


class ThreatModel:
    def __init__(self, pre, eps=C.EPSILON):
        self.pre = pre
        self.eps = eps
        self.mask = pre.controllable_mask()
        self.inc_only = pre.increase_only_mask()

    def project(self, X_adv, X0):
        """Projection sur la boule L-infini + masque + monotonie + bornes [0,1]."""
        d = np.clip(X_adv - X0, -self.eps, self.eps)
        d[:, ~self.mask] = 0.0
        d[:, self.inc_only] = np.maximum(d[:, self.inc_only], 0.0)
        return np.clip(X0 + d, 0.0, 1.0)

    def finalize(self, X_adv, X0):
        """Projection + réalisme physique (entiers, taux au centième)."""
        X = self.pre.make_realistic(self.project(X_adv, X0))
        X[:, ~self.mask] = X0[:, ~self.mask]  # garantie : rien d'autre n'a bougé
        return X


# --- Boîte blanche -------------------------------------------------------------
def fgsm(mlp, X0, tm: ThreatModel):
    _, g = mlp_logit_and_grad(mlp, X0)
    return tm.finalize(X0 - tm.eps * np.sign(g), X0)


def pgd(mlp, X0, tm: ThreatModel, steps=C.PGD_STEPS, alpha=None, seed=C.SEED):
    """Projected Gradient Descent : on fait baisser le logit « attaque »."""
    rng = np.random.default_rng(seed)
    alpha = alpha or 2.5 * tm.eps / steps
    X = tm.project(X0 + rng.uniform(-tm.eps, tm.eps, X0.shape) * 0.5, X0)  # départ aléatoire
    for _ in range(steps):
        _, g = mlp_logit_and_grad(mlp, X)
        X = tm.project(X - alpha * np.sign(g), X0)
    return tm.finalize(X, X0)


# --- Boîte noire (requêtes uniquement) ----------------------------------------
def random_search(proba_fn, X0, tm: ThreatModel, n_queries=C.BLACKBOX_QUERIES,
                  p_feat=0.3, seed=C.SEED):
    """Attaque par recherche aléatoire sur les sommets de la boule L-infini
    (inspirée de Square Attack, adaptée au tabulaire). Seule P(attaque|x) est lue.
    Renvoie (X_adv, nb_requêtes_par_échantillon)."""
    rng = np.random.default_rng(seed)
    n, d = X0.shape
    ctrl = np.where(tm.mask)[0]
    X_best = tm.finalize(X0.copy(), X0)
    p_best = proba_fn(X_best)
    queries = np.ones(n, dtype=int)
    active = p_best >= 0.5
    for _ in range(n_queries - 1):
        idx = np.where(active)[0]
        if idx.size == 0:
            break
        delta = X_best[idx] - X0[idx]
        chosen = rng.random((idx.size, ctrl.size)) < p_feat
        signs = rng.choice([-1.0, 1.0], size=(idx.size, ctrl.size))
        new = delta[:, ctrl]
        new[chosen] = (signs * tm.eps)[chosen]
        delta[:, ctrl] = new
        cand = tm.finalize(X0[idx] + delta, X0[idx])
        p = proba_fn(cand)
        queries[idx] += 1
        better = p < p_best[idx]
        X_best[idx[better]] = cand[better]
        p_best[idx[better]] = p[better]
        active[idx] = p_best[idx] >= 0.5
    return X_best, queries


# --- Métriques offensives -----------------------------------------------------
def attack_report(model, X0, X_adv, name=""):
    """ASR = part des attaques initialement détectées qui passent après perturbation."""
    y0 = model.predict(X0)
    ya = model.predict(X_adv)
    detected = y0 == 1
    success = detected & (ya == 0)
    diff = X_adv - X0
    succ = success if success.any() else detected
    return {
        "attaque": name,
        "n_detectees_avant": int(detected.sum()),
        "n_contournements": int(success.sum()),
        "ASR": float(success.sum() / max(detected.sum(), 1)),
        "L2_moyen": float(np.linalg.norm(diff[succ], axis=1).mean()),
        "Linf_moyen": float(np.abs(diff[succ]).max(axis=1).mean()),
        "n_features_modifiees": float((np.abs(diff[succ]) > 1e-9).sum(axis=1).mean()),
    }
