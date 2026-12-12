"""Phase 1 (suite) — Modèles cibles : Random Forest (boîte noire) et MLP (boîte blanche).

Le MLP de scikit-learn n'expose pas ses gradients par rapport à l'entrée :
on les calcule nous-mêmes par rétropropagation à partir de `coefs_` et
`intercepts_`. C'est ce gradient qu'exploitent les attaques FGSM / PGD.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from . import config as C


def train_random_forest(X, y, seed=C.SEED):
    rf = RandomForestClassifier(n_estimators=150, max_depth=None, min_samples_leaf=1,
                                n_jobs=-1, random_state=seed)
    return rf.fit(X, y)


def train_mlp(X, y, seed=C.SEED, max_iter=60):
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-4,
                        batch_size=256, learning_rate_init=1e-3, max_iter=max_iter,
                        early_stopping=True, n_iter_no_change=6, random_state=seed)
    return mlp.fit(X, y)


def mlp_logit_and_grad(mlp: MLPClassifier, X: np.ndarray):
    """Renvoie le logit de la classe « attaque » et son gradient d/dx (boîte blanche)."""
    if mlp.activation != "relu" or mlp.out_activation_ != "logistic":
        raise ValueError("Gradient implémenté pour un MLP ReLU binaire.")
    acts, pre_acts = [X], []
    h = X
    for i, (W, b) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
        z = h @ W + b
        pre_acts.append(z)
        h = np.maximum(z, 0) if i < len(mlp.coefs_) - 1 else z
        acts.append(h)
    logit = acts[-1][:, 0]
    # Rétropropagation de d(logit)/d(entrée)
    g = np.ones((X.shape[0], 1))
    for i in range(len(mlp.coefs_) - 1, -1, -1):
        if i < len(mlp.coefs_) - 1:
            g = g * (pre_acts[i] > 0)
        g = g @ mlp.coefs_[i].T
    return logit, g


class AttackClassProba:
    """Interface uniforme : P(attaque | x) pour n'importe quel classifieur sklearn."""

    def __init__(self, model):
        self.model = model

    def __call__(self, X):
        return self.model.predict_proba(X)[:, 1]
