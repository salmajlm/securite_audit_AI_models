"""Phase 3 — Volet défensif : un « IPS » placé devant le modèle d'IA.

Architecture à deux niveaux + durcissement :
  Niveau 1 — Détecteur d'anomalies non supervisé (LOF ou Isolation Forest),
             entraîné uniquement sur des données saines. Bloque les entrées
             situées hors de la distribution d'entraînement.
  Niveau 2 — Contrôle de cohérence kNN : si le classifieur dit « normal » alors
             que les k plus proches voisins d'entraînement sont majoritairement
             des attaques, l'entrée est suspecte (signature typique d'une évasion :
             l'exemple a franchi la frontière du modèle sans changer de voisinage).
  Durcissement — Entraînement adverse léger du Random Forest.
"""
import time

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from . import config as C
from .attacks import random_search
from .models import AttackClassProba, train_random_forest


class AnomalyGuard:
    """Niveau 1 : score d'anomalie + seuil calibré sur le trafic légitime de validation."""

    def __init__(self, kind="lof", target_fpr=C.GUARD_TARGET_FPR, max_fit=40000, seed=C.SEED):
        self.kind, self.target_fpr, self.max_fit, self.seed = kind, target_fpr, max_fit, seed

    def fit(self, X_train, X_val_legit):
        rng = np.random.default_rng(self.seed)
        if len(X_train) > self.max_fit:
            X_train = X_train[rng.choice(len(X_train), self.max_fit, replace=False)]
        if self.kind == "lof":
            self.det = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1)
        elif self.kind == "iforest":
            self.det = IsolationForest(n_estimators=200, random_state=self.seed, n_jobs=-1)
        else:
            raise ValueError(self.kind)
        self.det.fit(X_train)
        self.threshold = float(np.quantile(self.score(X_val_legit), 1 - self.target_fpr))
        return self

    def score(self, X):
        return -self.det.score_samples(X)  # plus grand = plus anormal

    def flags(self, X, y_pred=None):
        return self.score(X) > self.threshold


class ConsistencyGuard:
    """Niveau 2 : vote des k plus proches voisins vs décision du classifieur."""

    def __init__(self, k=10, vote=0.5):
        self.k, self.vote = k, vote

    def fit(self, X_train, y_train):
        self.nn = NearestNeighbors(n_neighbors=self.k, n_jobs=-1).fit(X_train)
        self.y_train = np.asarray(y_train)
        return self

    def attack_vote(self, X):
        _, idx = self.nn.kneighbors(X)
        return self.y_train[idx].mean(axis=1)

    def flags(self, X, y_pred):
        return (np.asarray(y_pred) == 0) & (self.attack_vote(X) > self.vote)


class DefendedIDS:
    """Pipeline protégé : [Garde(s)] -> [Classifieur].
    Décision finale : 1 (alerte) si le modèle détecte une attaque OU si une garde
    bloque l'entrée ; 0 sinon. `explain` détaille la raison."""

    def __init__(self, model, guards):
        self.model, self.guards = model, guards

    def explain(self, X):
        y_model = self.model.predict(X)
        blocked = {name: g.flags(X, y_model) for name, g in self.guards.items()}
        any_block = np.zeros(len(X), bool)
        for b in blocked.values():
            any_block |= b
        return y_model, blocked, any_block

    def predict(self, X):
        y_model, _, any_block = self.explain(X)
        return np.where(any_block, 1, y_model)

    def predict_proba(self, X):
        """Vue « boîte noire » offerte à l'attaquant : une entrée bloquée renvoie 1."""
        p = self.model.predict_proba(X)[:, 1]
        _, _, any_block = self.explain(X)
        p = np.where(any_block, 1.0, p)
        return np.c_[1 - p, p]


def adversarial_training(model, X_train, y_train, tm, n_adv=4000, queries=150, seed=C.SEED):
    """Génère des exemples adverses (boîte noire) sur des attaques d'entraînement,
    les ré-étiquette « attaque » et réentraîne le Random Forest sur le mélange."""
    rng = np.random.default_rng(seed)
    attacks_idx = np.where(np.asarray(y_train) == 1)[0]
    sel = rng.choice(attacks_idx, min(n_adv, attacks_idx.size), replace=False)
    t0 = time.time()
    X_adv, _ = random_search(AttackClassProba(model), X_train[sel], tm, queries, seed=seed + 1)
    X_mix = np.vstack([X_train, X_adv])
    y_mix = np.r_[y_train, np.ones(len(sel), dtype=int)]
    hardened = train_random_forest(X_mix, y_mix, seed=seed)
    return hardened, {"n_exemples_adverses": int(len(sel)), "duree_s": time.time() - t0}


def latency_ms(fn, X, repeats=3):
    """Temps moyen d'inférence par lot de len(X) requêtes, en millisecondes."""
    best = np.inf
    for _ in range(repeats):
        t = time.perf_counter()
        fn(X)
        best = min(best, time.perf_counter() - t)
    return best * 1000
