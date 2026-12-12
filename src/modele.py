"""ÉTAPE 2 — Le détecteur d'intrusions : un Random Forest."""
from sklearn.ensemble import RandomForestClassifier

from . import config as C


def entrainer(X, y):
    """150 arbres de décision qui votent : normal (0) ou attaque (1)."""
    return RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=C.GRAINE).fit(X, y)


def proba_attaque(modele, X):
    """Probabilité d'attaque entre 0 et 1. Au-dessus de 0,5 : le modèle dit « attaque »."""
    return modele.predict_proba(X)[:, 1]
