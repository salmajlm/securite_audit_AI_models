"""ÉTAPE 4 — Les deux défenses.

Défense 1 — Filtre des voisins (placé devant le modèle, comme un IPS) :
    une attaque déguisée trompe le modèle, mais elle ressemble toujours à des attaques.
    On regarde ses 10 connexions les plus proches dans les données d'entraînement :
    si le modèle dit « normal » alors que la majorité des voisins sont des attaques,
    c'est suspect -> on bloque.

Défense 2 — Entraînement adverse :
    on fabrique des attaques déguisées, on les ajoute aux données avec le label
    « attaque », et on réentraîne le modèle. Il apprend à reconnaître les déguisements.
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors

from .modele import entrainer, proba_attaque


class FiltreVoisins:

    def apprendre(self, X_train, y_train):
        self.voisins = NearestNeighbors(n_neighbors=10, n_jobs=-1).fit(X_train)
        self.y_train = np.asarray(y_train)
        return self

    def part_attaques_voisins(self, X):
        """Pour chaque connexion : part de ses 10 voisins qui sont des attaques (0 à 1)."""
        _, idx = self.voisins.kneighbors(X)
        return self.y_train[idx].mean(axis=1)

    def bloque(self, X, decision_modele):
        """Bloque si le modèle dit « normal » mais que les voisins disent « attaque ».
        (On ne vérifie que les connexions que le modèle laisse passer.)"""
        bloque = np.zeros(len(X), dtype=bool)
        a_verifier = np.where(decision_modele == 0)[0]
        if len(a_verifier) > 0:
            bloque[a_verifier] = self.part_attaques_voisins(X[a_verifier]) > 0.5
        return bloque


def decision_protegee(modele, filtre, X):
    """Décision finale du système protégé : 1 = alerte, 0 = laissé passer."""
    decision = modele.predict(X)
    return np.where(filtre.bloque(X, decision), 1, decision)


def proba_protegee(modele, filtre, X):
    """Ce que voit le pirate face au système protégé : une connexion bloquée répond 1."""
    p = proba_attaque(modele, X)
    return np.where(filtre.bloque(X, (p >= 0.5).astype(int)), 1.0, p)


def entrainement_adverse(modele, X_train, y_train, pirate, nb_exemples=3000, graine=1):
    """Réentraîne le modèle avec des attaques déguisées en plus."""
    rng = np.random.default_rng(graine)
    attaques = X_train[rng.choice(np.where(y_train == 1)[0], nb_exemples, replace=False)]
    deguisees, _ = pirate.attaquer(lambda X: proba_attaque(modele, X), attaques,
                                   nb_requetes=150, graine=graine)
    X_plus = np.vstack([X_train, deguisees])
    y_plus = np.concatenate([y_train, np.ones(nb_exemples, dtype=int)])
    return entrainer(X_plus, y_plus)
