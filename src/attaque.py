"""ÉTAPE 3 — L'attaque par évasion (le pirate).

Le pirate ne connaît pas l'intérieur du modèle (boîte noire) : il peut seulement lui
envoyer une connexion et lire la probabilité d'attaque qu'il répond.
Sa méthode : modifier un peu sa connexion au hasard, garder la modification si la
probabilité baisse, et recommencer, jusqu'à passer sous 0,5 (= « normal »).
"""
import numpy as np

from . import config as C


class Pirate:

    def __init__(self, encodeur, epsilon=C.EPSILON):
        self.enc = encodeur
        self.eps = epsilon
        # True pour les 22 colonnes que le pirate a le droit de modifier
        self.modifiable = np.array([col in C.CONTROLABLES for col in encodeur.colonnes])

    def respecter_les_regles(self, X_modifie, X_origine):
        """1. pas plus de ε par variable, 2. seulement les 22 variables autorisées,
        3. valeurs réalistes (entiers, taux au centième)."""
        delta = np.clip(X_modifie - X_origine, -self.eps, self.eps)
        delta[:, ~self.modifiable] = 0
        X = self.enc.rendre_realiste(np.clip(X_origine + delta, 0, 1))
        X[:, ~self.modifiable] = X_origine[:, ~self.modifiable]
        return X

    def attaquer(self, proba, X0, nb_requetes=C.NB_REQUETES, graine=C.GRAINE):
        """proba = la fonction que le pirate peut interroger.
        Renvoie les connexions déguisées et le nombre de requêtes utilisées."""
        rng = np.random.default_rng(graine)
        cols = np.where(self.modifiable)[0]
        meilleur = self.respecter_les_regles(X0.copy(), X0)
        meilleure_p = proba(meilleur)
        requetes = np.ones(len(X0), dtype=int)

        for _ in range(nb_requetes - 1):
            encore = np.where(meilleure_p >= 0.5)[0]      # connexions encore détectées
            if len(encore) == 0:
                break
            essai = meilleur[encore].copy()
            # on pousse ~30 % des variables autorisées à +ε ou -ε
            choisies = rng.random((len(encore), len(cols))) < 0.3
            signes = rng.choice([-1, 1], size=(len(encore), len(cols)))
            bloc = essai[:, cols]
            bloc[choisies] = (X0[encore][:, cols] + signes * self.eps)[choisies]
            essai[:, cols] = bloc
            essai = self.respecter_les_regles(essai, X0[encore])

            p = proba(essai)
            requetes[encore] += 1
            mieux = p < meilleure_p[encore]               # on garde si ça fait baisser
            meilleur[encore[mieux]] = essai[mieux]
            meilleure_p[encore[mieux]] = p[mieux]
        return meilleur, requetes


def taux_de_reussite(modele, X0, X_deguise):
    """ASR : parmi les attaques détectées au départ, la part qui passe après déguisement."""
    detectees = modele.predict(X0) == 1
    passees = detectees & (modele.predict(X_deguise) == 0)
    return passees.sum() / max(detectees.sum(), 1)
