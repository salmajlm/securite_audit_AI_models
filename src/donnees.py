"""ÉTAPE 1 — Les données : charger NSL-KDD et le transformer en nombres entre 0 et 1."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def charger():
    """Lit le fichier, enlève les doublons, et crée y : 0 = normal, 1 = attaque."""
    df = pd.read_csv(C.FICHIER_DONNEES, header=None, names=C.COLONNES)
    df = df.drop_duplicates().reset_index(drop=True)
    df["y"] = (df["label"] != "normal").astype(int)
    return df


def decouper(df):
    """80 % pour entraîner, 20 % pour tester (même proportion d'attaques des deux côtés)."""
    train, test = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=C.GRAINE)
    return train.reset_index(drop=True), test.reset_index(drop=True)


class Encodeur:
    """Transforme une connexion en un vecteur de nombres entre 0 et 1, et sait faire l'inverse.

    - Nombres : log (pour écraser les très grandes valeurs d'octets), puis ramenés entre 0 et 1.
    - Texte (protocole, service, flag) : One-Hot, une colonne 0/1 par valeur possible.
    """

    def apprendre(self, train):
        valeurs = np.log1p(train[C.NOMBRES].values.astype(float))
        self.mini = valeurs.min(axis=0)
        self.ecart = np.maximum(valeurs.max(axis=0) - self.mini, 1e-9)
        self.max_reel = train[C.NOMBRES].values.max(axis=0)
        self.categories = {c: sorted(train[c].astype(str).unique()) for c in C.TEXTE}
        self.colonnes = C.NOMBRES + [f"{c}={v}" for c in C.TEXTE for v in self.categories[c]]
        return self

    def transformer(self, df):
        nombres = (np.log1p(df[C.NOMBRES].values.astype(float)) - self.mini) / self.ecart
        one_hot = [(df[c].to_numpy(dtype=str)[:, None] == np.array(self.categories[c])).astype(float)
                   for c in C.TEXTE]
        return np.hstack([np.clip(nombres, 0, 1)] + one_hot)

    def en_vraies_valeurs(self, X):
        """Vecteur 0-1 -> vraies valeurs (octets, secondes, compteurs, taux)."""
        return np.expm1(X[:, :len(C.NOMBRES)] * self.ecart + self.mini)

    def rendre_realiste(self, X):
        """Après une modification : compteurs entiers, taux arrondis au centième."""
        reel = self.en_vraies_valeurs(X)
        for j, nom in enumerate(C.NOMBRES):
            if nom in C.TAUX:
                reel[:, j] = np.clip(np.round(reel[:, j], 2), 0, 1)
            else:
                reel[:, j] = np.clip(np.round(reel[:, j]), 0, self.max_reel[j])
        X = X.copy()
        X[:, :len(C.NOMBRES)] = np.clip((np.log1p(reel) - self.mini) / self.ecart, 0, 1)
        return X


def preparer():
    """Toute l'étape 1 : renvoie les données prêtes pour le modèle."""
    df = charger()
    train, test = decouper(df)
    enc = Encodeur().apprendre(train)
    return {"df": df, "train": train, "test": test, "enc": enc,
            "X_train": enc.transformer(train), "y_train": train["y"].values,
            "X_test": enc.transformer(test), "y_test": test["y"].values}
