"""Phase 1 — Chargement, nettoyage et prétraitement du jeu NSL-KDD.

Le prétraitement est réversible : on doit pouvoir revenir dans l'espace
« physique » (octets, secondes, compteurs entiers) pour vérifier qu'un exemple
adverse correspond à un trafic réseau réalisable.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C

NUMERIC = [c for c in C.COLUMNS[:-2] if c not in C.CATEGORICAL]


def load_raw(path=C.TRAIN_FILE) -> pd.DataFrame:
    """Charge NSL-KDD, supprime doublons/valeurs manquantes, crée le label binaire."""
    df = pd.read_csv(path, header=None, names=C.COLUMNS)
    n0 = len(df)
    df = df.dropna().drop_duplicates(subset=C.COLUMNS[:-1]).reset_index(drop=True)
    df["y"] = (df["label"] != "normal").astype(int)  # 1 = attaque, 0 = normal
    df.attrs["n_duplicates_removed"] = n0 - len(df)
    return df


def split(df: pd.DataFrame, seed=C.SEED):
    """Découpage stratifié 70 % train / 10 % validation / 20 % test."""
    train, test = train_test_split(df, test_size=0.20, stratify=df["y"], random_state=seed)
    train, val = train_test_split(train, test_size=0.125, stratify=train["y"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


class Preprocessor:
    """log1p (queues lourdes) + MinMax [0,1] + One-Hot, avec transformation inverse."""

    def fit(self, df: pd.DataFrame):
        raw = df[NUMERIC].astype(float).copy()
        raw[C.LOG_FEATURES] = np.log1p(raw[C.LOG_FEATURES])
        self.min_ = raw.min().values
        self.max_ = raw.max().values
        self.range_ = np.where(self.max_ - self.min_ == 0, 1.0, self.max_ - self.min_)
        self.raw_max_ = df[NUMERIC].max().values.astype(float)  # bornes physiques
        self.categories_ = {c: sorted(str(v) for v in df[c].unique()) for c in C.CATEGORICAL}
        self.feature_names = NUMERIC + [f"{c}={v}" for c in C.CATEGORICAL
                                        for v in self.categories_[c]]
        self.n_num = len(NUMERIC)
        return self

    # -- espace physique -> espace normalisé ----------------------------------
    def _scale_numeric(self, raw: np.ndarray) -> np.ndarray:
        raw = raw.astype(float).copy()
        idx = [NUMERIC.index(c) for c in C.LOG_FEATURES]
        raw[:, idx] = np.log1p(np.maximum(raw[:, idx], 0))
        return np.clip((raw - self.min_) / self.range_, 0.0, 1.0)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        num = self._scale_numeric(df[NUMERIC].values)
        onehots = [(df[c].to_numpy(dtype=object)[:, None] == np.array(self.categories_[c], dtype=object)[None, :])
                   .astype(float) for c in C.CATEGORICAL]  # catégorie inconnue -> zéros
        return np.hstack([num] + onehots).astype(np.float64)

    # -- espace normalisé -> espace physique ----------------------------------
    def inverse_numeric(self, X: np.ndarray) -> np.ndarray:
        raw = X[:, :self.n_num] * self.range_ + self.min_
        idx = [NUMERIC.index(c) for c in C.LOG_FEATURES]
        raw[:, idx] = np.expm1(raw[:, idx])
        return raw

    def make_realistic(self, X: np.ndarray) -> np.ndarray:
        """Projette un vecteur perturbé sur l'ensemble des trafics réalisables :
        compteurs entiers et positifs, taux arrondis au centième dans [0,1],
        bornes physiques observées. Renvoie le vecteur normalisé correspondant."""
        raw = self.inverse_numeric(X)
        for j, name in enumerate(NUMERIC):
            if name in C.RATE_FEATURES:
                raw[:, j] = np.clip(np.round(raw[:, j], 2), 0.0, 1.0)
            else:
                raw[:, j] = np.clip(np.round(raw[:, j]), 0.0, self.raw_max_[j])
        out = X.copy()
        out[:, :self.n_num] = self._scale_numeric(raw)
        return out

    # -- masques du modèle de menace -------------------------------------------
    def controllable_mask(self) -> np.ndarray:
        return np.array([f in C.CONTROLLABLE for f in self.feature_names])

    def increase_only_mask(self) -> np.ndarray:
        return np.array([f in C.INCREASE_ONLY for f in self.feature_names])


def prepare(seed=C.SEED):
    """Pipeline complet : renvoie un dictionnaire prêt à l'emploi."""
    df = load_raw()
    train, val, test = split(df, seed)
    pre = Preprocessor().fit(train)
    return {
        "df": df, "pre": pre,
        "train": train, "val": val, "test": test,
        "X_train": pre.transform(train), "y_train": train["y"].values,
        "X_val": pre.transform(val), "y_val": val["y"].values,
        "X_test": pre.transform(test), "y_test": test["y"].values,
    }
