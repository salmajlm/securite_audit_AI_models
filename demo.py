"""Démonstration de soutenance : une attaque réseau réelle, son contournement,
puis son blocage par IDS-Shield. Durée : ~1 minute sur CPU.

Usage : python demo.py [--index N] [--eps 0.15]
"""
import argparse
import time

import numpy as np

from src import attacks as A
from src import config as C
from src import data as Dm
from src import defenses as Df
from src import models as M

R, G, Y, B, DIM, END = "\033[91m", "\033[92m", "\033[93m", "\033[94m", "\033[2m", "\033[0m"


def title(t):
    print(f"\n{B}{'═' * 70}\n  {t}\n{'═' * 70}{END}")


def verdict(p, blocked=None):
    if blocked:
        return f"{G}■ BLOQUÉ par la garde ({blocked}){END}"
    return f"{R}■ ATTAQUE détectée{END}" if p >= 0.5 else f"{Y}■ NORMAL — laissé passer{END}"


def main(index, eps):
    import os
    os.system("")  # active les couleurs ANSI sous Windows
    title("1. Préparation du système cible (IDS à base de Random Forest)")
    t = time.time()
    D = Dm.prepare()
    rf = M.train_random_forest(D["X_train"], D["y_train"])
    print(f"   Modèle entraîné sur {len(D['X_train'])} connexions en {time.time() - t:.1f} s")

    tm = A.ThreatModel(D["pre"], eps)
    att = np.where((D["y_test"] == 1) & (rf.predict(D["X_test"]) == 1))[0]
    rng = np.random.default_rng(index)
    candidates = rng.choice(att, 60, replace=False)
    X0s = D["X_test"][candidates]
    Xa, _ = A.random_search(M.AttackClassProba(rf), X0s, tm, C.BLACKBOX_QUERIES)
    ok = np.where(rf.predict(Xa) == 0)[0]
    if ok.size == 0:
        print("Aucune évasion trouvée sur cet échantillon, essayez un autre --index ou un ε plus grand.")
        return
    k = ok[0]
    i, x0, xa = candidates[k], X0s[k:k + 1], Xa[k:k + 1]
    row = D["test"].iloc[i]

    title(f"2. Connexion malveillante réelle : type « {row['label']} » "
          f"({row['protocol_type']}/{row['service']}, flag {row['flag']})")
    p0 = rf.predict_proba(x0)[0, 1]
    print(f"   P(attaque) = {p0:.3f}   →  {verdict(p0)}")

    title(f"3. L'attaquant perturbe son trafic (boîte noire, ε = {eps})")
    raw0, rawa = D["pre"].inverse_numeric(x0)[0], D["pre"].inverse_numeric(xa)[0]
    print(f"   {'variable':<30}{'avant':>12}{'après':>12}")
    for name, a, b in zip(Dm.NUMERIC, raw0, rawa):
        if abs(a - b) > 1e-6:
            print(f"   {name:<30}{a:>12.2f}{b:>12.2f}")
    print(f"   {DIM}(protocole, service, flag et charge utile inchangés){END}")
    pa = rf.predict_proba(xa)[0, 1]
    print(f"\n   P(attaque) = {pa:.3f}   →  {verdict(pa)}   {R}← contournement réussi{END}")

    title("4. Activation d'IDS-Shield (LOF + contrôle de cohérence kNN)")
    t = time.time()
    lof = Df.AnomalyGuard("lof").fit(D["X_train"], D["X_val"][D["y_val"] == 0])
    knn = Df.ConsistencyGuard().fit(D["X_train"], D["y_train"])
    ids = Df.DefendedIDS(rf, {"LOF": lof, "kNN": knn})
    print(f"   Gardes entraînées en {time.time() - t:.1f} s")
    _, blocked, _ = ids.explain(xa)
    who = [n for n, b in blocked.items() if b[0]]
    print(f"   Score LOF = {lof.score(xa)[0]:.2f} (seuil {lof.threshold:.2f}) | "
          f"vote kNN « attaque » = {knn.attack_vote(xa)[0]*100:.0f} %")
    print(f"\n   Même entrée perturbée  →  {verdict(pa, ' + '.join(who) if who else None)}")

    Xn = D["X_test"][D["y_test"] == 0][:500]
    print(f"\n   {DIM}Contrôle : {ids.predict(Xn).mean()*100:.1f} % de 500 connexions légitimes "
          f"bloquées à tort.{END}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=0, help="graine de l'échantillon montré")
    ap.add_argument("--eps", type=float, default=C.EPSILON)
    main(**vars(ap.parse_args()))
