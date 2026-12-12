"""IDS-Shield — tout le projet en un script :  python main.py   (~3 min)

1. Données    -> 2. Modèle    -> 3. Attaque    -> 4. Défenses    -> 5. Résultats
Tout est écrit dans le dossier results/.
"""
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src import config as C
from src.attaque import Pirate, taux_de_reussite
from src.defense import FiltreVoisins, decision_protegee, entrainement_adverse, proba_protegee
from src.donnees import preparer
from src.modele import entrainer, proba_attaque

C.DOSSIER_RESULTATS.mkdir(exist_ok=True)


def mesures(y_vrai, y_predit):
    return {
        "accuracy": accuracy_score(y_vrai, y_predit),
        "precision": precision_score(y_vrai, y_predit),
        "recall": recall_score(y_vrai, y_predit),              # attaques détectées
        "f1": f1_score(y_vrai, y_predit),
        "fpr": float(np.mean(y_predit[y_vrai == 0] == 1)),      # trafic normal bloqué à tort
    }


# ------------------------------------------------------------------ 1. Données
print("1. Données")
D = preparer()
print(f"   {len(D['df'])} connexions, {D['df']['y'].mean()*100:.1f} % d'attaques, "
      f"{D['X_train'].shape[1]} colonnes après encodage")

# ------------------------------------------------------------------ 2. Modèle
print("2. Modèle")
rf = entrainer(D["X_train"], D["y_train"])
f1_test = f1_score(D["y_test"], rf.predict(D["X_test"]))
print(f"   Random Forest : F1 = {f1_test:.4f} sur le jeu de test")

# On évalue sur 1000 attaques et 1000 connexions normales du jeu de test
rng = np.random.default_rng(C.GRAINE)
X_att = D["X_test"][rng.choice(np.where(D["y_test"] == 1)[0], 1000, replace=False)]
X_norm = D["X_test"][rng.choice(np.where(D["y_test"] == 0)[0], 1000, replace=False)]
y_vrai = np.array([0] * 1000 + [1] * 1000)

# ------------------------------------------------------------------ 3. Attaque
print(f"3. Attaque (ε = {C.EPSILON}, {C.NB_REQUETES} requêtes max)")
pirate = Pirate(D["enc"])
X_deg, requetes = pirate.attaquer(lambda X: proba_attaque(rf, X), X_att)
asr = taux_de_reussite(rf, X_att, X_deg)
print(f"   {asr*100:.1f} % des attaques passent après déguisement "
      f"({requetes.mean():.0f} requêtes en moyenne)")

# ------------------------------------------------------------------ 4. Défenses
print("4. Défenses")
filtre = FiltreVoisins().apprendre(D["X_train"], D["y_train"])
rf_durci = entrainement_adverse(rf, D["X_train"], D["y_train"], pirate)
# Le pirate est malin : il relance son attaque contre chaque nouvelle défense
X_deg_durci, _ = pirate.attaquer(lambda X: proba_attaque(rf_durci, X), X_att, graine=7)
X_deg_tout, _ = pirate.attaquer(lambda X: proba_protegee(rf_durci, filtre, X), X_att, graine=11)

# ------------------------------------------------------------------ 5. Résultats
print("5. Résultats")
scenarios = {
    "Sans attaque": rf.predict(np.vstack([X_norm, X_att])),
    "Attaque, sans défense": rf.predict(np.vstack([X_norm, X_deg])),
    "Attaque + filtre des voisins": decision_protegee(rf, filtre, np.vstack([X_norm, X_deg])),
    "Attaque + modèle durci": rf_durci.predict(np.vstack([X_norm, X_deg_durci])),
    "Attaque + les deux défenses": decision_protegee(rf_durci, filtre, np.vstack([X_norm, X_deg_tout])),
}
R = {"epsilon": C.EPSILON, "f1_test": f1_test, "asr_sans_defense": asr,
     "requetes_moyennes": float(requetes.mean()),
     "scenarios": {nom: mesures(y_vrai, pred) for nom, pred in scenarios.items()}}
for nom, m in R["scenarios"].items():
    print(f"   {nom:<32} attaques détectées {m['recall']*100:5.1f} % | "
          f"normales bloquées {m['fpr']*100:4.1f} %")

# Temps de réponse pour 1000 connexions
t = time.perf_counter(); rf.predict(X_norm); t1 = time.perf_counter() - t
t = time.perf_counter(); decision_protegee(rf, filtre, X_norm); t2 = time.perf_counter() - t
R["temps_ms_1000"] = {"modele_seul": t1 * 1000, "avec_filtre": t2 * 1000}

# Un exemple concret, en vraies valeurs
i = int(np.argmax((rf.predict(X_att) == 1) & (rf.predict(X_deg) == 0)))
avant, apres = D["enc"].en_vraies_valeurs(X_att[i:i + 1])[0], D["enc"].en_vraies_valeurs(X_deg[i:i + 1])[0]
R["exemple"] = {"p_avant": float(proba_attaque(rf, X_att[i:i + 1])[0]),
                "p_apres": float(proba_attaque(rf, X_deg[i:i + 1])[0]),
                "changements": [(n, round(float(a), 2), round(float(b), 2))
                                for n, a, b in zip(C.NOMBRES, avant, apres) if abs(a - b) > 1e-6]}

# Succès du pirate selon ε
print("   Courbe selon ε…")
liste_eps = [0.05, 0.10, 0.15, 0.20, 0.30]
courbe = {"Sans défense": [], "Avec filtre des voisins": [], "Avec modèle durci": []}
for eps in liste_eps:
    p = Pirate(D["enc"], eps)
    Xd, _ = p.attaquer(lambda X: proba_attaque(rf, X), X_att)
    detectees = rf.predict(X_att) == 1
    passees = detectees & (rf.predict(Xd) == 0)
    courbe["Sans défense"].append(passees.mean() / detectees.mean())
    courbe["Avec filtre des voisins"].append((passees & ~filtre.bloque(Xd, rf.predict(Xd))).mean() / detectees.mean())
    Xd2, _ = p.attaquer(lambda X: proba_attaque(rf_durci, X), X_att, graine=7)
    courbe["Avec modèle durci"].append(taux_de_reussite(rf_durci, X_att, Xd2))
R["courbe_epsilon"] = {"epsilon": liste_eps, **courbe}

# ------------------------------------------------------------------ Figures
BLEU, ORANGE, ROUGE, VERT, GRIS = "#257de0", "#f47230", "#c8323c", "#0f7c7e", "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

# Figure 1 : les 5 scénarios
fig, ax = plt.subplots(figsize=(9, 4))
noms = list(R["scenarios"])
x = np.arange(len(noms))
rec = [R["scenarios"][n]["recall"] * 100 for n in noms]
fpr = [R["scenarios"][n]["fpr"] * 100 for n in noms]
b1 = ax.bar(x - 0.19, rec, 0.36, color=BLEU, label="Attaques détectées (%)")
b2 = ax.bar(x + 0.19, fpr, 0.36, color=ORANGE, label="Connexions normales bloquées (%)")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}", ha="center", fontsize=8)
ax.set_xticks(x, [n.replace(", ", ",\n").replace(" + ", "\n+ ") for n in noms], fontsize=8.5)
ax.set_ylim(0, 112)
ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2), frameon=False)
ax.set_title("Le pirate fait chuter la détection, les défenses la rétablissent", loc="left", fontweight="bold")
fig.savefig(C.DOSSIER_RESULTATS / "1_scenarios.png", dpi=130, bbox_inches="tight")

# Figure 2 : matrices de confusion
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
for ax, nom in zip(axes, ["Sans attaque", "Attaque, sans défense", "Attaque + les deux défenses"]):
    cm = confusion_matrix(y_vrai, scenarios[nom])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1000)
    for a in range(2):
        for b in range(2):
            ax.text(b, a, cm[a, b], ha="center", va="center", fontweight="bold",
                    color="white" if cm[a, b] > 500 else "black")
    ax.set_xticks([0, 1], ["Normal", "Attaque"]); ax.set_yticks([0, 1], ["Normal", "Attaque"])
    ax.set(title=nom, xlabel="Prédit", ylabel="Réel")
fig.tight_layout()
fig.savefig(C.DOSSIER_RESULTATS / "2_matrices_confusion.png", dpi=130, bbox_inches="tight")

# Figure 3 : succès du pirate selon ε
fig, ax = plt.subplots(figsize=(8, 4))
for (nom, vals), coul in zip(courbe.items(), [ROUGE, VERT, BLEU]):
    ax.plot(liste_eps, np.array(vals) * 100, "-o", color=coul, lw=2, label=nom)
ax.set(xlabel="ε : modification maximale par variable", ylabel="Attaques qui passent (%)", ylim=(-3, 103))
ax.set_title("Plus le pirate peut modifier, plus il passe… sauf face au filtre", loc="left", fontweight="bold")
ax.legend(frameon=False)
ax.grid(alpha=0.3)
fig.savefig(C.DOSSIER_RESULTATS / "3_succes_selon_epsilon.png", dpi=130, bbox_inches="tight")

with open(C.DOSSIER_RESULTATS / "resultats.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2, default=float)
print("Terminé. Résultats dans results/")
