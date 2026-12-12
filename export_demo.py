"""Prépare les données de la démo HTML :  python export_demo.py   (~3 min, une seule fois)

Pour quelques vraies attaques du jeu de test, on calcule avec le vrai modèle :
  - le verdict de la connexion d'origine,
  - l'attaque du pirate contre chaque combinaison de défenses (courbe, changements),
  - le verdict de chaque connexion déguisée face à chaque combinaison de défenses.
Tout est écrit dans web/donnees_demo.js, que la page web/index.html lit directement.
"""
import json

import numpy as np

from src import config as C
from src.attaque import Pirate
from src.defense import FiltreVoisins, entrainement_adverse, proba_protegee
from src.donnees import preparer
from src.modele import entrainer, proba_attaque

TYPES = ["neptune", "satan", "ipsweep", "portsweep", "smurf", "nmap"]
PAR_TYPE = 4
CONFIGS = {"aucune": (False, False), "filtre": (True, False), "durci": (False, True), "les_deux": (True, True)}

print("Entraînement du modèle et des défenses…")
D = preparer()
rf = entrainer(D["X_train"], D["y_train"])
filtre = FiltreVoisins().apprendre(D["X_train"], D["y_train"])
pirate = Pirate(D["enc"])
rf_durci = entrainement_adverse(rf, D["X_train"], D["y_train"], pirate)
for m in (rf, rf_durci):
    m.set_params(n_jobs=1)
filtre.voisins.set_params(n_jobs=1)


def verdict(x, avec_filtre, avec_durci):
    modele = rf_durci if avec_durci else rf
    p = float(proba_attaque(modele, x)[0])
    decision = np.array([int(p >= 0.5)])
    if avec_filtre and filtre.bloque(x, decision)[0]:
        issue = "bloquee_filtre"
    else:
        issue = "detectee" if decision[0] == 1 else "passee"
    return {"proba": round(p, 3), "voisins": round(float(filtre.part_attaques_voisins(x)[0]), 2), "issue": issue}


def tous_les_verdicts(x):
    return {nom: verdict(x, f, d) for nom, (f, d) in CONFIGS.items()}


def attaque(x0, avec_filtre, avec_durci, graine):
    modele = rf_durci if avec_durci else rf
    f = (lambda X: proba_protegee(modele, filtre, X)) if avec_filtre else (lambda X: proba_attaque(modele, X))
    historique = []

    def interroger(X):
        p = f(X)
        historique.append(float(p[0]))
        return p

    x, req = pirate.attaquer(interroger, x0, C.NB_REQUETES, graine)
    courbe = list(np.round(np.minimum.accumulate(historique), 3))
    avant, apres = D["enc"].en_vraies_valeurs(x0)[0], D["enc"].en_vraies_valeurs(x)[0]
    changements = [[n, round(float(a), 2), round(float(b), 2), n in C.TAUX]
                   for n, a, b in zip(C.NOMBRES, avant, apres) if abs(a - b) > 1e-6]
    return {"requetes": int(req[0]), "courbe": courbe, "changements": changements, "verdicts": tous_les_verdicts(x)}


rng = np.random.default_rng(C.GRAINE)
detectees = np.where((D["y_test"] == 1) & (rf.predict(D["X_test"]) == 1))[0]
labels = D["test"]["label"].values
demo = {}
for t in TYPES:
    print(f"  {t}…")
    candidats = rng.permutation(detectees[labels[detectees] == t])
    connexions = []
    for i in candidats[:PAR_TYPE * 3]:
        x0 = D["X_test"][i:i + 1]
        base = attaque(x0, False, False, int(i))
        if base["verdicts"]["aucune"]["issue"] != "passee" and len(candidats) > PAR_TYPE:
            continue                                  # on garde les exemples où le pirate réussit
        ligne = D["test"].iloc[i]
        connexions.append({
            "label": t, "protocole": ligne["protocol_type"], "service": ligne["service"], "flag": ligne["flag"],
            "octets": int(ligne["src_bytes"]), "count": int(ligne["count"]),
            "origine": tous_les_verdicts(x0),
            "attaques": {"aucune": base, **{nom: attaque(x0, f, d, int(i) + 100)
                                            for nom, (f, d) in CONFIGS.items() if nom != "aucune"}},
        })
        if len(connexions) == PAR_TYPE:
            break
    demo[t] = {"nb_total": int((labels[detectees] == t).sum()), "connexions": connexions}

resultats = json.loads((C.DOSSIER_RESULTATS / "resultats.json").read_text(encoding="utf-8"))
contenu = "// Généré par export_demo.py à partir du vrai modèle. Ne pas modifier à la main.\n"
contenu += "const DEMO = " + json.dumps(demo, ensure_ascii=False) + ";\n"
contenu += "const RESULTATS = " + json.dumps(resultats, ensure_ascii=False, default=float) + ";\n"
(C.RACINE / "web" / "donnees_demo.js").write_text(contenu, encoding="utf-8")
print("Terminé : web/donnees_demo.js")
