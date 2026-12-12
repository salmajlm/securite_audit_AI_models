# IDS-Shield 🛡️ — Attaques par évasion et contre-mesures sur un IDS par Machine Learning

> Module **Sécurité des modèles d'IA : Attaques et Contre-mesures** — ENSA Kénitra
> Audit de sécurité d'un système de détection d'intrusions (IDS) entraîné sur données tabulaires (NSL-KDD) :
> on le **contourne** (pentest IA), puis on le **protège** (IPS devant le modèle).

## Résultats clés (ε = 0,15, 1 000 attaques réelles du jeu de test)

| Scénario | Attaques détectées | Trafic légitime bloqué |
|---|---|---|
| Référence (données saines) | **100 %** | 0 % |
| Sous attaque boîte noire, sans défense | **29,7 %** | 0 % |
| Sous attaque + garde LOF / cohérence kNN | **99,6 %** | 2,1 % |
| Attaque adaptative + Random Forest durci (entraînement adverse) | **97,1 %** | 0 % |
| Attaque adaptative contre la défense complète | **99,3 %** | 2,1 % |

- Le Random Forest (F1 = 0,999 sur données saines) est contourné dans **70 %** des cas par un attaquant qui ne fait qu'**interroger le modèle**, en modifiant uniquement le volume et le rythme de son trafic.
- Le **contrôle de cohérence kNN** bloque **98,6 %** des évasions sans aucun faux positif mesuré.
- L'entraînement adverse fait tomber l'attaque adaptative de 70 % à **2,9 %** sans perte de performance sur données saines, mais seulement jusqu'au budget ε utilisé à l'entraînement (57 % de succès à ε = 0,30) : d'où une **défense en profondeur**.

Détails complets : [`results/RESULTATS.md`](results/RESULTATS.md) (généré automatiquement).

![ASR vs epsilon](results/figures/01_asr_vs_epsilon.png)

## Démarche

| Phase | Ce qui est fait | Fichier |
|---|---|---|
| 1. Baseline | NSL-KDD (125 973 connexions), dédoublonnage, `log1p` + MinMax + One-Hot **réversibles**, split stratifié 70/10/20, Random Forest + MLP | `src/data.py`, `src/models.py` |
| 2. Offensif | Modèle de menace réaliste, FGSM et PGD (boîte blanche, gradients du MLP calculés à la main), attaque par **transfert** (MLP substitut → RF), **Random Search** boîte noire par requêtes | `src/attacks.py` |
| 3. Défensif | Garde niveau 1 : LOF / Isolation Forest calibrés à 2 % de FPR ; garde niveau 2 : cohérence kNN ; entraînement adverse du RF | `src/defenses.py` |
| 4. Évaluation | Accuracy, Precision, Recall, F1, matrices de confusion, ASR, normes L2/L∞, TPR/FPR des gardes, latence, courbes ASR(ε) | `src/evaluation.py`, `run_all.py` |

### Modèle de menace
- **Objectif** : faire classer une attaque comme trafic normal.
- **Connaissance** : boîte blanche (gradients du MLP), boîte grise (substitut + transfert), boîte noire (probabilités du RF uniquement).
- **Contraintes de réalisme** (risque n° 1 du cahier des charges) :
  - seules **22 variables contrôlables** bougent (durée, octets, compteurs et taux liés au rythme des connexions) ; protocole, service, flag TCP, variables binaires et charge utile sont figés ;
  - `src_bytes` et `duration` ne peuvent **qu'augmenter** (on ajoute du bourrage, on ne retire pas la charge utile) ;
  - budget ‖δ‖∞ ≤ ε, puis **projection physique** : compteurs entiers et positifs, taux arrondis au centième dans [0, 1], bornes observées.

### Pourquoi le contrôle de cohérence kNN fonctionne
Un exemple adverse franchit la frontière **du modèle** sans changer de voisinage **dans les données** : ses plus proches voisins d'entraînement restent des attaques. Quand le RF dit « normal » alors que ses voisins disent « attaque », l'entrée est bloquée.

## Installation et exécution

Python 3.10+ ; CPU uniquement.

```bash
pip install -r requirements.txt

python run_all.py --quick   # test rapide (~1,5 min)
python run_all.py           # audit complet (~4 min) -> results/
python demo.py              # démo de soutenance : contournement puis blocage (~30 s)
jupyter notebook notebooks/audit_ids_shield.ipynb   # version pas à pas commentée
```

**Google Colab** : importer le zip, puis `!unzip -q ids-shield.zip && %cd ids-shield && pip install -r requirements.txt`, puis `!python run_all.py`.

`demo.py --index 3` montre un autre échantillon ; `demo.py --eps 0.2` augmente le budget de l'attaquant.

## Structure

```
ids-shield/
├── data/                  KDDTrain+.txt, KDDTest+.txt (NSL-KDD)
├── src/
│   ├── config.py          chemins, schéma, variables contrôlables, hyperparamètres
│   ├── data.py            chargement, nettoyage, prétraitement réversible, projection réaliste
│   ├── models.py          Random Forest, MLP, gradient d'entrée du MLP (rétropropagation numpy)
│   ├── attacks.py         ThreatModel, FGSM, PGD, Random Search boîte noire, métriques ASR
│   ├── defenses.py        AnomalyGuard (LOF/IF), ConsistencyGuard (kNN), DefendedIDS, entraînement adverse
│   └── evaluation.py      métriques et figures
├── notebooks/audit_ids_shield.ipynb   notebook exécuté, pas à pas
├── results/               RESULTATS.md, metrics.json, exemple_evasion.csv, figures/
├── run_all.py             pipeline complet
├── demo.py                démonstration en direct
└── requirements.txt
```

## Limites
- Défense évaluée contre un attaquant **boîte noire** qui voit la décision finale (garde incluse). Un attaquant boîte blanche qui optimiserait aussi contre le LOF et le vote kNN n'est pas étudié.
- Les contraintes réseau sont approximées : les taux de fenêtre temporelle sont perturbés indépendamment des compteurs, alors qu'ils sont liés en réalité.
- NSL-KDD date de 2009 ; les résultats devraient être confirmés sur un jeu récent (CIC-IDS2017, UNSW-NB15).
- Le contrôle kNN ajoute ≈ 0,4 ms par requête (recherche exacte) ; en production, un index approximatif (FAISS, HNSW) serait nécessaire.

## Recommandations de sécurisation
1. **Valider les entrées** avant le modèle : bornes physiques, types, cohérence entre variables.
2. Placer une **garde de cohérence** (kNN) et un **détecteur d'anomalies** devant le classifieur.
3. **Ne pas exposer les probabilités** : renvoyer une décision binaire et limiter le débit de requêtes, ce qui rend l'attaque boîte noire plus coûteuse.
4. **Journaliser** les requêtes bloquées et les séries de requêtes proches d'un même client (signature d'une recherche adverse).
5. **Réentraîner** régulièrement avec des exemples adverses et **surveiller la dérive** des distributions.

## Source des données
NSL-KDD, Canadian Institute for Cybersecurity (University of New Brunswick) : https://www.unb.ca/cic/datasets/nsl.html
