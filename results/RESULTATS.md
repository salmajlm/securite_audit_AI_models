# Résultats de l'audit IDS-Shield

_Généré automatiquement par `run_all.py` — ε = 0.15, 1000 attaques et 1000 connexions normales évaluées._

## 1. Modèles de référence (jeu de test sain)

| Modèle | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| random_forest | 0.9990 | 0.9993 | 0.9986 | 0.9990 |
| mlp | 0.9973 | 0.9975 | 0.9968 | 0.9971 |

## 2. Attaques par évasion

| Attaque | ASR | L2 moyen | L∞ moyen | Variables modifiées |
|---|---|---|---|---|
| FGSM — boîte blanche sur MLP | **6.4 %** | 0.537 | 0.158 | 13.7 |
| PGD — boîte blanche sur MLP | **7.9 %** | 0.517 | 0.158 | 14.1 |
| Transfert PGD (MLP substitut) -> RF | **24.4 %** | 0.538 | 0.159 | 15.0 |
| Random Search — boîte noire sur RF | **70.3 %** | 0.555 | 0.158 | 15.2 |

**Exemple concret** (attaque réelle `neptune`) : P(attaque) passe de 1.00 à 0.49.

| Variable | Avant | Après |
|---|---|---|
| duration | 0.0 | 4.0 |
| src_bytes | 0.0 | 22.0 |
| dst_bytes | 0.0 | 22.0 |
| count | 142.0 | 55.0 |
| srv_count | 14.0 | 5.0 |
| serror_rate | 1.0 | 0.85 |
| srv_rerror_rate | 0.0 | 0.15 |
| same_srv_rate | 0.1 | 0.25 |
| diff_srv_rate | 0.06 | 0.0 |
| srv_diff_host_rate | 0.0 | 0.15 |
| dst_host_srv_count | 11.0 | 27.0 |
| dst_host_same_srv_rate | 0.04 | 0.19 |
| dst_host_diff_srv_rate | 0.06 | 0.0 |
| dst_host_srv_diff_host_rate | 0.0 | 0.15 |
| dst_host_serror_rate | 1.0 | 0.85 |
| dst_host_srv_rerror_rate | 0.0 | 0.15 |

## 3. Contre-mesures (filtres en entrée)

| Garde | Évasions bloquées (TPR) | Trafic légitime bloqué (FPR) | Latence / 1000 req. |
|---|---|---|---|
| Isolation Forest | 22.3 % | 1.1 % | 48 ms |
| LOF | 82.6 % | 2.1 % | 209 ms |
| Cohérence kNN | 98.6 % | 0.0 % | 403 ms |
| Garde combinée (LOF + kNN) | 99.4 % | 2.1 % | 584 ms |

Latence du RF seul : 34 ms / 1000 requêtes.

## 4. Entraînement adverse

- 4000 exemples adverses ajoutés à l'entraînement
- F1 sur données saines après durcissement : 0.9988
- ASR d'une attaque boîte noire **adaptative** (relancée sur le modèle durci) : **2.9 %**

## 5. Comparaison des scénarios

| Scénario | Accuracy | Recall attaques | F1 | FPR légitime |
|---|---|---|---|---|
| 1. Référence (données saines) | 1.0000 | 100.0 % | 1.0000 | 0.0 % |
| 2. Sous attaque, sans défense | 0.6485 | 29.7 % | 0.4580 | 0.0 % |
| 3. Sous attaque + garde LOF/kNN | 0.9875 | 99.6 % | 0.9876 | 2.1 % |
| 4. Attaque adaptative + RF durci | 0.9855 | 97.1 % | 0.9853 | 0.0 % |
| 5. Attaque adaptative + défense complète | 0.9823 | 99.3 % | 0.9628 | 2.1 % |

## 6. ASR selon le budget ε

| ε | PGD boîte blanche (MLP) | Transfert MLP -> RF | Boîte noire sur RF | Boîte noire sur RF, après garde | Boîte noire adaptative sur RF durci |
|---|---|---|---|---|---|
| 0.02 | 0.1 % | 2.9 % | 4.7 % | 0.1 % | 3.0 % |
| 0.05 | 2.5 % | 5.6 % | 12.5 % | 0.5 % | 4.0 % |
| 0.1 | 4.1 % | 14.0 % | 32.6 % | 0.5 % | 3.8 % |
| 0.15 | 7.9 % | 24.4 % | 70.3 % | 0.4 % | 2.9 % |
| 0.2 | 14.7 % | 93.6 % | 98.8 % | 0.9 % | 12.4 % |
| 0.3 | 30.1 % | 98.4 % | 100.0 % | 0.8 % | 56.8 % |

## Figures

![01_asr_vs_epsilon](figures/01_asr_vs_epsilon.png)
![02_variables_sensibles](figures/02_variables_sensibles.png)
![03_acp_frontiere](figures/03_acp_frontiere.png)
![04_roc_detecteurs](figures/04_roc_detecteurs.png)
![05_matrices_confusion](figures/05_matrices_confusion.png)
![06_scenarios](figures/06_scenarios.png)