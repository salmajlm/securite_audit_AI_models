# IDS-Shield — Tromper un détecteur d'intrusions, puis le protéger

Module **Sécurité des modèles d'IA : Attaques et Contre-mesures** — ENSA Kénitra

Un détecteur d'intrusions (Random Forest) reconnaît les attaques réseau à 99,9 %.
Un pirate modifie légèrement son trafic et le fait passer pour normal dans 93,5 % des cas.
Deux défenses simples ramènent la détection à 97-99 %, sans bloquer de trafic normal.

![Interface IDS-Shield](docs/interface.png)

## Le projet en 4 étapes

| Étape | Fichier | Ce qu'on fait |
|---|---|---|
| 1. Données | `src/donnees.py` | On charge NSL-KDD (125 973 connexions réseau), on enlève les doublons, on transforme tout en nombres entre 0 et 1 |
| 2. Modèle | `src/modele.py` | On entraîne un Random Forest : il détecte 99,9 % des attaques (F1 = 0,999) |
| 3. Attaque | `src/attaque.py` | Le pirate modifie son trafic au hasard, garde ce qui fait baisser la probabilité d'attaque, et recommence |
| 4. Défenses | `src/defense.py` | Filtre des voisins + entraînement adverse |

`main.py` enchaîne les 4 étapes et produit les résultats. `app.py` est l'interface de démonstration.

## L'attaque

Le pirate est en **boîte noire** : il ne voit pas l'intérieur du modèle, il peut seulement lui envoyer une connexion et lire la probabilité d'attaque. Il a 300 essais.

Il respecte des règles pour que son trafic reste réaliste :
- il ne modifie que **22 variables** qu'il contrôle vraiment (durée, octets, rythme de ses connexions), jamais le protocole, le service ni le contenu de l'attaque ;
- chaque variable bouge d'au plus **ε = 0,15** (sur une échelle de 0 à 1) ;
- les compteurs restent des nombres entiers et les taux sont arrondis au centième.

## Les défenses

1. **Filtre des voisins.** Une attaque déguisée trompe le modèle, mais elle ressemble toujours à des attaques. Si le modèle dit « normal » alors que la majorité de ses 10 plus proches voisins dans les données d'entraînement sont des attaques, la connexion est bloquée.
2. **Entraînement adverse.** On déguise 3 000 attaques, on les ajoute aux données avec le label « attaque », et on réentraîne le modèle.

## Résultats (ε = 0,15, 1 000 attaques + 1 000 connexions normales)

| Scénario | Attaques détectées | Normales bloquées à tort |
|---|---|---|
| Sans attaque | 100 % | 0 % |
| Attaque, sans défense | **6,5 %** | 0 % |
| Attaque + filtre des voisins | **99,0 %** | 0 % |
| Attaque + modèle durci (le pirate relance son attaque) | **95,8 %** | 0 % |
| Attaque + les deux défenses (le pirate relance son attaque) | **96,9 %** | 0 % |

- Le modèle durci tient jusqu'à ε = 0,15 (4 % d'attaques qui passent), mais cède quand le pirate peut modifier davantage (97 % à ε = 0,30).
- Le filtre des voisins reste efficace même à ε = 0,30 (2,6 % d'attaques qui passent).
- Coût du filtre : 762 ms pour 1 000 connexions, contre 56 ms pour le modèle seul.

## Lancer le projet

Python 3.10+, pas besoin de GPU.

```bash
pip install -r requirements.txt
python main.py           # refait tous les calculs (~3 min) -> results/
streamlit run app.py     # interface de démonstration (premier chargement ~40 s)
```

## Structure

```
ids-shield/
├── data/                KDDTrain+.txt (NSL-KDD)
├── src/
│   ├── config.py        réglages : colonnes, 22 variables modifiables, ε
│   ├── donnees.py       étape 1
│   ├── modele.py        étape 2
│   ├── attaque.py       étape 3
│   └── defense.py       étape 4
├── main.py              lance tout, écrit results/
├── app.py               interface Streamlit
├── results/             resultats.json + 3 figures
└── requirements.txt
```

## Limites

- Le pirate ne connaît pas le fonctionnement interne du filtre. Un pirate qui le connaîtrait pourrait essayer de le contourner.
- NSL-KDD date de 2009 : il faudrait confirmer sur des données plus récentes.
- Le filtre compare chaque connexion à 100 000 autres : en production, il faudrait une recherche de voisins plus rapide.

## Recommandations

1. Vérifier les entrées avant le modèle (valeurs possibles, cohérence).
2. Ne pas renvoyer la probabilité au client, seulement « autorisé / bloqué » : le pirate a alors beaucoup plus de mal.
3. Limiter le nombre de requêtes par client et journaliser les connexions bloquées.
4. Réentraîner régulièrement le modèle avec des attaques déguisées.

## Source des données

NSL-KDD, Canadian Institute for Cybersecurity (University of New Brunswick) : https://www.unb.ca/cic/datasets/nsl.html
