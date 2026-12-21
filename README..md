# 📊 Analyse et Prédiction des Performances Scolaires (Student Performance)

Ce projet présente une étude complète de Data Science — de l'analyse exploratoire (**EDA**) à la modélisation prédictive (**Machine Learning**) — portant sur les facteurs démographiques, sociaux et scolaires influençant la réussite académique des étudiants en mathématiques, réalisée à partir du jeu de données *Student Performance* (`student-mat.csv`).

## 📁 Structure du Projet

```text
├── data/
│   └── raw/
│       └── student-mat.csv                           # Jeu de données brut (395 étudiants, 33 variables)
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb            # Exploration, tests statistiques et détection d'anomalies
│   └── 02_preprocessing_modeling.ipynb               # Feature engineering, benchmark ML et interprétabilité
├── visualizations/
│   ├── 01_distribution_g3.png                        # Histogramme & KDE de la note finale (G3)
│   ├── 02_impact_echec_etude.png                     # Boxplots : G3 selon les échecs passés et le temps d'étude
│   ├── 03_matrice_correlation.png                    # Heatmap des corrélations (variables numériques)
│   ├── 04_relations_g2_absences.png                  # Régression G2 vs G3 et impact des tranches d'absences
│   └── 05_model_interpretability_diagnostics.png     # Importance des variables (précoce) & Prédictions vs Réalité
└── README.md                                         # Documentation et synthèse complète du projet
```

## 🎯 Objectifs du Projet

1. **Auditer et explorer les données (`01_exploratory_data_analysis.ipynb`)** : Vérifier l'intégrité du dataset, identifier les profils atypiques (`G3 = 0`, absentéisme extrême) et valider statistiquement les facteurs d'influence.
2. **Construire un pipeline de modélisation sans fuite de données (`02_preprocessing_modeling.ipynb`)** : Comparer deux scénarios opérationnels — le **suivi en cours d'année** (avec `G1` et `G2`) et la **détection précoce** (sans notes intermédiaires) — tout en mesurant l'impact des abandons en fin d'année.

---

## 🔍 Partie 1 : Analyse Exploratoire & Validation Statistique

### 1. Audit et Qualité des Données
* **Dimensions** : `395` observations et `33` variables (`16` numériques et `17` catégorielles).
* **Intégrité** : **0 valeur manquante** et **0 doublon** détecté.
* **Note finale (`G3`, barème sur 20)** :
  * **Moyenne** : `10.42` | **Écart-type** : `4.58`
  * **Médiane** : `11.00` | **Écart interquartile (IQR)** : `6.00` ($Q_1 = 8.00$, $Q_3 = 14.00$)

### 2. Cas Atypiques et Tests Statistiques
* **Notes finales nulles (`G3 = 0`)** : `38` étudiants (`9,6 %` de l'échantillon) obtiennent une note finale de `0` alors que leurs notes intermédiaires (`G1`, `G2`) sont non nulles et qu'ils totalisent `0` absence enregistrée (profil d'abandon ou d'absence non justifiée à l'examen final).
* **Absentéisme extrême** : `5` étudiants dépassent `30` absences (jusqu'à `75` absences), créant une forte asymétrie à droite sur la variable `absences`.
* **Corrélations clés avec `G3`** :
  * `G2` (2ᵉ trimestre) : Pearson $r = +0.905$ | Spearman $\rho = +0.957$
  * `G1` (1ᵉʳ trimestre) : Pearson $r = +0.801$ | Spearman $\rho = +0.878$
  * `failures` (échecs passés) : Pearson $r = -0.360$ | Spearman $\rho = -0.361$
* **Impact significatif des redoublements** : La moyenne chute de `11.25` (0 échec) à `7.27` dès 1 échec passé. Un **test de permutation (10 000 tirages)** confirme un écart de **`+4.46` points** ($p < 0.0001$) entre les étudiants sans échec et ceux ayant au moins un échec.

---

## 🤖 Partie 2 : Prétraitement et Modélisation Machine Learning

### 1. Feature Engineering et Prétraitement
* **Partitionnement** : Séparation `80 %` entraînement (`316` élèves) / `20 %` test (`79` élèves) avant toute transformation.
* **Nouvelles variables créées** :
  * `log_absences` ($\ln(1 + \text{absences})$) pour atténuer l'asymétrie des valeurs extrêmes d'absentéisme.
  * `parents_edu_mean` (moyenne de `Medu` et `Fedu`) pour synthétiser le capital éducatif familial.
  * `alcohol_total` (somme de `Dalc` et `Walc`).
* **Pipeline `ColumnTransformer`** : Mise à l'échelle robuste (`RobustScaler`) sur les variables numériques et encodage `OneHotEncoder(drop="if_binary")` sur les variables catégorielles (`47` variables encodées avec `G1`/`G2`, `45` sans).

### 2. Benchmark par Validation Croisée (5-Fold CV)

| Scénario | Modèle | MAE (CV) | RMSE (CV) | $R^2$ (CV) |
| :--- | :--- | :---: | :---: | :---: |
| **Scénario A : Avec `G1` & `G2`** | Baseline (Médiane) | `3.340` | `4.593` | `-0.052` |
| **Scénario A : Avec `G1` & `G2`** | Ridge Regression | `1.284` | `1.825` | `0.834` |
| **Scénario A : Avec `G1` & `G2`** | **Random Forest** | **`0.943`** | **`1.505`** | **`0.888`** |
| **Scénario A : Avec `G1` & `G2`** | Gradient Boosting | `1.023` | `1.568` | `0.878` |
| **Scénario B : Sans `G1` & `G2` (Précoce)** | Baseline (Médiane) | `3.340` | `4.593` | `-0.052` |
| **Scénario B : Sans `G1` & `G2` (Précoce)** | Ridge Regression | `3.329` | `4.290` | `0.061` |
| **Scénario B : Sans `G1` & `G2` (Précoce)** | **Random Forest** | **`2.984`** | **`3.988`** | **`0.190`** |
| **Scénario B : Sans `G1` & `G2` (Précoce)** | Gradient Boosting | `3.151` | `4.079` | `0.155` |

### 3. Enseignements et Interprétabilité
* **Performance en cours d'année (`Scénario A`)** : **Random Forest** atteint un $R^2$ de **`0.888`** et une erreur moyenne absolue inférieure à **1 point sur 20** (`MAE = 0.943`). Le diagnostic sur le jeu de test confirme un alignement très précis pour les élèves actifs (`G3 > 0`), tandis que les erreurs résiduelles proviennent essentiellement de quelques élèves ayant obtenu `G3 = 0` malgré des notes intermédiaires comprises entre `6.3` et `7.3`.
* **Leviers de détection précoce (`Scénario B`)** : Avant même les premiers contrôles, deux facteurs concentrent plus de **36 %** de l'importance prédictive du modèle : l'absentéisme (`log_absences`, `~20.3 %`) et les redoublements passés (`failures`, `~16.3 %`), suivis de l'état de santé (`health`), des sorties (`goout`), de l'âge (`age`), du temps d'étude (`studytime`) et du niveau d'éducation des parents (`parents_edu_mean`).
* **Recommandation opérationnelle** : Déployer une approche séquentielle combinant un repérage précoce des élèves à risque (basé sur l'assiduité et le passif scolaire) dès le début d'année, relayé par le modèle de régression complet dès la disponibilité des notes `G1` et `G2`.

---

## 📈 Visualisations Générées

Toutes les figures sont exportées en haute définition (`300 dpi`) dans le dossier `visualizations/` :

1. **`01_distribution_g3.png`** : Distribution globale de `G3` mettant en évidence le pic à `0` et les repères de tendance centrale.
2. **`02_impact_echec_etude.png`** : Boîtes à moustaches de `G3` selon le nombre d'échecs passés et le temps d'étude hebdomadaire.
3. **`03_matrice_correlation.png`** : Matrice de corrélation triangulaire de l'ensemble des variables numériques.
4. **`04_relations_g2_absences.png`** : Droite de régression linéaire `G2` vs `G3` et évolution des notes moyennes par tranches d'absences.
5. **`05_model_interpretability_diagnostics.png`** : Top 10 des facteurs prédictifs en scénario précoce et graphique *Prédictions vs Réalité* sur le jeu de test mettant en évidence les cas `G3 = 0`.

---

## 🚀 Prérequis et Exécution

### Technologies utilisées
* **Langage** : Python 3.x
* **Manipulation & Statistiques** : `pandas`, `numpy`, `scipy`
* **Machine Learning** : `scikit-learn`
* **Visualisation** : `matplotlib`, `seaborn`

### Lancer les notebooks
1. Installer les dépendances :
   ```bash
   pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter
   ```
2. Exécuter successivement les deux notebooks dans `notebooks/` :
   ```bash
   jupyter notebook notebooks/
   ```