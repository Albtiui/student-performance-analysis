# 📊 Analyse Exploratoire des Performances Scolaires (Student Performance)

Ce projet présente une analyse exploratoire approfondie (**EDA**) des facteurs démographiques, sociaux et scolaires influençant la réussite académique des étudiants en mathématiques, réalisée à partir du jeu de données *Student Performance* (`student-mat.csv`).

---

## 📁 Structure du Projet

```text
├── data/
│   └── raw/
│       └── student-mat.csv                  # Jeu de données brut (395 étudiants, 33 variables)
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb   # Notebook principal d'exploration et tests statistiques
├── visualizations/
│   ├── 01_distribution_g3.png               # Histogramme & KDE de la note finale (G3)
│   ├── 02_impact_echec_etude.png            # Boxplots : G3 selon les échecs passés et le temps d'étude
│   ├── 03_matrice_correlation.png           # Heatmap des corrélations (variables numériques)
│   └── 04_relations_g2_absences.png         # Régression G2 vs G3 et impact des tranches d'absences
└── README.md                                # Documentation et synthèse des résultats
```

---

## 🎯 Objectifs de l'Analyse

1. **Auditer la qualité des données** : Vérifier l'intégrité du dataset (valeurs manquantes, doublons, types de variables et cohérence des bornes).
2. **Détecter les cas atypiques** : Identifier les profils extrêmes (notes nulles en fin d'année, absentéisme élevé) et comprendre leur origine métier.
3. **Mesurer les facteurs d'influence** : Quantifier l'impact des notes intermédiaires (`G1`, `G2`), du passé scolaire (`failures`), de l'investissement personnel (`studytime`) et de l'assiduité (`absences`) sur la note finale (`G3`).
4. **Valider statistiquement les écarts** : Confirmer la significativité des différences observées à l'aide de tests non paramétriques.

---

## 🔍 Méthodologie & Résultats Clés

### 1. Audit et Qualité des Données
* **Dimensions** : `395` observations et `33` variables (`16` numériques et `17` catégorielles).
* **Intégrité** : **0 valeur manquante** et **0 doublon** détecté.
* **Note finale (`G3`, barème sur 20)** :
  * **Moyenne** : `10.42` | **Écart-type** : `4.58`
  * **Médiane** : `11.00` | **Écart interquartile (IQR)** : `6.00` ($Q_1 = 8.00$, $Q_3 = 14.00$)

### 2. Détection des Cas Atypiques (Outliers)
* **Notes finales nulles (`G3 = 0`)** : `38` étudiants (`9,6 %` de l'échantillon) obtiennent une note finale de `0` alors que leurs notes intermédiaires (`G1`, `G2`) sont non nulles et qu'ils totalisent `0` absence enregistrée. Ce profil correspond typiquement à des abandons ou des absences non justifiées à l'examen final.
* **Absentéisme extrême** : `5` étudiants dépassent le seuil de `30` absences (jusqu'à un maximum de `75` absences), créant une forte asymétrie à droite sur la variable `absences`.

### 3. Facteurs Prédictifs et Corrélations
Les corrélations de **Pearson** ($r$) et de **Spearman** ($\rho$) avec la note finale `G3` mettent en évidence trois leviers principaux :

| Variable | Description | Corrélation Pearson ($r$) | Corrélation Spearman ($\rho$) | Interprétation |
| :--- | :--- | :---: | :---: | :--- |
| **`G2`** | Note du 2ᵉ trimestre | `+0.905` | `+0.957` | Prédicteur linéaire et monotone dominant |
| **`G1`** | Note du 1ᵉʳ trimestre | `+0.801` | `+0.878` | Très forte inertie de la performance initiale |
| **`failures`** | Nombre d'échecs passés | `-0.360` | `-0.361` | Impact négatif majeur sur la réussite |
| **`Medu`** | Niveau d'éducation de la mère | `+0.217` | `+0.225` | Influence socio-familiale positive modérée |
| **`studytime`** | Temps d'étude hebdomadaire | `+0.098` | `+0.105` | Effet positif léger mais progressif |

### 4. Validation Statistique & Effet de Seuil
* **Impact des redoublements (`failures`)** :
  * Étudiants sans échec passé (`0`) : moyenne `G3 = 11.25` (médiane `11.0`).
  * Étudiants avec 1 échec (`1`) : chute brutale à `7.27` (médiane `8.0`).
  * Étudiants avec 2 ou 3 échecs (`2`–`3`) : moyennes respectives de `6.24` et `5.69`.
  * **Test de permutation (10 000 tirages)** comparant les étudiants sans échec à ceux ayant au moins un échec : différence observée de **`+4.46` points** ($p < 0.0001$), confirmant un écart hautement significatif.
* **Paradoxe apparent des absences** :
  * La tranche `0 absence` affiche une moyenne de `8.44`, inférieure à la tranche `1-5 absences` (`11.65`). Ce phénomène s'explique directement par la concentration des **38 étudiants ayant `G3 = 0`** dans le groupe à `0 absence`. Au-delà de 5 absences, la performance décroît régulièrement (`10.22` pour `6-15 absences`, puis `9.29` au-delà de `15 absences`).

---

## 📈 Visualisations Générées

Toutes les figures sont exportées en haute définition (`300 dpi`) dans le dossier `visualizations/` :
1. **`01_distribution_g3.png`** : Distribution globale de `G3` mettant en évidence le pic à `0` et les repères de tendance centrale (moyenne et médiane).
2. **`02_impact_echec_etude.png`** : Comparaison par boîtes à moustaches de `G3` selon le nombre d'échecs passés et le temps d'étude hebdomadaire.
3. **`03_matrice_correlation.png`** : Matrice de corrélation triangulaire de l'ensemble des variables numériques.
4. **`04_relations_g2_absences.png`** : Droite de régression linéaire `G2` vs `G3` et évolution des notes moyennes par tranches d'absences.

---

## 🚀 Prérequis et Exécution

### Technologies utilisées
* **Langage** : Python 3.x
* **Manipulation & Statistiques** : `pandas`, `numpy`, `scipy`
* **Visualisation** : `matplotlib`, `seaborn`

### Lancer l'analyse
1. Cloner le dépôt et installer les dépendances :
   ```bash
   pip install pandas numpy matplotlib seaborn scipy jupyter
   ```
2. Ouvrir et exécuter le notebook :
   ```bash
   jupyter notebook notebooks/01_exploratory_data_analysis.ipynb
   ```

---

## 🧭 Prochaines Étapes (Roadmap)

* [ ] **Prétraitement (`02_preprocessing.ipynb`)** : Encodage des variables catégorielles (One-Hot / Ordinal Encoding) et création d'un scénario comparatif avec et sans les 38 cas `G3 = 0`.
* [ ] **Modélisation (`03_modeling.ipynb`)** : Entraînement et comparaison de modèles de régression (Ridge, Random Forest, Gradient Boosting) avec et sans les notes intermédiaires (`G1`, `G2`) afin d'évaluer la capacité de prédiction précoce dès le début d'année.