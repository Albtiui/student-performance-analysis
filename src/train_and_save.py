from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression


def charger_et_preparer_donnees(chemin_csv: Path) -> pd.DataFrame:
    """Charge le fichier CSV et applique le feature engineering validé."""
    df = pd.read_csv(chemin_csv, sep=";")
    if df.shape[1] == 1:
        df = pd.read_csv(chemin_csv, sep=",")

    # Variables dérivées de l'EDA (Notebooks 01 à 03)
    df["parents_edu_mean"] = (df["Medu"] + df["Fedu"]) / 2
    df["alcohol_total"] = df["Dalc"] + df["Walc"]
    df["log_absences"] = np.log1p(df["absences"])
    df["at_risk"] = (df["G3"] < 10).astype(int)

    return df


def construire_preprocesseur(liste_variables: list, dataframe: pd.DataFrame) -> ColumnTransformer:
    """Construit le pipeline de normalisation numérique et d'encodage catégoriel."""
    num_cols = dataframe[liste_variables].select_dtypes(include=["number"]).columns.tolist()
    cat_cols = dataframe[liste_variables].select_dtypes(exclude=["number"]).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), num_cols),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_cols),
        ]
    )


def entrainer_et_sauvegarder():
    """Entraîne les modèles finaux et les exporte dans le dossier models/."""
    # 1. Définition automatique des chemins à partir de l'emplacement de ce script
    racine_projet = Path(__file__).resolve().parents[1]
    chemin_csv = racine_projet / "data" / "raw" / "student-mat.csv"
    dossier_modeles = racine_projet / "models"
    dossier_modeles.mkdir(parents=True, exist_ok=True)

    print(f"Chargement des données depuis : {chemin_csv}")
    df = charger_et_preparer_donnees(chemin_csv)

    # 2. Définition des listes de variables par horizon temporel
    cols_exclues = ["at_risk", "G3", "absences"]
    features_t2 = [col for col in df.columns if col not in cols_exclues]
    features_t1 = [col for col in features_t2 if col != "G2"]

    # 3. Modèle 1 : Régression de la note finale G3 (Jalon T2 - Random Forest)
    pipe_reg_t2 = Pipeline([
        ("prep", construire_preprocesseur(features_t2, df)),
        ("model", RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)),
    ])
    pipe_reg_t2.fit(df[features_t2], df["G3"])

    # 4. Modèle 2 : Classification du risque dès le Trimestre 1 (Jalon T1 - Logistic Regression)
    pipe_clf_t1 = Pipeline([
        ("prep", construire_preprocesseur(features_t1, df)),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipe_clf_t1.fit(df[features_t1], df["at_risk"])

    # 5. Modèle 3 : Classification du risque au Trimestre 2 (Jalon T2 - Logistic Regression)
    pipe_clf_t2 = Pipeline([
        ("prep", construire_preprocesseur(features_t2, df)),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipe_clf_t2.fit(df[features_t2], df["at_risk"])

    # 6. Sauvegarde des pipelines et métadonnées dans un fichier unique
    artefacts = {
        "reg_t2": pipe_reg_t2,
        "clf_t1": pipe_clf_t1,
        "clf_t2": pipe_clf_t2,
        "features_t1": features_t1,
        "features_t2": features_t2,
    }

    fichier_sortie = dossier_modeles / "student_models.joblib"
    joblib.dump(artefacts, fichier_sortie)
    print(f"Entraînement terminé ! Modèles sauvegardés dans : {fichier_sortie}")


if __name__ == "__main__":
    entrainer_et_sauvegarder()