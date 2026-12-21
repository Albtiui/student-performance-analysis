from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Configuration générale de la page web
st.set_page_config(
    page_title="Alerte & Prédiction Scolaire",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def charger_artefacts():
    """Charge une seule fois les modèles sauvegardés depuis le disque."""
    racine = Path(__file__).resolve().parent
    chemin_modele = racine / "models" / "student_models.joblib"
    if not chemin_modele.exists():
        st.error("Fichier 'models/student_models.joblib' introuvable. Lancez d'abord 'python src/train_and_save.py'.")
        st.stop()
    return joblib.load(chemin_modele)


artefacts = charger_artefacts()

# En-tête de l'application
st.title("🎓 Système d'Aide à la Décision Pédagogique")
st.markdown(
    "Renseignez le profil et les résultats trimestriels d'un élève pour évaluer "
    "son **risque d'échec scolaire (`G3 < 10`)** et estimer sa **note finale**."
)
st.divider()

# --- BARRE LATÉRALE : CHOIX DU TRIMESTRE ET NOTES ---
st.sidebar.header("📅 Période d'évaluation")
horizon = st.sidebar.radio(
    "Moment de l'année scolaire :",
    ["Fin du Trimestre 1 (Jalon T1)", "Fin du Trimestre 2 (Jalon T2)"],
)

st.sidebar.header("📝 Notes de contrôle continu")
g1 = st.sidebar.slider("Note Trimestre 1 (G1 / 20)", min_value=0, max_value=20, value=11)

if "T2" in horizon:
    g2 = st.sidebar.slider("Note Trimestre 2 (G2 / 20)", min_value=0, max_value=20, value=11)
else:
    g2 = 0  # Non utilisé au jalon T1
    st.sidebar.info("La note G2 sera prise en compte au Trimestre 2.")

# --- ZONE PRINCIPALE : FACTEURS CLÉS IDENTIFIÉS PAR L'ANALYSE ---
st.subheader("1. Indicateurs scolaires et comportementaux clés")
col1, col2, col3 = st.columns(3)

with col1:
    absences = st.number_input("Nombre d'absences", min_value=0, max_value=75, value=2)
    failures = st.selectbox("Redoublements passés (failures)", options=[0, 1, 2, 3], index=0)
    studytime = st.selectbox(
        "Temps d'étude hebdomadaire",
        options=[1, 2, 3, 4],
        index=1,
        format_func=lambda x: {1: "1 (< 2h)", 2: "2 (2h à 5h)", 3: "3 (5h à 10h)", 4: "4 (> 10h)"}[x],
    )

with col2:
    medu = st.slider("Éducation de la mère (0 à 4)", 0, 4, 2)
    fedu = st.slider("Éducation du père (0 à 4)", 0, 4, 2)
    higher = st.selectbox("Souhaite faire des études supérieures ?", ["yes", "no"], index=0)

with col3:
    goout = st.slider("Fréquence des sorties (1 = très faible, 5 = très élevée)", 1, 5, 3)
    health = st.slider("État de santé général (1 = très mauvais, 5 = très bon)", 1, 5, 4)
    schoolsup = st.selectbox("Soutien scolaire extra-scolaire ?", ["no", "yes"], index=0)

# --- PARAMÈTRES SECONDAIRES REPLIABLES ---
with st.expander("⚙️ Afficher / modifier les paramètres secondaires du profil"):
    s1, s2, s3 = st.columns(3)
    with s1:
        age = st.number_input("Âge", min_value=15, max_value=22, value=17)
        sex = st.selectbox("Sexe", ["F", "M"], index=0)
        address = st.selectbox("Zone d'habitation (U = Urbain, R = Rural)", ["U", "R"], index=0)
        traveltime = st.selectbox("Temps de trajet (1 à 4)", [1, 2, 3, 4], index=0)
    with s2:
        dalc = st.slider("Alcool en semaine (1 à 5)", 1, 5, 1)
        walc = st.slider("Alcool le week-end (1 à 5)", 1, 5, 2)
        freetime = st.slider("Temps libre après l'école (1 à 5)", 1, 5, 3)
        famrel = st.slider("Qualité des relations familiales (1 à 5)", 1, 5, 4)
    with s3:
        famsup = st.selectbox("Soutien éducatif familial", ["yes", "no"], index=0)
        paid = st.selectbox("Cours particuliers payants", ["no", "yes"], index=0)
        internet = st.selectbox("Accès Internet à domicile", ["yes", "no"], index=0)
        romantic = st.selectbox("En couple", ["no", "yes"], index=0)

# --- CONSTRUCTION DU PROFIL COMPLET (34 VARIABLES ATTENDUES PAR LE PIPELINE) ---
donnees_eleve = {
    "school": "GP",
    "sex": sex,
    "age": age,
    "address": address,
    "famsize": "GT3",
    "Pstatus": "T",
    "Medu": medu,
    "Fedu": fedu,
    "Mjob": "other",
    "Fjob": "other",
    "reason": "course",
    "guardian": "mother",
    "traveltime": traveltime,
    "studytime": studytime,
    "failures": failures,
    "schoolsup": schoolsup,
    "famsup": famsup,
    "paid": paid,
    "activities": "yes",
    "nursery": "yes",
    "higher": higher,
    "internet": internet,
    "romantic": romantic,
    "famrel": famrel,
    "freetime": freetime,
    "goout": goout,
    "Dalc": dalc,
    "Walc": walc,
    "health": health,
    "G1": g1,
    "G2": g2,
    # Variables calculées (Feature Engineering identique à train_and_save.py)
    "parents_edu_mean": (medu + fedu) / 2,
    "alcohol_total": dalc + walc,
    "log_absences": np.log1p(absences),
}

df_eleve = pd.DataFrame([donnees_eleve])

st.divider()

# --- BOUTON DE PRÉDICTION ET AFFICHAGE DES RÉSULTATS ---
if st.button("🔍 Lancer l'analyse prédictive", type="primary", use_container_width=True):
    st.subheader("2. Diagnostic et Recommandations")

    if "T1" in horizon:
        modele_clf = artefacts["clf_t1"]
        vars_t1 = artefacts["features_t1"]

        proba_risque = modele_clf.predict_proba(df_eleve[vars_t1])[0][1]
        alerte = modele_clf.predict(df_eleve[vars_t1])[0]

        res1, res2 = st.columns(2)
        with res1:
            st.metric("Probabilité de difficulté (G3 < 10)", f"{proba_risque * 100:.1f} %")
            st.progress(float(proba_risque))
        with res2:
            if alerte == 1:
                st.error("⚠️ ALERTE PRÉCOCE (T1) : Élève à risque d'échec. Un accompagnement pédagogique est recommandé.")
            else:
                st.success("✅ TRAJECTOIRE FAVORABLE (T1) : L'élève est en bonne voie pour valider son année.")

    else:
        modele_clf = artefacts["clf_t2"]
        modele_reg = artefacts["reg_t2"]
        vars_t2 = artefacts["features_t2"]

        proba_risque = modele_clf.predict_proba(df_eleve[vars_t2])[0][1]
        alerte = modele_clf.predict(df_eleve[vars_t2])[0]
        note_estimee = float(np.clip(modele_reg.predict(df_eleve[vars_t2])[0], 0, 20))

        res1, res2, res3 = st.columns(3)
        with res1:
            st.metric("Note finale estimée (G3)", f"{note_estimee:.1f} / 20")
        with res2:
            st.metric("Probabilité de difficulté (G3 < 10)", f"{proba_risque * 100:.1f} %")
            st.progress(float(proba_risque))
        with res3:
            if alerte == 1:
                st.error("⚠️ ALERTE FINALE (T2) : Risque élevé d'échec ou d'abandon.")
            else:
                st.success("✅ VALIDATION PROBABLE (T2) : Profil en réussite.")