import time

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Heart Stroke Prediction", page_icon="❤️", layout="centered")

# Load saved model, scaler, and expected columns
model = joblib.load("knn_heart_model.pkl")
scaler = joblib.load("heart_scaler.pkl")
expected_columns = joblib.load("heart_columns.pkl")

HEART = ('<svg viewBox="0 0 24 22" aria-hidden="true"><path fill="#22d3a6" d="M12 21.6'
         'C5.4 16.8 0 12.4 0 6.7 0 3 2.9 0 6.5 0 8.8 0 10.9 1.2 12 3.1 13.1 1.2 15.2 0 '
         '17.5 0 21.1 0 24 3 24 6.7c0 5.7-5.4 10.1-12 14.9z"/></svg>')

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap');
.stApp {background: url("data:image/svg+xml,%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%20width%3D%27300%27%20height%3D%27150%27%3E%3Cpath%20fill%3D%27none%27%20stroke%3D%27%232a4a58%27%20stroke-opacity%3D%27.45%27%20d%3D%27M0%2025H300M0%2075H300M0%20125H300M25%200V150M75%200V150M125%200V150M175%200V150M225%200V150M275%200V150%27/%3E%3Cpath%20fill%3D%27none%27%20stroke%3D%27%2322d3a6%27%20stroke-opacity%3D%27.3%27%20stroke-width%3D%272%27%20d%3D%27M0%2075H190L205%2060L218%2075H230L240%2030L255%20120L266%2075H300%27/%3E%3C/svg%3E"), #06141b; background-attachment: fixed;}
[data-testid="stHeader"] {background: transparent;}
h1, h2, h3, p, label {font-family: 'Sora', sans-serif;}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label {color: #ffffff;}
h1 {text-align: center;}
.sub {text-align: center;}
[class*="st-key-card"] {background: #0f232d; border: 1px solid #2a4a58; border-radius: 10px;
    box-shadow: 0 8px 24px rgba(16,33,63,.08);}
.stButton button {width: 100%; padding: .8rem; border: 0; border-radius: 40px; background: #22d3a6;}
.stButton button:hover {background: #4ee6bf;}
.stApp .stButton button p {color: #06141b; font-weight: 600;}
.loader {position: fixed; inset: 0; z-index: 999999; background: rgba(6,20,27,.97);
    display: flex; flex-direction: column; align-items: center; justify-content: center;}
.loader svg {width: 150px; animation: beat 1s ease-in-out infinite;}
.loader p {margin-top: 2rem; font-size: 1.1rem;}
@keyframes beat {0%, 40%, 100% {transform: scale(1);}
    15% {transform: scale(1.22);} 28% {transform: scale(1.08);}}
@media (prefers-reduced-motion: reduce) {.loader svg {animation: none;}}
.result {text-align: center; padding: 1.4rem; border-radius: 18px; margin-top: 1rem;
    font-size: 1.3rem; font-weight: 700; border: 2px solid; color: #ffffff;}
.high {border-color: #ff5a6e; background: #4a1620;}
.low {border-color: #22d3a6; background: #0d3a2e;}
</style>
""", unsafe_allow_html=True)

st.title("Heart Stroke Prediction")
st.markdown('<p class="sub">Provide the following details to check your heart stroke risk.</p>',
            unsafe_allow_html=True)

# Collect user input
with st.container(border=True, key="card_personal"):
    st.subheader("About you")
    col1, col2 = st.columns(2)
    age = col1.slider("Age", 18, 100, 40)
    sex = col2.selectbox("Sex", ["M", "F"],
                         format_func={"M": "Male", "F": "Female"}.get)

with st.container(border=True, key="card_vitals"):
    st.subheader("Vitals")
    col1, col2 = st.columns(2)
    resting_bp = col1.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
    cholesterol = col2.number_input("Cholesterol (mg/dL)", 100, 600, 200)
    max_hr = col1.slider("Max Heart Rate", 60, 220, 150)
    fasting_bs = col2.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1],
                                format_func={0: "No", 1: "Yes"}.get)

with st.container(border=True, key="card_tests"):
    st.subheader("Test results")
    col1, col2 = st.columns(2)
    chest_pain = col1.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"],
                                format_func={"ATA": "Atypical angina", "NAP": "Non-anginal pain",
                                             "TA": "Typical angina", "ASY": "No symptoms"}.get)
    resting_ecg = col2.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    exercise_angina = col1.selectbox("Exercise-Induced Angina", ["Y", "N"],
                                     format_func={"Y": "Yes", "N": "No"}.get)
    st_slope = col2.selectbox("ST Slope", ["Up", "Flat", "Down"])
    oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)

# When Predict is clicked
if st.button("Predict"):
    loader = st.empty()
    loader.markdown(f'<div class="loader" role="status">{HEART}<p>Analyzing your details…</p></div>',
                    unsafe_allow_html=True)
    time.sleep(2.5)  # lets the animation be seen

    # Create a raw input dictionary
    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    # Create input dataframe
    input_df = pd.DataFrame([raw_input])

    # Fill in missing columns with 0s
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Reorder columns
    input_df = input_df[expected_columns]

    # Scale the input and predict
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    loader.empty()

    # Show result
    if prediction == 1:
        st.markdown('<div class="result high">⚠️ High Risk of Heart Disease</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="result low">✅ Low Risk of Heart Disease</div>',
                    unsafe_allow_html=True)
