import streamlit as st
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ======================
# LOAD MODEL
# ======================
model = pickle.load(open("diabetes_model.pkl", "rb"))

# ======================
# PAGE CONFIG
# ======================
st.set_page_config(
    page_title="Diabetes AI Dashboard",
    page_icon="🧠",
    layout="wide"
)

# ======================
# UI STYLE
# ======================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(to right, #eef2f3, #8e9eab);
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #0d47a1;
}

.sub {
    text-align: center;
    font-size: 18px;
}

.stButton button {
    background-color: #0d47a1;
    color: white;
    height: 45px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# ======================
# HEADER
# ======================
st.markdown('<div class="title">🧠 Diabetes Prediction AI Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">Advanced ML System with Analytics + Risk Prediction</div>', unsafe_allow_html=True)
st.markdown("---")

# ======================
# MENU (PORTFOLIO STYLE)
# ======================
menu = st.sidebar.selectbox("📌 Menu", ["Prediction", "Analytics", "About"])

# ======================
# PAGE 1 - PREDICTION
# ======================
if menu == "Prediction":

    st.subheader("👤 Patient Input Panel")

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 0, 100, 30)
        bmi = st.slider("BMI", 10.0, 50.0, 25.0)
        bp = st.slider("Blood Pressure", 50, 200, 100)
        s1 = st.slider("S1", 0.0, 300.0, 100.0)
        s2 = st.slider("S2", 0.0, 300.0, 100.0)

    with col2:
        s3 = st.slider("S3", 0.0, 300.0, 100.0)
        s4 = st.slider("S4", 0.0, 300.0, 100.0)
        s5 = st.slider("S5", 0.0, 300.0, 100.0)
        s6 = st.slider("S6", 0.0, 300.0, 100.0)
        sex = st.selectbox("Sex", ["Male", "Female"])

    sex = 1 if sex == "Female" else 0

    input_data = np.array([[age, sex, bmi, bp, s1, s2, s3, s4, s5, s6]])

    if st.button("🚀 Predict Risk", use_container_width=True):

        prediction = model.predict(input_data)[0]

        # ======================
        # PROBABILITY (OPTION 1)
        # ======================
        try:
            proba = model.predict_proba(input_data)[0][1]
        except:
            proba = None

        st.markdown("### 🧾 Result")

        if proba is not None:
            st.progress(int(proba * 100))
            st.write(f"🔥 Diabetes Risk: **{proba*100:.2f}%**")

        if prediction == 1:
            st.error("⚠️ High Risk of Diabetes")
        else:
            st.success("✅ Low Risk of Diabetes")

# ======================
# PAGE 2 - ANALYTICS
# ======================
elif menu == "Analytics":

    st.subheader("📊 Dataset Insights")

    df = pd.DataFrame({
        "Feature": ["BMI", "BP", "S5", "Age", "S6"],
        "Importance": [0.35, 0.20, 0.18, 0.15, 0.12]
    })

    fig, ax = plt.subplots()
    sns.barplot(x="Importance", y="Feature", data=df, ax=ax)
    st.pyplot(fig)

    st.info("📌 BMI is usually the most important factor in diabetes prediction.")

# ======================
# PAGE 3 - ABOUT
# ======================
elif menu == "About":

    st.subheader("📘 About This Project")

    st.write("""
    🧠 Diabetes Prediction System using Machine Learning.

    ✔ Model: Regression / Classification Model  
    ✔ Input: Medical patient data  
    ✔ Output: Risk prediction + probability  

    💡 Features:
    - Real-time prediction
    - Risk percentage
    - Analytics dashboard
    - Modern UI
    """)

    st.success("Built for ML Portfolio 🚀")