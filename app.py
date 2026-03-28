import streamlit as st
import numpy as np
import pickle

# Load model
model = pickle.load(open("diabetes_model.pkl", "rb"))

# Page config
st.set_page_config(
    page_title="Diabetes Predictor",
    page_icon="🩺",
    layout="wide"
)

# ===== MODERN HEADER =====
st.markdown("""
    <style>
    .main-title {
        font-size:40px;
        font-weight:700;
        color:#2E86C1;
        text-align:center;
    }
    .sub-title {
        text-align:center;
        color:gray;
        font-size:18px;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🩺 Diabetes Prediction App</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Modern AI-powered medical prediction system</div>', unsafe_allow_html=True)

st.write("---")

# ===== INPUT UI (2 COLUMNS MODERN) =====
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 20, 80, 40)
    bmi = st.slider("BMI", 15.0, 40.0, 25.0)
    bp = st.slider("Blood Pressure", 60, 120, 80)
    sex = st.selectbox("Sex", ["Female (0)", "Male (1)"])
    sex = 0 if sex.startswith("Female") else 1

with col2:
    s1 = st.number_input("S1", value=0.0)
    s2 = st.number_input("S2", value=0.0)
    s3 = st.number_input("S3", value=0.0)
    s4 = st.number_input("S4", value=0.0)
    s5 = st.number_input("S5", value=0.0)
    s6 = st.number_input("S6", value=0.0)

st.write("---")

# ===== PREDICTION BUTTON =====
if st.button("🔍 Predict Diabetes Risk", use_container_width=True):

    input_data = np.array([[age, sex, bmi, bp, s1, s2, s3, s4, s5, s6]])
    prediction = model.predict(input_data)[0]

    # ===== RESULT UI =====
    st.markdown("## 📊 Prediction Result")

    if prediction > 150:
        st.error(f"⚠ High Risk (Score: {prediction:.2f})")
    elif prediction > 100:
        st.warning(f"⚡ Medium Risk (Score: {prediction:.2f})")
    else:
        st.success(f"✅ Low Risk (Score: {prediction:.2f})")

st.write("---")
st.caption("Built with ❤️ using Streamlit + Machine Learning")