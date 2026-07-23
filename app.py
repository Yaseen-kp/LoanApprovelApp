import streamlit as st
import pandas as pd
import joblib
from predictor import predict_loan
import google.generativeai as genai

# -----------------------------
# Load Saved Files
# -----------------------------
model = joblib.load("loan_approval_model.pkl")
encoders = joblib.load("label_encoders.pkl")
feature_names = joblib.load("feature_names.pkl")

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Loan Approval System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>

/* Hide Streamlit default menu & footer */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Reduce top spacing */
.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
    padding-left:3rem;
    padding-right:3rem;
}

/* Background */
.stApp{
    background: linear-gradient(135deg,#0f172a,#1e293b,#111827);
}

/* Main title */
.main-title{
    text-align:center;
    font-size:52px;
    color:white;
    font-weight:bold;
    margin-bottom:5px;
}

/* Subtitle */
.sub-title{
    text-align:center;
    color:#cbd5e1;
    font-size:20px;
    margin-bottom:40px;
}

/* Buttons */
.stButton>button{
    width:100%;
    height:55px;
    border:none;
    border-radius:12px;
    background:#2563eb;
    color:white;
    font-size:18px;
    font-weight:bold;
    transition:0.3s;
}

.stButton>button:hover{
    background:#1d4ed8;
    transform:scale(1.02);
}

/* Input Boxes */
.stTextInput input,
.stNumberInput input{
    border-radius:12px !important;
}

/* Select Box */
.stSelectbox > div > div{
    border-radius:12px;
}

/* Headers */
h1,h2,h3,h4{
    color:white;
}

/* Success & Error Boxes */
.stSuccess,
.stError{
    border-radius:15px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Title
# -----------------------------
st.markdown(
    "<div class='main-title'>🏦 AI Loan Approval System</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='sub-title'>Machine Learning + Gemini AI Powered Loan Decision Assistant</div>",
    unsafe_allow_html=True
)
# -----------------------------
# User Input Form
# -----------------------------

st.header("📝 Loan Application Form")

# Number of Dependents
no_of_dependents = st.selectbox(
    "Number of Dependents",
    [0, 1, 2, 3, 4, 5]
)

# Education
education = st.radio(
    "Education",
    ["Graduate", "Not Graduate"]
)

# Self Employed
self_employed = st.radio(
    "Self Employed",
    ["Yes", "No"]
)

# Annual Income
income_annum = st.number_input(
    "Annual Income",
    min_value=0
)

# Loan Amount
loan_amount = st.number_input(
    "Loan Amount",
    min_value=0
)

# Loan Term
loan_term = st.number_input(
    "Loan Term (Months)",
    min_value=1
)

# CIBIL Score
cibil_score = st.number_input(
    "CIBIL Score",
    min_value=300,
    max_value=900
)

# Residential Assets
residential_assets_value = st.number_input(
    "Residential Assets Value",
    min_value=0
)

# Commercial Assets
commercial_assets_value = st.number_input(
    "Commercial Assets Value",
    min_value=0
)

# Luxury Assets
luxury_assets_value = st.number_input(
    "Luxury Assets Value",
    min_value=0
)

# Bank Assets
bank_asset_value = st.number_input(
    "Bank Assets Value",
    min_value=0
)
# -----------------------------
# Predict Button
# -----------------------------

if st.button("Predict Loan Approval"):

    # Create user data
    user_data = {
        "no_of_dependents": no_of_dependents,
        "education": education,
        "self_employed": self_employed,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value
    }
    prediction

= predict_loan(user_data)
    st.subheader("Prediction")

    if prediction == "Approved":
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

    #GenAI Implementation
    genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
    model_ai = genai.GenerativeModel("gemini-3.5-flash")

    prompt = f"""
    Loan Prediction: {prediction}

    Applicant Details:
    {user_data}

    Explain in simple points in English:
    1. Why the loan was approved/rejected.
    2. Mention strong points if approved else mention weak points and suggest improvements.
    dont say here is the AI explanation just say the above mentioned points,make the points as a list with single line     points
    """

    response = model_ai.generate_content(prompt)

    st.subheader("🤖EXPLANATION")
    st.write(response.text)
