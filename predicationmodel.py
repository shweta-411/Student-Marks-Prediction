
import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Student Marks Prediction", page_icon="📘", layout="centered")

st.markdown(
    """
    <style>
    .stApp {
        background-color: #f3f6f1;
        background-image: radial-gradient(#dce5dc 0.7px, transparent 0.7px);
        background-size: 19px 19px;
    }
    .block-container {
        max-width: 760px;
        padding-top: 3.5rem;
        padding-bottom: 3rem;
    }
    h1 {
        color: #1d3025;
        font-family: Georgia, serif;
        font-weight: 500;
    }
    .eyebrow {
        color: #a45b35;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .intro {
        color: #637168;
        margin-top: -0.5rem;
        margin-bottom: 1.8rem;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: rgba(255, 255, 255, 0.94);
        border-color: #dce5dc;
        border-radius: 8px;
    }
    div.stButton > button {
        min-height: 2.8rem;
        background-color: #246746;
        color: #ffffff;
        border: 0;
        font-weight: 650;
    }
    div.stButton > button:hover {
        background-color: #1b5338;
        color: #ffffff;
    }
    [data-testid="stAlert"] {
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Load model
model = joblib.load("linear_r.pkl")

st.markdown('<div class="eyebrow">Learning analytics | Linear regression</div>', unsafe_allow_html=True)
st.title("Study time to score")
st.markdown('<p class="intro">Estimate your marks from the hours you put in.</p>', unsafe_allow_html=True)

with st.container(border=True):
    study_hr = st.number_input(
        "Enter Study Hours",
        min_value=0.0,
        max_value=24.0,
        step=0.5
    )

    predict_clicked = st.button("Predict Marks", use_container_width=True)

if predict_clicked:
    prediction = model.predict([[study_hr]])

    st.success(f"Predicted Marks: {prediction[0][0]:.2f}")
   
