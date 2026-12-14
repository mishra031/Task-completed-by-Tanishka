import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "titanic_model.joblib")

model = load_model()

st.title("🚢 Titanic Survival Predictor")
st.write("Adjust the passenger details in the sidebar and see the model's prediction update live. "
         "The model is a Decision Tree trained in Project 4.")

with st.sidebar:
    st.header("Passenger details")
    sex = st.selectbox("Sex", ["female", "male"])
    pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
    age = st.slider("Age", 0, 80, 30)
    fare = st.slider("Fare paid (£)", 0.0, 300.0, 32.0, step=1.0)
    sibsp = st.slider("Siblings / spouses aboard", 0, 8, 0)
    parch = st.slider("Parents / children aboard", 0, 6, 0)
    embarked = st.selectbox("Port of embarkation", ["S", "C", "Q"],
                            format_func=lambda p: {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}[p])
    go = st.button("Predict", type="primary")

row = pd.DataFrame([{"age": age, "sibsp": sibsp, "parch": parch, "fare": fare,
                     "pclass": str(pclass), "sex": sex, "embarked": embarked}])

prob = float(model.predict_proba(row)[0][1])   # real-time prediction on every change
label = "Survived" if prob >= 0.5 else "Did not survive"

col1, col2 = st.columns(2)
col1.metric("Prediction", label)
col2.metric("Survival probability", f"{prob:.0%}")
st.progress(prob)

if go:
    st.success("Survived 🎉" if prob >= 0.5 else "Did not survive 😢")

with st.expander("Input sent to the model"):
    st.dataframe(row)
st.caption("Educational demo only. Predictions reflect historical patterns in the Titanic data.")
