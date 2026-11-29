from pathlib import Path

import pandas as pd
import streamlit as st

from model import FEATURES, ZERO_AS_MISSING, prepare, train

DATASET = Path(__file__).with_name("diabetes.csv")
INPUTS = [
    ("Pregnancies", 5, 0, 1),
    ("2-hour plasma glucose (mg/dL)", 166, 0, 1),
    ("Diastolic blood pressure (mmHg)", 72, 0, 1),
    ("Triceps skinfold thickness (mm)", 19, 0, 1),
    ("2-hour serum insulin (µU/mL)", 175, 0, 1),
    ("BMI (kg/m²)", 25.8, 0.0, 0.1),
    ("Diabetes pedigree function", 0.587, 0.0, 0.001),
    ("Age (years)", 51, 21, 1),
]

st.set_page_config(page_title="Diabetes Prediction", layout="centered")
st.title("Diabetes Prediction")
st.caption("Random Forest · Pima Indians Diabetes dataset")
st.info("Educational demo only. Use sample data. Do not use this result for medical decisions.")


@st.cache_resource
def load_model():
    return train(DATASET)


model, metrics, matrix = load_model()
prediction_tab, evaluation_tab = st.tabs(["Prediction", "Model evaluation"])

with prediction_tab:
    st.subheader("Enter sample values")
    st.caption("The form starts with the example from your notebook.")
    with st.form("prediction"):
        columns = st.columns(2)
        values = []
        for index, (label, default, minimum, step) in enumerate(INPUTS):
            with columns[index % 2]:
                values.append(st.number_input(
                    label, value=default, min_value=minimum, step=step,
                    format="%.3f" if label == "Diabetes pedigree function" else None,
                ))
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        sample = pd.DataFrame([values], columns=FEATURES)
        if sample[ZERO_AS_MISSING].eq(0).any(axis=None):
            st.caption("Zero measurements were filled using training-set medians.")
        prediction = int(model.predict(prepare(sample))[0])
        label = "Diabetes class (1)" if prediction == 1 else "Non-diabetes class (0)"
        st.write("**Model prediction**")
        st.info(label)

with evaluation_tab:
    st.subheader("Held-out test results")
    for col, name in zip(st.columns(2), ("Training accuracy", "Test accuracy")):
        col.metric(name, f"{metrics[name]:.2%}")
    for col, name in zip(st.columns(3), ("Precision", "Recall", "F1 score")):
        col.metric(name, f"{metrics[name]:.2%}")
    st.subheader("Confusion matrix")
    st.table(pd.DataFrame(
        matrix, index=["Actual class 0", "Actual class 1"],
        columns=["Predicted class 0", "Predicted class 1"],
    ))
    st.caption("768 records. Stratified split with 614 training records and 154 test records.")
