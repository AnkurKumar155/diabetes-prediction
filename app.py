from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from model import FEATURES, ZERO_AS_MISSING, prepare, train

DATASET = Path(__file__).with_name("diabetes.csv")
INPUTS = [
    ("Pregnancies", 2, 0, 1),
    ("2-hour plasma glucose (mg/dL)", 197, 0, 1),
    ("Diastolic blood pressure (mmHg)", 70, 0, 1),
    ("Triceps skinfold thickness (mm)", 45, 0, 1),
    ("2-hour serum insulin (µU/mL)", 543, 0, 1),
    ("BMI (kg/m²)", 30.5, 0.0, 0.1),
    ("Diabetes Pedigree Function", 0.158, 0.0, 0.001),
    ("Age (years)", 53, 0, 1),
]
BENCHMARK = [
    ("Logistic Regression", "71.43%", "60.87%", "51.85%", "56.00%"),
    ("Decision Tree", "75.32%", "68.18%", "55.56%", "61.22%"),
    ("Random Forest", "72.73%", "62.00%", "57.41%", "59.62%"),
]
MODEL_NAMES = {
    "RandomForestClassifier": "Random Forest",
    "DecisionTreeClassifier": "Decision Tree",
    "LogisticRegression": "Logistic Regression",
    "SVC": "SVM",
    "LinearSVC": "Linear SVM",
}
NAV = {
    "Home": "⌂",
    "About Project": "▥",
    "Model Performance": "◈",
    "Dataset": "▤",
    "Conclusion": "▥",
}
# The header illustration is cropped from the supplied dashboard mockup.
ARTWORK = (
    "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"
    "AAA="
)

CSS = """
<style>
:root {
    --ink: #21143f;
    --muted: #534965;
    --panel: #fff;
    --border: #e8e2f3;
    --lavender: #f1ebfa;
    --violet: #6b29b8;
}
[data-testid="stAppViewContainer"] {
    background: linear-gradient(145deg, #faf8fe, #f4effb);
}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stToolbarActions"] {visibility: hidden;}
[data-testid="stExpandSidebarButton"] {visibility: visible; color: #52228a;}
[data-testid="stMainBlockContainer"] {
    max-width: 1340px;
    padding: 2rem 1.05rem 1rem;
}
[data-testid="stSidebar"] {
    background: linear-gradient(155deg, #242243, #23184d);
}
@media (min-width: 920px) {
    [data-testid="stSidebar"][aria-expanded="true"] {
        width: 232px !important;
        min-width: 232px !important;
        max-width: 232px !important;
    }
}
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {color: #e4d8ff;}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-inline: .35rem;}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding: 1.35rem .85rem;
}
[data-testid="stSidebar"] .brand {
    display: flex;
    gap: .65rem;
    align-items: center;
    color: #fff;
    font-size: 1.14rem;
    font-weight: 800;
    line-height: 1.12;
    min-height: 4.15rem;
    padding: .1rem .55rem .75rem;
    border-bottom: 1px solid #ffffff38;
}
.brand span {font-size: 1.75rem; color: #ded0ff;}
[data-testid="stSidebar"] [role="radiogroup"] {gap: .18rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {
    min-height: 2.3rem;
    width: 100%;
    padding: .32rem .62rem;
    margin: 0;
    border-radius: .45rem;
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {opacity: 0; width: 0; min-width: 0; margin: 0;}
[data-testid="stSidebar"] [role="radiogroup"] label p {
    color: #f5efff;
    font-size: .88rem;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked),
[data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"] {
    background: linear-gradient(110deg, #7332ce, #964fdd);
}
[data-testid="stSidebar"] [role="radiogroup"] label:focus-within {
    outline: 2px solid #d9bbff;
    outline-offset: 2px;
}
.team {
    border-top: 1px solid #ffffff38;
    padding: .8rem .55rem;
    color: #f5efff;
    font-size: .85rem;
    line-height: 1.85;
}
.hero {display: flex; align-items: center; gap: .85rem; min-height: 5.2rem;}
.hero-heart {font-size: 2.25rem; color: #db4a69; line-height: 1;}
.hero-copy {flex: 1; min-width: 0;}
.hero h1 {padding: 0; color: var(--ink); font-size: clamp(1.7rem, 3.15vw, 2.65rem); line-height: 1.1;}
.hero p {margin: .35rem 0 0; color: var(--muted); font-size: .85rem;}
.hero-art {width: clamp(96px, 16vw, 184px); object-fit: contain; border-radius: .55rem;}
.st-key-patient_card, .st-key-result_card, .st-key-comparison_card,
.st-key-matrix_card, .st-key-metrics_card, .st-key-detail_card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: .7rem;
    box-shadow: 0 2px 6px #31205110;
    padding: .85rem;
}
[data-testid="stMarkdownContainer"] h2.dashboard-heading {
    color: var(--ink) !important;
    font-size: 1.04rem !important;
    font-weight: 800 !important;
    line-height: 1.25 !important;
    padding: 0 !important;
    margin: 0 !important;
}
.dashboard-heading span {color: var(--violet); margin-right: .35rem;}
[data-testid="stMarkdownContainer"] p.form-intro {color: var(--muted); font-size: .78rem; margin: .3rem 0 0;}
.st-key-patient_card [data-testid="stForm"] {border: 0; padding: 0;}
.st-key-patient_card [data-testid="stVerticalBlock"] {gap: .43rem;}
.st-key-patient_card [data-testid="stHorizontalBlock"] {gap: .45rem; align-items: center;}
.field-label {
    display: flex;
    gap: .42rem;
    align-items: center;
    min-height: 2.05rem;
    padding: .2rem .48rem;
    border-radius: .34rem;
    background: var(--lavender);
    color: var(--ink);
    font-size: .77rem;
    line-height: 1.2;
}
.field-label span {color: var(--violet); font-size: .94rem;}
.st-key-patient_card [data-testid="stNumberInput"] [data-baseweb="input"] {
    background: #f8f6fc;
    min-height: 2.05rem;
    border: 1px solid var(--border);
}
.st-key-patient_card [data-testid="stNumberInput"] input {
    color-scheme: light;
    background-color: #f8f6fc !important;
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink);
    font-size: .79rem;
    padding: .14rem .38rem;
    min-height: 2rem;
}
.st-key-patient_card [data-testid="stNumberInput"] button {
    color: var(--violet);
    background: transparent;
    width: 1.25rem;
}
.st-key-patient_card [data-testid="stFormSubmitButton"] button {
    margin-top: .9rem;
    min-height: 2.45rem;
    border: 0;
    background: linear-gradient(180deg, #7b35cd, #592194);
    color: #fff;
    font-weight: 700;
}
.result-banner {
    text-align: center;
    padding: .65rem .45rem;
    border-radius: .43rem;
}
.result-banner strong {font-size: 1.19rem;}
.result-banner p {margin: .25rem 0 0; font-size: .77rem; color: var(--ink);}
.result-positive {background: #fbe0e6; color: #a8263b;}
.result-negative {background: #e2f4eb; color: #185842;}
.probability {
    text-align: center;
    border-radius: .38rem;
    padding: .42rem .32rem;
    background: #eae0f8;
    color: var(--ink);
    font-size: .79rem;
    font-weight: 700;
}
.dashboard-table {width: 100%; border-collapse: collapse; color: var(--ink); font-size: .76rem;}
.dashboard-table th, .dashboard-table td {
    padding: .35rem .3rem;
    border: 1px solid var(--border);
    text-align: center;
}
.dashboard-table thead th {background: #eee8f7;}
.dashboard-table tbody th {background: #fff;}
.dashboard-table th:first-child, .dashboard-table td:first-child {text-align: left;}
.dashboard-table .best > * {background: #e9dcfa; font-weight: 700;}
[data-testid="stMarkdownContainer"] p.small-note {color: var(--muted); font-size: .71rem; margin: .35rem 0 0;}
.matrix {width: 100%; border-collapse: separate; border-spacing: 2px; color: var(--ink); font-size: .75rem;}
.matrix td, .matrix th {text-align: center; padding: .28rem .15rem;}
.matrix td {font-weight: 800; height: 2.25rem;}
.metric-list {margin: 0;}
.metric-list div {
    display: flex;
    justify-content: space-between;
    gap: .35rem;
    color: var(--ink);
    border-bottom: 1px solid var(--border);
    padding: .35rem 0;
    font-size: .78rem;
}
.metric-list div:last-child {border: 0;}
.metric-list dd {margin: 0; font-weight: 800;}
@media (max-width: 720px) {
    [data-testid="stMainBlockContainer"] {padding: 2.5rem .75rem .75rem;}
    .hero-art {display: none;}
    .st-key-patient_card [data-testid="stHorizontalBlock"] {flex-wrap: nowrap;}
    .st-key-patient_card [data-testid="stColumn"]:first-child {min-width: 54% !important;}
    .st-key-patient_card [data-testid="stColumn"]:last-child {min-width: 40% !important;}
}
</style>
"""


@st.cache_resource
def load_model():
    return train(DATASET)


def classifier_name(model):
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    class_name = type(estimator).__name__
    if class_name == "SVC" and getattr(estimator, "kernel", None) == "linear":
        return "Linear SVM"
    return MODEL_NAMES.get(class_name, class_name)


def heading(icon, title):
    st.markdown(
        f'<h2 class="dashboard-heading"><span aria-hidden="true">{icon}</span>{escape(title)}</h2>',
        unsafe_allow_html=True,
    )


def prediction_form():
    with st.container(key="patient_card"):
        heading("♟︎", "Enter Patient Details")
        st.markdown(
            '<p class="form-intro">Provide the following sample health parameters.</p>',
            unsafe_allow_html=True,
        )
        defaults = st.session_state.get("submitted_sample", [item[2] for item in INPUTS])
        with st.form("prediction", border=False):
            values = []
            for index, (icon, label, _, minimum, step) in enumerate(INPUTS):
                label_col, value_col = st.columns([1.8, 1], gap="small")
                with label_col:
                    st.markdown(
                        f'<div class="field-label"><span aria-hidden="true">{icon}</span>{escape(label)}</div>',
                        unsafe_allow_html=True,
                    )
                with value_col:
                    values.append(st.number_input(
                        label,
                        value=defaults[index],
                        min_value=minimum,
                        step=step,
                        format="%.3f" if index == 6 else None,
                        label_visibility="collapsed",
                        key=f"field_{index}",
                    ))
            submitted = st.form_submit_button("▶  Predict Diabetes", type="primary", width="stretch")
        if submitted:
            st.session_state["submitted_sample"] = values
            defaults = values
    return pd.DataFrame([defaults], columns=FEATURES)


def prediction_card(model, name, sample):
    prepared_sample = prepare(sample)
    prediction = int(model.predict(prepared_sample)[0])
    positive = prediction == 1
    label = "⚠︎ Diabetic (1)" if positive else "✓ Non-diabetic (0)"
    tone = "positive" if positive else "negative"
    with st.container(key="result_card"):
        heading("▥", "Prediction Result")
        st.markdown(
            f'<div class="result-banner result-{tone}"><strong>{label}</strong>'
            f'<p>{escape(name)} assigned this sample to class {prediction}.</p></div>',
            unsafe_allow_html=True,
        )
        if callable(getattr(model, "predict_proba", None)):
            class_index = list(model.classes_).index(prediction)
            probability = model.predict_proba(prepared_sample)[0, class_index]
            summary = f"Prediction Probability: {probability:.2f} ({probability:.1%})"
        else:
            summary = "Prediction probability unavailable for this model"
        st.markdown(f'<div class="probability">◔ &nbsp; {summary}</div>', unsafe_allow_html=True)
        if sample[list(ZERO_AS_MISSING)].eq(0).to_numpy().any():
            st.caption("Zero measurements were filled using training-set medians.")


def comparison_card():
    with st.container(key="comparison_card"):
        heading("▤", "Model Comparison (Test Set)")
        columns = ("Algorithm", "Accuracy", "Precision", "Recall", "F1-Score")
        headers = "".join(f'<th scope="col">{column}</th>' for column in columns)
        rows = []
        for algorithm, *scores in BENCHMARK:
            highlight = ' class="best"' if algorithm == "Decision Tree" else ""
            cells = "".join(f"<td>{score}</td>" for score in scores)
            rows.append(f'<tr{highlight}><th scope="row">{algorithm}</th>{cells}</tr>')
        st.markdown(
            f'<table class="dashboard-table" aria-label="Project benchmark results">'
            f'<thead><tr>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table>'
            '<p class="small-note">Project benchmark values from the reference dashboard.</p>',
            unsafe_allow_html=True,
        )


def evaluation_cards(name, metrics, matrix):
    matrix_col, metrics_col = st.columns([1.25, 1], gap="small")
    with matrix_col, st.container(key="matrix_card"):
        heading("▥", f"Confusion Matrix ({name})")
        counts = [[int(value) for value in row] for row in matrix]
        largest = max(max(map(max, counts)), 1)
        rows = []
        for index, row in enumerate(counts):
            cells = []
            for value in row:
                shade = value / largest
                lightness = 96 - 70 * shade
                foreground = "#fff" if lightness < 52 else "#261346"
                cells.append(f'<td style="background:hsl(267, 64%, {lightness:.1f}%);color:{foreground}">{value}</td>')
            rows.append(f'<tr><th scope="row">{index}</th>{"".join(cells)}</tr>')
        st.markdown(
            '<table class="matrix" aria-label="Confusion matrix. Rows are actual and columns are predicted.">'
            '<thead><tr><th>Actual ↓</th><th colspan="2">Predicted →</th></tr>'
            '<tr><th></th><th scope="col">0</th><th scope="col">1</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>',
            unsafe_allow_html=True,
        )
    with metrics_col, st.container(key="metrics_card"):
        heading("◎", "Evaluation Metrics")
        fields = (
            ("Accuracy", "Test accuracy"), ("Precision", "Precision"),
            ("Recall", "Recall"), ("F1-Score", "F1 score"),
        )
        rows = "".join(
            f"<div><dt>{label}</dt><dd>{metrics[key]:.2%}</dd></div>"
            for label, key in fields
        )
        st.markdown(f'<dl class="metric-list">{rows}</dl>', unsafe_allow_html=True)
        st.markdown(f'<p class="small-note">Active model: {escape(name)}</p>', unsafe_allow_html=True)


st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="♥",
    layout="wide",
    initial_sidebar_state="auto",
)
st.markdown(CSS, unsafe_allow_html=True)
with st.sidebar:
    st.markdown(
        '<div class="brand"><span aria-hidden="true">♧</span>Diabetes<br>Prediction</div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigation",
        tuple(NAV),
        format_func=lambda name: f"{NAV[name]}    {name}",
        label_visibility="collapsed",
        key="dashboard_navigation",
        width="stretch",
    )
    st.markdown(
        '<div class="team"><strong>♟ &nbsp; Group 16</strong><br>'
        '♙ &nbsp; Vishal Kumar Mahto<br>♙ &nbsp; Sanjay Kumar</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="hero"><span class="hero-heart" aria-hidden="true">♥</span>'
    '<div class="hero-copy"><h1>Diabetes Prediction</h1>'
    '<p>A machine learning web app using the Pima Indians Diabetes dataset</p></div>'
    f'<img class="hero-art" alt="" src="data:image/webp;base64,{ARTWORK}"></div>',
    unsafe_allow_html=True,
)

if page in ("Home", "Model Performance"):
    if not DATASET.is_file():
        st.error("Place diabetes.csv next to app.py and model.py.")
        st.stop()
    model, metrics, matrix = load_model()
    name = classifier_name(model)

if page == "Home":
    left, right = st.columns([.83, 1.17], gap="small")
    with left:
        sample = prediction_form()
        st.caption("Educational demo. Use sample data only. Avoid using predictions for medical decisions.")
    with right:
        prediction_card(model, name, sample)
        comparison_card()
        evaluation_cards(name, metrics, matrix)
elif page == "Model Performance":
    comparison_card()
    evaluation_cards(name, metrics, matrix)
    st.caption(f"Active model training accuracy: {metrics['Training accuracy']:.2%}")
else:
    with st.container(key="detail_card"):
        heading(NAV[page], page)
        if page == "About Project":
            st.write("Group 16’s Project I compares machine learning models for binary classification. "
                     "The dashboard shows a sample prediction, benchmark results and the active model’s evaluation.")
        elif page == "Dataset":
            st.write("The Pima Indians Diabetes dataset uses eight input features and a binary outcome. "
                     "Class 1 is the diabetes class and class 0 is the non-diabetes class.")
            st.table(pd.DataFrame({"Input feature": [item[1] for item in INPUTS]}))
        else:
            st.write("Decision Tree had the highest test accuracy and F1-score in the displayed project benchmark. "
                     "The active model’s performance is shown on the Model Performance page.")
