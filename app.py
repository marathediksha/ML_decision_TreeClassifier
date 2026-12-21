"""Loan decision frontend for decision_tree_model.pkl.

Run:  streamlit run app.py
"""
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).with_name("decision_tree_model.pkl")

# Same codes LabelEncoder produced in the notebook (alphabetical order).
GENDER = {"Female": 0, "Male": 1}
EDUCATION = {"Associate": 0, "Bachelor": 1, "Doctorate": 2, "High School": 3, "Master": 4}
HOME = {"Mortgage": 0, "Other": 1, "Own": 2, "Rent": 3}
INTENT = {"Debt consolidation": 0, "Education": 1, "Home improvement": 2,
          "Medical": 3, "Personal": 4, "Venture": 5}
DEFAULTS = {"No": 0, "Yes": 1}
CATEGORIES = {
    "person_gender": GENDER,
    "person_education": EDUCATION,
    "person_home_ownership": HOME,
    "loan_intent": INTENT,
    "previous_loan_defaults_on_file": DEFAULTS,
}
LABELS = {
    "person_age": "Age",
    "person_gender": "Gender",
    "person_education": "Education",
    "person_income": "Annual income",
    "person_emp_exp": "Work experience (years)",
    "person_home_ownership": "Home ownership",
    "loan_amnt": "Loan amount",
    "loan_intent": "Loan purpose",
    "loan_int_rate": "Interest rate (%)",
    "loan_percent_income": "Loan as share of income",
    "cb_person_cred_hist_length": "Credit history (years)",
    "credit_score": "Credit score",
    "previous_loan_defaults_on_file": "Previous loan default",
}
APPROVED = 1  # loan_status value that means "approved"

st.set_page_config(page_title="Loan decision check", page_icon="🏦", layout="wide")
st.markdown(
    """
    <style>
    .block-container {max-width: 1150px; padding-top: 3rem;}
    .verdict {border-radius: 10px; padding: 1.4rem 1.6rem; color: #fff; margin-bottom: 1rem;}
    .verdict h2 {color: #fff; margin: 0; padding: 0; font-size: 1.9rem;}
    .verdict p {margin: .4rem 0 0;}
    .ok {background: #17603f;}
    .no {background: #8c2f2b;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    # Only load pickle files you trust: unpickling can run code.
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)


def show_value(feature, value):
    if feature in CATEGORIES:
        return next(k for k, v in CATEGORIES[feature].items() if v == value)
    if feature in ("person_income", "loan_amnt"):
        return f"{value:,.0f}"
    return f"{value:g}"


def decision_summary(model, row):
    """Merge the rules on this application's path into one line per factor."""
    tree = model.tree_
    limits = {}  # feature -> [low, high], in the order the tree first uses them
    for node in model.decision_path(row).indices:
        if tree.children_left[node] == tree.children_right[node]:  # leaf
            continue
        feature = model.feature_names_in_[tree.feature[node]]
        threshold = tree.threshold[node]
        bounds = limits.setdefault(feature, [float("-inf"), float("inf")])
        if row.iloc[0][feature] <= threshold:
            bounds[1] = min(bounds[1], threshold)
        else:
            bounds[0] = max(bounds[0], threshold)

    def fmt(x):
        return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4g}"

    lines = []
    for feature, (low, high) in limits.items():
        if feature in CATEGORIES:
            names = [k for k, v in CATEGORIES[feature].items() if low < v <= high]
            rule = " or ".join(names)
        elif low == float("-inf"):
            rule = f"At most {fmt(high)}"
        elif high == float("inf"):
            rule = f"Above {fmt(low)}"
        else:
            rule = f"Above {fmt(low)}, up to {fmt(high)}"
        lines.append({"Factor": LABELS[feature],
                      "Your value": show_value(feature, row.iloc[0][feature]),
                      "Group you fell in": rule})
    return pd.DataFrame(lines)


try:
    model = load_model()
except FileNotFoundError:
    st.error("Put decision_tree_model.pkl in the same folder as app.py, then reload.")
    st.stop()

st.title("Loan decision check")
st.write("Enter an applicant’s details to see what the decision tree predicts.")

form_col, result_col = st.columns([3, 2], gap="large")

with form_col, st.form("application"):
    st.subheader("Applicant")
    a, b = st.columns(2)
    age = a.number_input("Age", 18, 100, 28)
    gender = b.selectbox("Gender", list(GENDER))
    education = a.selectbox("Education", list(EDUCATION), index=1)
    experience = b.number_input("Work experience (years)", 0, 80, 4)
    income = a.number_input("Annual income", 1000, 10_000_000, 65000, step=1000)
    home = b.selectbox("Home ownership", list(HOME), index=3)

    st.subheader("Loan")
    a, b = st.columns(2)
    amount = a.number_input("Loan amount", 500, 100_000, 10000, step=500)
    intent = b.selectbox("Loan purpose", list(INTENT))
    rate = a.number_input("Interest rate (%)", 1.0, 40.0, 11.0, step=0.1)

    st.subheader("Credit record")
    a, b = st.columns(2)
    score = a.number_input("Credit score", 300, 850, 640)
    history = b.number_input("Credit history (years)", 0, 60, 4)
    defaulted = a.radio("Previous loan default on file?", list(DEFAULTS), horizontal=True)

    submitted = st.form_submit_button("Check application", type="primary",
                                      use_container_width=True)

with result_col:
    if not submitted:
        st.info("Fill in the details and select **Check application** to see the result.")
    elif age - experience < 14:
        st.error("Work experience is too high for this age. Correct one of them and check again.")
    else:
        # The training data stores this ratio rounded to two decimals.
        share = round(amount / income, 2)
        values = {
            "person_age": age,
            "person_gender": GENDER[gender],
            "person_education": EDUCATION[education],
            "person_income": income,
            "person_emp_exp": experience,
            "person_home_ownership": HOME[home],
            "loan_amnt": amount,
            "loan_intent": INTENT[intent],
            "loan_int_rate": rate,
            "loan_percent_income": share,
            "cb_person_cred_hist_length": history,
            "credit_score": score,
            "previous_loan_defaults_on_file": DEFAULTS[defaulted],
        }
        row = pd.DataFrame([values])[list(model.feature_names_in_)]
        approved = model.predict(row)[0] == APPROVED

        css, title = ("ok", "Likely approved") if approved else ("no", "Likely rejected")
        st.markdown(
            f'<div class="verdict {css}"><h2>{title}</h2>'
            f"<p>The loan is {amount / income:.0%} of annual income.</p></div>",
            unsafe_allow_html=True,
        )
        st.subheader("How the model decided")
        st.dataframe(decision_summary(model, row), hide_index=True, use_container_width=True)
        st.caption("A model prediction, not a lending decision.")
