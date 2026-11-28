"""Gradio demo for the German Credit risk model.

Loads the artifacts written by `credit_risk_predictor.ipynb` — `model.pkl`, `scaler.pkl`
and `columns.json` — and scores a single loan application. This is the app running at
https://huggingface.co/spaces/azizrayyan/credit-risk-predictor

Run locally with:  python app.py
"""

import json
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).parent

MODEL = joblib.load(HERE / "model.pkl")
SCALER = joblib.load(HERE / "scaler.pkl")
COLUMNS = json.loads((HERE / "columns.json").read_text())

# ---------------------------------------------------------------- field metadata

# Human-readable labels for the dataset's raw category codes. The model only ever
# sees the codes; these mappings exist so the interface can speak English.
CATEGORY_LABELS = {
    "checking_account": {
        "A11": "< 0 DM (overdrawn)",
        "A12": "0 – 200 DM",
        "A13": "≥ 200 DM",
        "A14": "no checking account",
    },
    "credit_history": {
        "A30": "no credits taken, all repaid",
        "A31": "all credits at this bank repaid",
        "A32": "existing credits paid back duly",
        "A33": "past delay in repayment",
        "A34": "critical account / credits elsewhere",
    },
    "purpose": {
        "A40": "new car",
        "A41": "used car",
        "A42": "furniture or equipment",
        "A43": "radio / television",
        "A44": "domestic appliances",
        "A45": "repairs",
        "A46": "education",
        "A48": "retraining",
        "A49": "business",
        "A410": "other",
    },
    "savings": {
        "A61": "< 100 DM",
        "A62": "100 – 500 DM",
        "A63": "500 – 1000 DM",
        "A64": "≥ 1000 DM",
        "A65": "unknown / no account",
    },
    "employment": {
        "A71": "unemployed",
        "A72": "< 1 year",
        "A73": "1 – 4 years",
        "A74": "4 – 7 years",
        "A75": "≥ 7 years",
    },
    "personal_status": {
        "A91": "male, divorced or separated",
        "A92": "female, divorced, separated or married",
        "A93": "male, single",
        "A94": "male, married or widowed",
    },
    "other_debtors": {
        "A101": "none",
        "A102": "co-applicant",
        "A103": "guarantor",
    },
    "property": {
        "A121": "real estate",
        "A122": "building society savings / life insurance",
        "A123": "car or other",
        "A124": "unknown / none",
    },
    "other_installment_plans": {"A141": "bank", "A142": "stores", "A143": "none"},
    "housing": {"A151": "rent", "A152": "own", "A153": "free with family"},
    "job": {
        "A171": "unemployed or unskilled, non-resident",
        "A172": "unskilled, resident",
        "A173": "skilled employee or official",
        "A174": "management / self-employed / highly qualified",
    },
    "telephone": {"A191": "none", "A192": "yes, registered"},
    "foreign_worker": {"A201": "yes", "A202": "no"},
}

CATEGORY_NAMES = {
    "checking_account": "Checking account",
    "credit_history": "Credit history",
    "purpose": "Loan purpose",
    "savings": "Savings account",
    "employment": "Employment",
    "personal_status": "Personal status",
    "other_debtors": "Other debtors",
    "property": "Property",
    "other_installment_plans": "Other instalment plans",
    "housing": "Housing",
    "job": "Job",
    "telephone": "Telephone",
    "foreign_worker": "Foreign worker",
}

NUMERIC_NAMES = {
    "duration": "Loan duration",
    "credit_amount": "Credit amount",
    "installment_rate": "Instalment rate",
    "residence_since": "Years at current address",
    "age": "Age",
    "existing_credits": "Existing credits at this bank",
    "num_dependents": "Dependants",
}

# Order matters: it must match the order of `inputs` below.
FIELD_ORDER = [
    "checking_account", "duration", "credit_history", "purpose", "credit_amount",
    "savings", "employment", "installment_rate", "personal_status", "other_debtors",
    "residence_since", "property", "age", "other_installment_plans", "housing",
    "existing_credits", "job", "num_dependents", "telephone", "foreign_worker",
]


def readable_name(column: str) -> str:
    """Turn an encoded column name into something a person can read."""
    base, _, code = column.rpartition("_")
    if base in CATEGORY_LABELS and code in CATEGORY_LABELS[base]:
        return f"{CATEGORY_NAMES[base]}: {CATEGORY_LABELS[base][code]}"
    return NUMERIC_NAMES.get(column, column.replace("_", " ").capitalize())


def readable_value(field: str, value) -> str:
    """Format a raw input value for display next to its contribution."""
    if field in CATEGORY_LABELS:
        return CATEGORY_LABELS[field].get(value, str(value))
    if field == "credit_amount":
        return f"{value:,.0f} DM"
    if field == "installment_rate":
        return f"{value}% of income"
    if field == "duration":
        return f"{value} months"
    if field in ("residence_since", "age"):
        return f"{value} years"
    return f"{value}"


def contribution_label(column: str, applicant: dict) -> str:
    """Name the reason behind one feature's contribution."""
    base, _, code = column.rpartition("_")
    if base in CATEGORY_LABELS and code in CATEGORY_LABELS[base]:
        return readable_name(column)
    return f"{NUMERIC_NAMES.get(column, column)} ({readable_value(column, applicant.get(column))})"


# ---------------------------------------------------------------- prediction

def assess_application(*values):
    """Score one application and explain the main drivers behind the number."""
    applicant = dict(zip(FIELD_ORDER, values))

    # Build exactly the training feature space, then scale with the fitted scaler.
    row = pd.get_dummies(pd.DataFrame([applicant]))
    row = row.reindex(columns=COLUMNS, fill_value=False)
    scaled = SCALER.transform(row)

    default_probability = float(MODEL.predict_proba(scaled)[0, 1])

    # For a logistic model, coefficient x scaled value *is* the SHAP contribution,
    # so we get a per-applicant explanation without loading an explainer.
    contributions = pd.Series(MODEL.coef_[0] * scaled[0], index=COLUMNS)

    # Only explain features that are actually present for this applicant. One-hot columns
    # are centred by the scaler, so an *absent* category can carry a non-zero contribution
    # and would otherwise be reported as a reason ("no checking account" for someone who
    # has one).
    is_dummy = np.array([column.rpartition("_")[2] in CATEGORY_LABELS.get(column.rpartition("_")[0], {}) for column in COLUMNS])
    present = np.array(row.iloc[0].to_numpy(dtype=bool))
    contributions = contributions[np.where(is_dummy, present, True)]
    contributions = contributions.loc[contributions.abs().sort_values(ascending=False).index]

    pushing_up = [contribution_label(c, applicant) for c in contributions[contributions > 0].head(3).index]
    pulling_down = [contribution_label(c, applicant) for c in contributions[contributions < 0].head(2).index]

    if default_probability >= 0.5:
        verdict = "Elevated risk of default"
    elif default_probability >= 0.25:
        verdict = "Moderate risk of default"
    else:
        verdict = "Low risk of default"

    lines = [f"{verdict} — estimated probability of default: {default_probability:.0%}", ""]
    if pushing_up:
        lines.append("Pushing risk up:")
        lines += [f"  · {item}" for item in pushing_up]
    if pulling_down:
        lines.append("")
        lines.append("Pulling risk down:")
        lines += [f"  · {item}" for item in pulling_down]

    lines += [
        "",
        "The model was trained with class weights balanced for the 70/30 split, so 50% is the "
        "decision line here — a lender would move it to match the cost of a missed default.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- interface

def dropdown(field, label):
    choices = [(text, code) for code, text in CATEGORY_LABELS[field].items()]
    return gr.Dropdown(choices=choices, value=choices[0][1], label=label)


demo = gr.Interface(
    fn=assess_application,
    inputs=[
        dropdown("checking_account", "Checking account status"),
        gr.Slider(4, 72, value=12, step=1, label="Loan duration (months)"),
        dropdown("credit_history", "Credit history"),
        dropdown("purpose", "Purpose of the loan"),
        gr.Slider(250, 20000, value=2500, step=50, label="Credit amount (DM)"),
        dropdown("savings", "Savings account"),
        dropdown("employment", "Length of current employment"),
        gr.Slider(1, 4, value=2, step=1, label="Instalment rate (% of disposable income)"),
        dropdown("personal_status", "Personal status"),
        dropdown("other_debtors", "Other debtors / guarantors"),
        gr.Slider(1, 4, value=2, step=1, label="Years at current address"),
        dropdown("property", "Property owned"),
        gr.Slider(18, 75, value=35, step=1, label="Age"),
        dropdown("other_installment_plans", "Other instalment plans"),
        dropdown("housing", "Housing"),
        gr.Slider(1, 4, value=1, step=1, label="Existing credits at this bank"),
        dropdown("job", "Job"),
        gr.Slider(1, 2, value=1, step=1, label="Number of dependants"),
        dropdown("telephone", "Telephone registered"),
        dropdown("foreign_worker", "Foreign worker"),
    ],
    outputs=gr.Textbox(label="Assessment", lines=10),
    title="Credit Risk Predictor",
    description=(
        "A class-balanced logistic regression trained on the UCI German Credit dataset "
        "(1,000 applications, 1994). It estimates the probability that an applicant defaults, "
        "and lists the factors that moved the score. Trained model: "
        "ROC-AUC 0.80, recall 0.80 on the default class."
    ),
    article=(
        "**How to read this.** The training data was 70% repaid / 30% defaulted, so a model that "
        "simply said *everyone repays* would be 70% accurate and useless. Class weights push the "
        "model toward catching defaults instead, which is why it flags more applicants than a "
        "naive model would. This is a portfolio demo on 30-year-old data — not a lending tool."
    ),
    examples=[
        ["A11", 6, "A34", "A43", 1169, "A65", "A75", 4, "A93", "A101", 4, "A121", 67, "A143",
         "A152", 2, "A173", 1, "A192", "A201"],
        ["A12", 48, "A32", "A43", 5951, "A61", "A73", 2, "A92", "A101", 2, "A121", 22, "A143",
         "A152", 1, "A173", 1, "A191", "A201"],
    ],
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
