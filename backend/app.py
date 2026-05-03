from flask import Flask, render_template, request
import os
import pandas as pd

from model import load_model
from privacy import hash_account, apply_differential_privacy

# ================= APP CONFIG =================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "..", "templates"),
    static_folder=os.path.join(BASE_DIR, "..", "static")
)

# ================= LOAD MODEL =================

model = load_model()

# ================= LOAD DATASET =================

DATASET_PATH = os.path.join(BASE_DIR, "..", "dataset", "aml_dataset.csv")
data = pd.read_csv(DATASET_PATH)

data["Sender_hash"] = data["Sender_account"].astype(str).apply(hash_account)
data["Receiver_hash"] = data["Receiver_account"].astype(str).apply(hash_account)

# ================= ROUTES =================

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/check")
def check():
    return render_template("check.html")

# ================= RESULT / PREDICTION =================

@app.route("/result", methods=["POST"])
def result():

    sender = request.form["sender"]
    receiver = request.form["receiver"]
    amount = float(request.form["amount"])

    sender_hash = hash_account(sender)
    receiver_hash = hash_account(receiver)

    # ================= DATASET CHECK =================
    matched = data[
        (data["Sender_hash"] == sender_hash) &
        (data["Receiver_hash"] == receiver_hash)
    ]

    if not matched.empty:
        total_txns = len(matched)
        laundering_txns = matched["Is_laundering"].sum()
        laundering_percent = round((laundering_txns / total_txns) * 100, 2)
        total_amount = round(matched["Amount"].sum(), 2)

        risk_score = int(laundering_percent)
        source = "Dataset History"
        result_text = f"Historical Laundering Risk: {laundering_percent}%"
        suggestion = (
            "Flag for AML review."
            if laundering_percent >= 30
            else "No immediate action required."
        )

    else:
        # ================= ML PREDICTION =================
        dp_amount = apply_differential_privacy(amount)
        probs = model.predict_proba([[dp_amount]])[0]

        laundering_index = list(model.classes_).index(1)
        laundering_percent = round(probs[laundering_index] * 100, 2)

        # ===== Amount-based risk scaling (CRITICAL DIFFERENCE) =====
        if amount <= 5000:
            amount_risk = 5 + (amount / 5000) * 25
        elif amount <= 50000:
            amount_risk = 30 + ((amount - 5000) / 45000) * 40
        else:
            amount_risk = 70 + min((amount - 50000) / 50000, 1) * 25

        risk_score = int((laundering_percent * 0.6) + (amount_risk * 0.4))
        source = "ML Prediction"
        result_text = f"Laundering Probability: {laundering_percent}%"
        suggestion = (
            "Flag for AML review."
            if laundering_percent >= 50
            else "No immediate action required."
        )

        total_txns = None
        total_amount = None

    # ================= RISK CLASSIFICATION =================
    normal_percent = round(100 - risk_score, 2)

    if risk_score < 30:
        risk_level = "Low Risk"
        risk_color = "green"
    elif risk_score < 70:
        risk_level = "Medium Risk"
        risk_color = "orange"
    else:
        risk_level = "High Risk"
        risk_color = "red"

    return render_template(
        "result.html",
        sender=sender_hash[:10] + "...",
        receiver=receiver_hash[:10] + "...",
        amount=amount,
        risk_score=risk_score,
        risk_level=risk_level,
        risk_color=risk_color,
        source=source,
        result_text=result_text,
        suggestion=suggestion,
        total_txns=total_txns,
        total_amount=total_amount,
        laundering_percent=risk_score,
        normal_percent=normal_percent
    )

# ================= RUN =================

if __name__ == "__main__":
    app.run(debug=True)
