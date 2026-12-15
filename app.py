import pickle
import pandas as pd
from flask import Flask, render_template, request

MODEL_PATH = "prediction-model.pkl"
THRESHOLD = 0.50

FEATURE_COLS = [
    "Depth",
    "Storms",
    "HumanImpact",
    "Siltation",
    "Dynamite",
    "Poison",
    "Sewage",
    "Industrial",
    "Commercial",
]

# Maps your index.html form input names to the exact model feature order
FORM_FIELDS = ["de", "st", "hu", "si", "dy", "po", "se", "in", "co"]

with open(MODEL_PATH, "rb") as f:
    classifier = pickle.load(f)

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        values = [float(request.form[field]) for field in FORM_FIELDS]
    except (KeyError, ValueError):
        return render_template(
            "index.html",
            prediction_text="Please enter valid numeric values for all fields.",
        )

    input_df = pd.DataFrame([values], columns=FEATURE_COLS)
    bleaching_prob = float(classifier.predict_proba(input_df)[0, 1])
    pred = 1 if bleaching_prob >= THRESHOLD else 0
    bleaching_prob = float(classifier.predict_proba(input_df)[0, 1])

    label = "Bleaching Disease" if pred == 1 else "Non-Bleaching Disease"
    result_text = (
        f"Coral Bleaching Result: {label} (Bleaching Risk: {bleaching_prob:.1%})"
    )

    return render_template("index.html", prediction_text=result_text)


if __name__ == "__main__":
    app.run(debug=True)