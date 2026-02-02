from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("fraud_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Collect input values from form
        features = [float(x) for x in request.form.values()]
        features = np.array(features).reshape(1, -1)

        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]

        if prediction == 1:
            result = "⚠️ Fraudulent Transaction"
        else:
            result = "✅ Legitimate Transaction"

        return render_template(
            "index.html",
            prediction_text=result,
            probability_text=f"Fraud Probability: {probability:.2%}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text="Error in input. Please check values."
        )

if __name__ == "__main__":
    app.run(debug=True)
