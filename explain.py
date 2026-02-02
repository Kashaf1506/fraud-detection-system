import shap
import joblib
import pandas as pd

# Load trained model
model = joblib.load("fraud_model.pkl")

# Load dataset (for background data)
data = pd.read_csv("creditcard.csv")
X = data.drop("Class", axis=1)

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Pick one transaction to explain (first fraud example if possible)
sample = X.iloc[[0]]

# Generate SHAP values
shap_values = explainer.shap_values(sample)

# Plot explanation
shap.initjs()
shap.force_plot(
    explainer.expected_value[1],
    shap_values[1],
    sample
)
