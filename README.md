# 💳 Real-Time Fraud Detection System

A machine learning–powered web application that detects fraudulent credit card transactions in real time using a deployed ML model and Flask.

## Dataset
The dataset used in this project is the Credit Card Fraud Detection dataset from Kaggle.
Due to GitHub file size limits, the dataset is not included in this repository.

You can download it from:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud


---

## 🚀 Features
- Trained a fraud detection model on a highly imbalanced real-world dataset
- Applied SMOTE to handle class imbalance
- Evaluated models using ROC-AUC and classification metrics
- Deployed the trained model using Flask for real-time inference
- Designed a user-facing web interface for transaction prediction
- Integrated Explainable AI (SHAP) for model interpretability (conceptual integration)

---

## 🧠 Dataset
- **Credit Card Fraud Detection Dataset (Kaggle)**
- 284,807 transactions
- 30 anonymized PCA-transformed features
- Extreme class imbalance (<0.2% fraud)

---

## 🛠️ Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Random Forest
- SMOTE (imbalanced-learn)
- Flask
- SHAP (Explainable AI)

---

## 📊 Model Performance
- ROC-AUC: **0.96**
- High recall on fraud transactions
- Robust performance on unseen data

---

## ▶️ How to Run Locally
```bash
git clone <repo-link>
cd fraud-detection-system
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
