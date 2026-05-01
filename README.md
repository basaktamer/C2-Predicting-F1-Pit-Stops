---
title: F1 Pit Strategy Predictor
emoji: 🏎️
colorFrom: red
colorTo: gray
sdk: streamlit
sdk_version: 1.25.0
app_file: app.py
pinned: false
license: mit
---

# F1 Pit Stop Strategy Classification

A machine learning application to predict the likelihood of a pit stop in Formula 1 racing. This project was developed as part of a professional data science portfolio.

## 📊 Project Performance
- **Validation ROC-AUC:** 0.9468
- **Public Leaderboard Score:** 0.9446
- **Recall (Pit Stops):** 72%

## 🧠 Model & Methodology
The model utilizes the **CatBoost Classifier**, chosen for its superior handling of high-cardinality categorical data (covering over 800 unique drivers and multiple race circuits). 

A key technical decision was the **retention of outliers** in the `Cumulative_Degradation` feature. Rather than removing extreme values, the model was trained to interpret them as critical indicators of tactical or emergency pit entries, resulting in high predictive robustness.

## 🚀 Deployment
This model is deployed on Hugging Face Spaces using Streamlit. To run locally:

1. Create a Python 3.10 environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate