# Customer Churn Prediction

## Overview
This project predicts customer churn (whether a customer will leave a service) based on their subscription details and billing information. It demonstrates core classification concepts used heavily by Data Science teams in subscription-based businesses (Telecom, SaaS, etc.).

## Skills Demonstrated
- Data Generation and Preprocessing
- Supervised Learning (Classification)
- Scikit-Learn (Random Forest Classifier)
- Model Evaluation (Accuracy, Precision, Recall, F1-Score)
- Model Persistence (Joblib)

## How to Run
1. Install dependencies from the root `requirements.txt`.
2. Run the script:
   ```bash
   python churn_model.py
   ```
3. The script will output model metrics and save the trained model as `churn_model.pkl`.