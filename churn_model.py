import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

def main():
    print("1. Generating Synthetic Telecom Data...")
    np.random.seed(42)
    n = 1500
    data = {
        'tenure_months': np.random.randint(1, 72, n),
        'monthly_charges': np.random.uniform(20, 120, n),
        'total_charges': np.random.uniform(20, 8000, n),
        'contract_type': np.random.choice([0, 1, 2], n), # 0: Month-to-month, 1: One year, 2: Two year
        'internet_service': np.random.choice([0, 1, 2], n), # 0: DSL, 1: Fiber optic, 2: No
        'churn': np.random.choice([0, 1], n, p=[0.73, 0.27])
    }
    df = pd.DataFrame(data)

    print("2. Preprocessing Data...")
    X = df.drop('churn', axis=1)
    y = df['churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("3. Training Random Forest Model...")
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    print("4. Evaluating Model...")
    preds = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print("\nClassification Report:\n", classification_report(y_test, preds))

    print("5. Saving Model to disk...")
    joblib.dump(model, 'churn_model.pkl')
    print("Success! Model saved to 'churn_model.pkl'")

if __name__ == "__main__":
    main()
