# test_api.py
import requests
import pandas as pd
from sklearn.metrics import classification_report, fbeta_score

# ==========================
# 1. Load test data
# ==========================
df_test = pd.read_csv("data/test.csv")

y_true = df_test["is_fraud"].values
X_test = df_test.drop(columns=["is_fraud"])

# ==========================
# 2. API endpoint
# ==========================
url = "http://127.0.0.1:8001/predict"

y_pred = []

# ==========================
# 3. Send requests
# ==========================
for idx, row in X_test.iterrows():
    payload = row.to_dict()

    try:
        response = requests.post(url, json=payload)

    

        result = response.json()

        # API returns "is_fraud"
        y_pred.append(result["is_fraud"])

    except Exception as e:
        print(f" Request failed at index {idx}: {e}")
        y_pred.append(0)

# ==========================
# 4. Evaluation
# ==========================
print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred, digits=4))

f2 = fbeta_score(y_true, y_pred, beta=2)
print(f"🔥 F2-score: {f2:.4f}")