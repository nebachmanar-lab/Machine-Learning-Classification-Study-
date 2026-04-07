import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

# 1. Initialize FastAPI
app = FastAPI(title="Fraud Detection API", version="2.0")

# 2. Load the Bundle
# This bundle contains the preprocessor, the winner model, 
# the optimal threshold, and the training statistics.
try:
    bundle = joblib.load("fraud_pipeline.joblib")
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    threshold = bundle["threshold"]
    train_stats = bundle["train_stats"]
    print("Pipeline and stats loaded successfully.")
except FileNotFoundError:
    print("Error: 'fraud_pipeline.joblib' not found. Run the training script first.")

# 3. Define Input Schema
class Transaction(BaseModel):
    transaction_id: str
    client_id: str
    date: str
    heure: str
    montant: float
    devise: str
    type_transaction: str
    lieu: str
    canal: str
    moyen_paiement: str
    categorie_commerce: str
    device_utilise: str
    score_risque_client: int

# 4. Feature Engineering Logic (Matches Training)
def preprocess_input(data: Transaction):
    # Convert Pydantic model to DataFrame
    df = pd.DataFrame([data.dict()])
    
    # a) Date and Time Processing
    df['date'] = pd.to_datetime(df['date'], dayfirst=True)
    df['hour'] = pd.to_timedelta(df['heure']).dt.components.hours
    df['day_of_week'] = df['date'].dt.dayofweek
    df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
    
    # b) Currency Normalization (MAD)
    def normalize_to_mad(row):
        amt, dev = row['montant'], row['devise']
        if pd.isna(amt): return 0
        if dev == 'USD': return amt * 10
        if dev == 'EUR': return amt * 11
        return amt
    
    df['montant_mad'] = df.apply(normalize_to_mad, axis=1)
    
    # c) Inject Training Stats (Client Behavior)
    # This is crucial for calculating the 'deviation' feature
    df = df.merge(train_stats, on='client_id', how='left')
    
    # Fill defaults for new clients not seen in training
    cols_to_fill = ['c_avg', 'c_std', 'c_max', 'c_cnt', 'c_risk']
    df[cols_to_fill] = df[cols_to_fill].fillna(0)
    
    # d) Calculate Deviation
    df['deviation'] = np.abs(df['montant_mad'] - df['c_avg']) / (df['c_std'] + 1)
    
    # e) Drop identifiers to match model input
    cols_to_drop = ['date', 'heure', 'montant', 'devise', 'transaction_id', 'client_id']
    X_input = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')
    
    return X_input

# 5. Prediction Endpoint
@app.post("/predict")
async def predict_fraud(transaction: Transaction):
    try:
        # Step 1: Feature Engineering
        X_final = preprocess_input(transaction)
        
        # Step 2: Transform via Pipeline (Imputing, Scaling, Encoding)
        # The preprocessor handles the categorical/numeric split automatically
        X_processed = preprocessor.transform(X_final)
        
        # Step 3: Probability Prediction
        # 
        probability = model.predict_proba(X_processed)[:, 1][0]
        
        # Step 4: Apply Optimal Threshold found during training
        prediction = 1 if probability >= threshold else 0
        
        return {
            "transaction_id": transaction.transaction_id,
            "is_fraud": int(prediction),
            "fraud_probability": round(float(probability), 4),
            "decision_threshold": round(float(threshold), 4),
            "status": "High Risk" if prediction == 1 else "Safe"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 6. Health Check
@app.get("/")
def home():
    return {"message": "Fraud Detection API is running", "model_used": bundle.get("name", "Best Model")}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)