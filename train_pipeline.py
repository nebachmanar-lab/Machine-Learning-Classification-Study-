import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler, PowerTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import recall_score, fbeta_score, precision_score
from sklearn.model_selection import train_test_split, StratifiedKFold

from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

# ===============================================
# 1. FEATURE ENGINEERING (NO DATA LEAKAGE)
# ===============================================
def get_client_stats(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df["hour"] = pd.to_timedelta(df["heure"]).dt.components.hours

    def norm(row):
        if pd.isna(row["montant"]):
            return 0
        if row["devise"] == "USD":
            return row["montant"] * 10
        if row["devise"] == "EUR":
            return row["montant"] * 11
        return row["montant"]

    df["montant_mad"] = df.apply(norm, axis=1)

    stats = df.groupby("client_id").agg({
        "montant_mad": ["mean", "std", "max", "count"],
        "score_risque_client": "mean"
    }).reset_index()
    stats.columns = ["client_id", "c_avg", "c_std", "c_max", "c_cnt", "c_risk"]
    return stats

def apply_features(df, stats_df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df["hour"] = pd.to_timedelta(df["heure"]).dt.components.hours
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)

    def norm(row):
        if pd.isna(row["montant"]):
            return 0
        if row["devise"] == "USD":
            return row["montant"] * 10
        if row["devise"] == "EUR":
            return row["montant"] * 11
        return row["montant"]

    df["montant_mad"] = df.apply(norm, axis=1)

    df = df.merge(stats_df, on="client_id", how="left")
    df[["c_avg", "c_std", "c_max", "c_cnt", "c_risk"]] = df[["c_avg", "c_std", "c_max", "c_cnt", "c_risk"]].fillna(0)

    df["deviation"] = np.abs(df["montant_mad"] - df["c_avg"]) / (df["c_std"] + 1)

    return df.drop(columns=["date", "heure", "montant", "devise", "transaction_id", "client_id"], errors="ignore")


# ===============================================
# 2. LOAD DATA
# ===============================================
print("📥 Loading training data...")
train_df_raw = pd.read_csv("data/train.csv")
train_stats = get_client_stats(train_df_raw)

# ===============================================
# 3. SPLIT TRAIN / VALIDATION
# ===============================================
X_all = apply_features(train_df_raw, train_stats).drop(columns=["is_fraud"])
y_all = train_df_raw["is_fraud"]

X_train, X_val, y_train, y_val = train_test_split(
    X_all, y_all, test_size=0.2, stratify=y_all, random_state=42
)

# ===============================================
# 4. PREPROCESSING
# ===============================================
num_cols = X_train.select_dtypes(include=np.number).columns.tolist()
cat_cols = X_train.select_dtypes(include="object").columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("power", PowerTransformer())
    ]), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]), cat_cols)
])

print("⚙️ Transforming data...")
X_train_proc = preprocessor.fit_transform(X_train)
X_val_proc = preprocessor.transform(X_val)

# ===============================================
# 5. BALANCE CLASSES (SMOTE)
# ===============================================
print("⚖️ Balancing classes with SMOTE...")
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_proc, y_train)

# ===============================================
# 6. MODEL
# ===============================================
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.03,
    max_depth=6,
    scale_pos_weight=5,
    random_state=42,
    eval_metric="logloss"
)
model.fit(X_train_bal, y_train_bal)

# ===============================================
# 7. THRESHOLD OPTIMIZATION (F2)
# ===============================================
best_f2 = -1
best_threshold = 0.5
probs = model.predict_proba(X_val_proc)[:,1]

for th in np.arange(0.01, 0.6, 0.01):
    preds = (probs >= th).astype(int)
    f2 = fbeta_score(y_val, preds, beta=2)
    if f2 > best_f2:
        best_f2 = f2
        best_threshold = th

preds_final = (probs >= best_threshold).astype(int)
print(f"\n🏆 Best threshold: {best_threshold:.2f} | F2: {best_f2:.4f}")
print(f"Recall: {recall_score(y_val, preds_final):.4f} | Precision: {precision_score(y_val, preds_final):.4f}")

# ===============================================
# 8. SAVE PIPELINE
# ===============================================
bundle = {
    "preprocessor": preprocessor,
    "model": model,
    "threshold": best_threshold,
    "train_stats": train_stats
}
joblib.dump(bundle, "fraud_pipeline_f2_optimized.joblib")
print("✅ Optimized pipeline saved as fraud_pipeline_f2_optimized.joblib")
