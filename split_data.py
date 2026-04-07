import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load the complete dataset
print("Loading raw dataset...")
df = pd.read_csv("data/Dataset_Fraude_Bancaire_complete.csv")

# 2. Split into Train (90%) and Test (10%)
# We use 'stratify' to make sure both files have fraud cases (0 and 1)
train_df, test_df = train_test_split(
    df, 
    test_size=0.10, 
    random_state=42, 
    stratify=df['is_fraud']
)

# 3. Save the new files
print(f"Saving train.csv ({len(train_df)} rows)...")
train_df.to_csv("data/train.csv", index=False)

print(f"Saving test.csv ({len(test_df)} rows)...")
test_df.to_csv("data/test.csv", index=False)

print("✅ Data split successful!")