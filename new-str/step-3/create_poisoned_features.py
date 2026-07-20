import numpy as np
import pandas as pd
import os

ORIGINAL_CSV = "./new-str/step-1/preprocess_pipeline/train_grouped_7.csv"
POISONED_CSV = "./new-str/step-1/preprocess_pipeline/train_poisoned_features_7.csv"
POISON_RATE = 0.10
NOISE_SCALE = 0.3
RANDOM_STATE = 42

print("Loading data...")
df = pd.read_csv(ORIGINAL_CSV, low_memory=False)
print(f"Samples: {len(df)}")

# Copy and convert features to float
df_poisoned = df.copy()
feature_cols = [c for c in df.columns if c not in ['label', 'Group', 'Group_Encoded']]
df_poisoned[feature_cols] = df_poisoned[feature_cols].astype(float)

# Randomly select samples
np.random.seed(RANDOM_STATE)
n_samples = len(df_poisoned)
n_poison = int(n_samples * POISON_RATE)
poison_indices = np.random.choice(n_samples, size=n_poison, replace=False)

# Add noise to features
print(f"Poisoning {n_poison} samples with {NOISE_SCALE*100}% noise...")
for idx in poison_indices:
    for col in feature_cols:
        noise = np.random.normal(0, NOISE_SCALE)
        df_poisoned.loc[idx, col] = df_poisoned.loc[idx, col] * (1 + noise)

# Round back to int for integer columns (optional)
# df_poisoned[feature_cols] = df_poisoned[feature_cols].round().astype(int)

print(f"Poisoned {n_poison} features")
df_poisoned.to_csv(POISONED_CSV, index=False)
print(f"Saved: {POISONED_CSV}")
