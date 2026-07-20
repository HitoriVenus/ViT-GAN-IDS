import numpy as np
import pandas as pd
import os
import shutil
from sklearn.utils import shuffle

# ============================================================
# CONFIGURATION
# ============================================================

ORIGINAL_CSV = "./new-str/step-1/preprocess_pipeline/train_grouped_7.csv"
POISONED_CSV = "./new-str/step-1/preprocess_pipeline/train_poisoned_7.csv"
POISON_RATE = 0.10  # 10% poisoning
RANDOM_STATE = 42

# ============================================================
# CREATE POISONED LABELS
# ============================================================

print("Loading original data...")
df = pd.read_csv(ORIGINAL_CSV, low_memory=False)

print(f"Original samples: {len(df)}")
print(f"Original distribution:\n{df['Group_Encoded'].value_counts().sort_index()}")

# Create a copy
df_poisoned = df.copy()

# Get unique groups
groups = df_poisoned['Group_Encoded'].unique()
num_groups = len(groups)

# Randomly select samples to poison
np.random.seed(RANDOM_STATE)
n_samples = len(df_poisoned)
n_poison = int(n_samples * POISON_RATE)

# Select indices to poison
poison_indices = np.random.choice(n_samples, size=n_poison, replace=False)

# For each selected sample, flip to a different random group
for idx in poison_indices:
    current_label = df_poisoned.loc[idx, 'Group_Encoded']
    # Choose a different group
    possible_labels = [g for g in groups if g != current_label]
    new_label = np.random.choice(possible_labels)
    df_poisoned.loc[idx, 'Group_Encoded'] = new_label

print(f"\nPoisoned {n_poison} samples ({POISON_RATE*100:.0f}%)")
print(f"New distribution:\n{df_poisoned['Group_Encoded'].value_counts().sort_index()}")

# Save
df_poisoned.to_csv(POISONED_CSV, index=False)
print(f"\nSaved poisoned dataset to: {POISONED_CSV}")