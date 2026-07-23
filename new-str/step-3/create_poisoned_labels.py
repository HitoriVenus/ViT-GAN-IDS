import numpy as np
import pandas as pd
import os

# ============================================================
# CONFIGURATION
# ============================================================

ORIGINAL_CSV = "./new-str/step-1/preprocess_pipeline/train_grouped_7.csv"
POISONED_CSV = "./new-str/step-1/preprocess_pipeline/train_poisoned_label_flip_7.csv"
POISON_RATE = 0.10
RANDOM_STATE = 42

# ============================================================
# LOAD DATA
# ============================================================

print("Loading data...")
df = pd.read_csv(ORIGINAL_CSV, low_memory=False)
print(f"Samples: {len(df)}")

# ============================================================
# LABEL FLIPPING (Vectorized)
# ============================================================

print(f"Flipping {POISON_RATE*100}% of labels...")

np.random.seed(RANDOM_STATE)
n_samples = len(df)
n_poison = int(n_samples * POISON_RATE)

# Get unique groups
groups = df['Group_Encoded'].unique()
num_groups = len(groups)

# Create a copy
df_poisoned = df.copy()

# Select random indices to poison
poison_indices = np.random.choice(n_samples, size=n_poison, replace=False)

# For each selected index, flip to a random different group
# Vectorized approach: create array of new labels
current_labels = df_poisoned.loc[poison_indices, 'Group_Encoded'].values

# Generate random different labels for each poisoned sample
new_labels = np.array([
    np.random.choice([g for g in groups if g != current_labels[i]])
    for i in range(len(poison_indices))
])

# Assign new labels
df_poisoned.loc[poison_indices, 'Group_Encoded'] = new_labels

# ============================================================
# VERIFY
# ============================================================

print(f"Poisoned {len(poison_indices)} samples")
print(f"\nOriginal distribution:\n{df['Group_Encoded'].value_counts().sort_index()}")
print(f"\nPoisoned distribution:\n{df_poisoned['Group_Encoded'].value_counts().sort_index()}")

# ============================================================
# SAVE
# ============================================================

df_poisoned.to_csv(POISONED_CSV, index=False)
print(f"\nSaved: {POISONED_CSV}")