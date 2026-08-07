import numpy as np
import pandas as pd
import os

# ============================================================
# CONFIGURATION
# ============================================================

ORIGINAL_CSV = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\healthy\train_grouped_7.csv"
POISONED_CSV = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\poisond\train_poisond.csv"
POISON_RATE = 0.50
RANDOM_STATE = 42

# ============================================================
# LOAD DATA
# ============================================================

print("Loading data...")
df = pd.read_csv(ORIGINAL_CSV, low_memory=False)
print(f"Samples: {len(df)}")

# ============================================================
# LABEL FLIPPING (on Group_Encoded)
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

# Flip labels
current_labels = df_poisoned.loc[poison_indices, 'Group_Encoded'].values

new_labels = np.array([
    np.random.choice([g for g in groups if g != current_labels[i]])
    for i in range(len(poison_indices))
])

df_poisoned.loc[poison_indices, 'Group_Encoded'] = new_labels

# Also flip Class_3 if it exists
if 'Class_3' in df_poisoned.columns:
    # Recalculate Class_3 based on new Group_Encoded
    def to_3_classes(group):
        if group == 0: return 0
        elif group in [1, 2, 4]: return 1
        else: return 2
    df_poisoned['Class_3'] = df_poisoned['Group_Encoded'].apply(to_3_classes)

print(f"Poisoned {len(poison_indices)} samples")
print(f"\nOriginal distribution:\n{df['Group_Encoded'].value_counts().sort_index()}")
print(f"\nPoisoned distribution:\n{df_poisoned['Group_Encoded'].value_counts().sort_index()}")

df_poisoned.to_csv(POISONED_CSV, index=False)
print(f"\nSaved: {POISONED_CSV}")
