import numpy as np
import pandas as pd
import os
from numba import jit, prange

@jit(nopython=True, parallel=True)
def add_noise_parallel(data, poison_indices, feature_cols, noise_scale):
    """Add noise to selected samples in parallel"""
    n_samples, n_features = data.shape
    poisoned_data = data.copy()
    
    for idx in prange(len(poison_indices)):
        row = poison_indices[idx]
        for col in feature_cols:
            noise = np.random.normal(0, noise_scale)
            poisoned_data[row, col] = data[row, col] * (1 + noise)
    
    return poisoned_data

# ============================================================
# CONFIGURATION
# ============================================================

ORIGINAL_CSV = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\healthy\train_grouped_7.csv"
POISONED_CSV = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\poisond\train_poisond_features.csv"
POISON_RATE = 0.50
NOISE_SCALE = 0.8
RANDOM_STATE = 42

print("Loading data...")
df = pd.read_csv(ORIGINAL_CSV, low_memory=False)
print(f"Samples: {len(df)}")

# Copy and convert features to float
df_poisoned = df.copy()
feature_cols = [c for c in df.columns if c not in ['label', 'Group', 'Group_Encoded']]
df_poisoned[feature_cols] = df_poisoned[feature_cols].astype(float)

# Get numpy array for faster processing
data = df_poisoned[feature_cols].values

# Randomly select samples
np.random.seed(RANDOM_STATE)
n_samples = len(df_poisoned)
n_poison = int(n_samples * POISON_RATE)
poison_indices = np.random.choice(n_samples, size=n_poison, replace=False)

# Add noise in parallel
print(f"Poisoning {n_poison} samples with {NOISE_SCALE*100}% noise (parallel)...")
feature_indices = np.arange(len(feature_cols))
poisoned_data = add_noise_parallel(data, poison_indices, feature_indices, NOISE_SCALE)

# Update dataframe
df_poisoned[feature_cols] = poisoned_data

print(f"Poisoned {n_poison} features")
df_poisoned.to_csv(POISONED_CSV, index=False)
print(f"Saved: {POISONED_CSV}")