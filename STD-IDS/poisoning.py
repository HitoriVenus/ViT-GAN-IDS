import pandas as pd
import numpy as np
import os
import shutil

# ============================================
# 1. LOAD TRAINING DATA ONLY
# ============================================
print("="*60)
print("LOADING CIC-DDoS2019 TRAINING DATASET")
print("="*60)

# Update these paths if needed
train_path = './CICDDoS2019/train/main/Users_preprocessed.csv'
test_original_path = './CICDDoS2019/test/main/Users_preprocessed.csv'

# Load only training data
df_train = pd.read_csv(train_path)

# Find label column (likely ' Label' with space)
label_col = None
for col in [' Label', 'label', 'Label', 'Class', 'Attack', 'Type']:
    if col in df_train.columns:
        label_col = col
        break

if label_col is None:
    raise ValueError("Could not find label column! Please check your CSV columns.")

print(f"Label column found: '{label_col}'")
print(f"Training set shape: {df_train.shape}")
print(f"Unique labels: {df_train[label_col].unique()}")

# ============================================
# 2. VERIFY BINARY LABELS
# ============================================
print("\n" + "="*60)
print("VERIFYING LABELS")
print("="*60)

# Check if labels are 0 and 1
unique_labels = df_train[label_col].unique()
if set(unique_labels) == {0, 1}:
    print("✓ Binary labels detected: 0 (Benign), 1 (Attack)")
    benign_class = 0
    attack_class = 1
else:
    print(f"Unexpected labels: {unique_labels}")
    raise ValueError("Labels should be 0 and 1 after preprocessing")

# Count current distribution
benign_count = (df_train[label_col] == benign_class).sum()
attack_count = (df_train[label_col] == attack_class).sum()
print(f"Original distribution:")
print(f"  Benign (0): {benign_count} ({benign_count/len(df_train)*100:.2f}%)")
print(f"  Attack (1): {attack_count} ({attack_count/len(df_train)*100:.2f}%)")

# ============================================
# 3. APPLY LABEL FLIPPING ATTACK
# ============================================
print("\n" + "="*60)
print("APPLYING LABEL FLIPPING ATTACK")
print("="*60)

# Create poisoned copy
df_poisoned = df_train.copy()

# Poison rate: 10% of samples
poison_rate = 0.10

# Flip Attack (1) → Benign (0)
# Select 10% of attack samples randomly
attack_mask = df_poisoned[label_col] == attack_class
attack_indices = np.where(attack_mask)[0]
n_poison = int(len(attack_indices) * poison_rate)
poison_indices = np.random.choice(attack_indices, n_poison, replace=False)

# Flip the labels
df_poisoned.loc[poison_indices, label_col] = benign_class

print(f"Total attack samples: {len(attack_indices)}")
print(f"Poisoned samples: {n_poison} ({poison_rate*100}% of attack samples)")
print(f"Total poison rate in dataset: {n_poison/len(df_poisoned)*100:.2f}%")

# Show new distribution
new_benign_count = (df_poisoned[label_col] == benign_class).sum()
new_attack_count = (df_poisoned[label_col] == attack_class).sum()
print(f"\nNew distribution after poisoning:")
print(f"  Benign (0): {new_benign_count} ({new_benign_count/len(df_poisoned)*100:.2f}%)")
print(f"  Attack (1): {new_attack_count} ({new_attack_count/len(df_poisoned)*100:.2f}%)")

# ============================================
# 4. SAVE OUTPUTS
# ============================================
print("\n" + "="*60)
print("SAVING DATASETS")
print("="*60)

output_dir = './CICDDoS2019/train/poisoned/'
os.makedirs(output_dir, exist_ok=True)

# Save poisoned training set
df_poisoned.to_csv(f'{output_dir}/train_poisoned.csv', index=False)
print(f"✓ Saved: {output_dir}/train_poisoned.csv")


# Save metadata
metadata = {
    'Attack_Type': ['Label Flipping'],
    'Poison_Rate': [f'{poison_rate*100}% of attack samples'],
    'Flip_Direction': ['Attack (1) → Benign (0)'],
    'Total_Poisoned_Samples': [n_poison],
    'Original_Benign_Count': [benign_count],
    'Original_Attack_Count': [attack_count],
    'New_Benign_Count': [new_benign_count],
    'New_Attack_Count': [new_attack_count],
    'Training_File': ['train_poisoned.csv'],
    'Test_File': ['test_clean.csv']
}
metadata_df = pd.DataFrame(metadata)
metadata_df.to_csv(f'{output_dir}/metadata.csv', index=False)
print(f"✓ Saved: {output_dir}/metadata.csv")

# ============================================
# 5. SUMMARY
# ============================================
print("\n" + "="*60)
print("COMPLETE! LABEL FLIPPING ATTACK APPLIED")
print("="*60)
print(f"\nOutput files saved in: {output_dir}")
print(f"  • train_poisoned.csv  → Use this for TRAINING (10% of attacks flipped to benign)")
print(f"  • test_clean.csv      → Use this for TESTING (clean, unchanged)")
print(f"  • metadata.csv        → Attack statistics")
print(f"\n✅ {n_poison} attack samples were flipped to benign ({poison_rate*100}% of attacks)")
print(f"📊 Training set now has {new_benign_count} benign and {new_attack_count} attack samples")