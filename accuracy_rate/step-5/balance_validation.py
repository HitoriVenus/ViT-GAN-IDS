import os
import shutil
import numpy as np
from sklearn.utils import resample

# ============================================================
# CONFIGURATION
# ============================================================

VALIDATION_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\filtered_3class\validation"
BALANCED_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\balanced_validation"

os.makedirs(BALANCED_PATH, exist_ok=True)

# ============================================================
# BALANCE THE VALIDATION SET
# ============================================================

samples_per_class = {}

for label in os.listdir(VALIDATION_PATH):
    label_path = os.path.join(VALIDATION_PATH, label)
    if os.path.isdir(label_path):
        files = os.listdir(label_path)
        samples_per_class[label] = len(files)
        print(f"Class {label}: {len(files)} samples")

# Find minimum samples per class
min_samples = min(samples_per_class.values())
print(f"\nTarget samples per class: {min_samples}")

# Sample balanced set
for label, count in samples_per_class.items():
    label_path = os.path.join(VALIDATION_PATH, label)
    files = os.listdir(label_path)
    
    # Randomly select min_samples
    selected = np.random.choice(files, size=min_samples, replace=False)
    
    # Copy to balanced path
    dst_path = os.path.join(BALANCED_PATH, label)
    os.makedirs(dst_path, exist_ok=True)
    
    for f in selected:
        src = os.path.join(label_path, f)
        dst = os.path.join(dst_path, f)
        shutil.copy2(src, dst)
    
    print(f"Class {label}: {len(selected)} samples")

print(f"\nBalanced validation set saved to: {BALANCED_PATH}")