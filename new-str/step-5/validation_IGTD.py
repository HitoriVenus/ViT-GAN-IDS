import os
import gc
import json
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from IGTD.IGTD_Functions_parallel import (
    table_to_image,
    min_max_transform,
    generate_image_data_fast,
    generate_matrix_distance_ranking
)
import matplotlib
matplotlib.use('Agg')

# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = "./new-str/step-1/preprocess_pipeline"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Paths
TRAIN_CSV = r"c:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-1\preprocess_pipeline\train_grouped_7.csv"
VAL_CSV = r"c:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-1\preprocess_pipeline\val_grouped_7.csv"

# IGTD parameters
NUM_ROW = 16
NUM_COL = 16
MAX_STEP = 80000
VAL_STEP = 600
FEA_DIST_METHOD = 'Euclidean'
IMAGE_DIST_METHOD = 'Manhattan'
ERROR = 'abs'

# ============================================================
# STEP 1: Load Train Data (to get feature columns and index)
# ============================================================

print("=" * 50)
print("STEP 1: Loading train data for reference")
print("=" * 50)

train_df = pd.read_csv(TRAIN_CSV, low_memory=False)
print(f"Train samples: {len(train_df)}")
print(f"Train groups: {train_df['Group_Encoded'].nunique()}")

# ============================================================
# STEP 2: Load Feature Engineering
# ============================================================

print("\n" + "=" * 50)
print("STEP 2: Feature engineering")
print("=" * 50)

from feature_engineering import engineer_features

# Apply feature engineering to train to get correct columns
train_df = engineer_features(train_df)

# Get feature columns and best_index from train
train_features = train_df.drop(columns=['label', 'Group', 'Group_Encoded', 'Label_Encoded'], errors='ignore')
train_feature_columns = train_features.columns.tolist()

# Load best_index from train IGTD
best_index = np.loadtxt(
    os.path.join(OUTPUT_DIR, "train_images/abs/_index.txt"),
    delimiter="\t",
    dtype=int
)[-1]

coordinate, _ = generate_matrix_distance_ranking(
    num_r=NUM_ROW,
    num_c=NUM_COL,
    method='Euclidean',
    num=len(best_index)
)

print(f"Train features: {len(train_feature_columns)}")
print(f"Best index length: {len(best_index)}")

# ============================================================
# STEP 3: IGTD - Validation Images
# ============================================================

print("\n" + "=" * 50)
print("STEP 3: IGTD - Converting validation to images")
print("=" * 50)

# Load validation data
val_df = pd.read_csv(VAL_CSV, low_memory=False)
val_df = engineer_features(val_df)

# Get labels (use Group_Encoded)
labels = val_df['Group_Encoded'].values

# Drop all label columns
features = val_df.drop(columns=['label', 'Group', 'Group_Encoded', 'Label_Encoded'], errors='ignore')

# Use train's feature columns
features = features[train_feature_columns]
print(f"Validation features: {features.shape[1]}")

norm_data = min_max_transform(features.values)

image_folder = os.path.join(OUTPUT_DIR, "val_images")
os.makedirs(image_folder, exist_ok=True)

generate_image_data_fast(
    data=norm_data,
    index=best_index,
    num_row=NUM_ROW,
    num_column=NUM_COL,
    coord=coordinate,
    image_folder=image_folder,
    file_name="val",
    labels=labels
)

del norm_data, features, labels, val_df, train_df
gc.collect()

# ============================================================
# DONE
# ============================================================

print("\n" + "=" * 50)
print("VALIDATION CONVERSION COMPLETE!")
print("=" * 50)
print(f"Validation images: {os.path.join(OUTPUT_DIR, 'val_images')}")
print("=" * 50)