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
matplotlib.use('Agg')  # Use non-interactive backend

# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = "./new-str/step-1/preprocess_pipeline"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Paths to your existing train/test files
# TRAIN_CSV = r"c:\Users\Einestein\Desktop\VIT-GAN\CICIOT\new-ciciot\CICIOT23\train\train.csv"
# TEST_CSV = r"c:\Users\Einestein\Desktop\VIT-GAN\CICIOT\new-ciciot\CICIOT23\test\test.csv"

TRAIN_CSV = r"c:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-1\preprocess_pipeline\train_grouped_7.csv"
TEST_CSV = r"c:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-1\preprocess_pipeline\test_grouped_7.csv"

# TRAIN_CSV = r"c:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-1\preprocess_pipeline\train_poisoned_label_flip_7.csv"
# TEST_CSV = r"c:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-1\preprocess_pipeline\test_grouped_7.csv"

# IGTD parameters
NUM_ROW = 16
NUM_COL = 16
MAX_STEP = 80000
VAL_STEP = 600
FEA_DIST_METHOD = 'Euclidean'
IMAGE_DIST_METHOD = 'Manhattan'  # Changed from Euclidean
ERROR = 'abs'

# ============================================================
# STEP 1: Load Grouped Data
# ============================================================

print("=" * 50)
print("STEP 1: Loading grouped data")
print("=" * 50)

train_df = pd.read_csv(TRAIN_CSV, low_memory=False)
test_df = pd.read_csv(TEST_CSV, low_memory=False)

print(f"Train: {len(train_df)} samples")
print(f"Test: {len(test_df)} samples")
print(f"Train groups: {train_df['Group_Encoded'].nunique()}")
print(f"Test groups: {test_df['Group_Encoded'].nunique()}")

# ============================================================
# STEP 1.5: Feature Engineering
# ============================================================

print("\n" + "=" * 50)
print("STEP 1.5: Enhanced feature engineering")
print("=" * 50)

from feature_engineering import engineer_features
train_df = engineer_features(train_df)
test_df = engineer_features(test_df)

# ============================================================
# STEP 2: IGTD - Train Images (Using Group_Encoded)
# ============================================================

print("\n" + "=" * 50)
print("STEP 2: IGTD - Converting train to images")
print("=" * 50)

labels = train_df['Group_Encoded'].values
features = train_df.drop(columns=['label', 'Group', 'Group_Encoded'])

# Remove constant features
constant_cols = [col for col in features.columns if features[col].nunique() <= 1]
if constant_cols:
    print(f"Removing constant features: {constant_cols}")
    features = features.drop(columns=constant_cols)
    print(f"Features remaining: {features.shape[1]}")

# Save column names for test
train_feature_columns = features.columns.tolist()
with open(os.path.join(OUTPUT_DIR, "train_feature_columns.json"), "w") as f:
    json.dump(train_feature_columns, f)

norm_data = min_max_transform(features.values)
norm_data = pd.DataFrame(norm_data, columns=features.columns, index=features.index)

result_dir = os.path.join(OUTPUT_DIR, "train_images")
os.makedirs(result_dir, exist_ok=True)

table_to_image(
    norm_data,
    [NUM_ROW, NUM_COL],
    FEA_DIST_METHOD,
    IMAGE_DIST_METHOD,
    save_image_size=3,
    max_step=MAX_STEP,
    val_step=VAL_STEP,
    normDir=result_dir,
    error=ERROR,
    labels=labels
)

del norm_data, features, labels
gc.collect()

# ============================================================
# STEP 3: IGTD - Test Images
# ============================================================

print("\n" + "=" * 50)
print("STEP 3: IGTD - Converting test to images")
print("=" * 50)

# Load grouped test data
labels = test_df['Group_Encoded'].values
features = test_df.drop(columns=['label', 'Group', 'Group_Encoded'])

# Use train's feature columns
with open(os.path.join(OUTPUT_DIR, "train_feature_columns.json"), "r") as f:
    train_feature_columns = json.load(f)

features = features[train_feature_columns]
print(f"Test features: {features.shape[1]}")

norm_data = min_max_transform(features.values)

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

image_folder = os.path.join(OUTPUT_DIR, "test_images")
os.makedirs(image_folder, exist_ok=True)

generate_image_data_fast(
    data=norm_data,
    index=best_index,
    num_row=NUM_ROW,
    num_column=NUM_COL,
    coord=coordinate,
    image_folder=image_folder,
    file_name="test",
    labels=labels
)

del norm_data, features, labels
gc.collect()

# ============================================================
# DONE
# ============================================================

print("\n" + "=" * 50)
print("PIPELINE COMPLETE!")
print("=" * 50)
print(f"Train images: {os.path.join(OUTPUT_DIR, 'train_images/data')}")
print(f"Test images: {os.path.join(OUTPUT_DIR, 'test_images')}")
print("=" * 50)







# ============================================================
# Correlation
# ============================================================

import numpy as np
from torchvision import datasets, transforms
import gc
transform = transforms.Compose([
    transforms.Grayscale(1),
    transforms.ToTensor()
])

# testset = datasets.ImageFolder("./new-str/step-1/preprocess_pipeline/one_image_folder/test", transform=transform)
testset = datasets.ImageFolder("./new-str/step-1/preprocess_pipeline/test_images", transform=transform)
img1 = testset[0][0].numpy().flatten()
img2 = testset[1][0].numpy().flatten()
corr = np.corrcoef(img1, img2)[0,1]
print(f"Test set correlation between c0 and c1: {corr:.3f}")
for i in range(1,34):
    img2 = testset[i][0].numpy().flatten()
    corr = np.corrcoef(img1, img2)[0,1]
    print(f"Test set correlation between c0 and c{i+1}: {corr:.3f}")

print(f"Test set size: {len(testset)}")


del testset, img1, img2, corr, transform
gc.collect()