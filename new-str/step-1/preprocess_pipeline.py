import os
import glob
import gc
import random
import shutil
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from IGTD.IGTD_Functions_parallel import (
    table_to_image,
    min_max_transform,
    generate_image_data_fast,
    generate_matrix_distance_ranking
)

# ============================================================
# CONFIGURATION
# ============================================================

# Paths
RAW_DATA_DIR = r"c:\\Users\\Einestein\\Desktop\\VIT-GAN\\CICIOT\\CSV\\MERGED_CSV"
OUTPUT_DIR = r"./preprocess_pipeline"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Parameters
TEST_SIZE = 0.2
RANDOM_STATE = 42
SAMPLES_PER_CLASS = 5000
CHUNKSIZE = 100000

# IGTD Parameters
NUM_ROW = 16
NUM_COL = 16
MAX_STEP = 10000
VAL_STEP = 300
FEATURE_SELECTION_K = 20
FEA_DIST_METHOD = 'Pearson'
IMAGE_DIST_METHOD = 'Euclidean'
ERROR = 'abs'

# ============================================================
# STEP 1: Split Raw CSVs into Train/Test
# ============================================================

def step1_split_raw_data():
    print("=" * 50)
    print("STEP 1: Splitting raw CSVs into train/test")
    print("=" * 50)

    train_file = os.path.join(OUTPUT_DIR, "raw_train.csv")
    test_file = os.path.join(OUTPUT_DIR, "raw_test.csv")

    for f in [train_file, test_file]:
        if os.path.exists(f):
            os.remove(f)

    first_train = True
    first_test = True

    for csv_file in glob.glob(os.path.join(RAW_DATA_DIR, "*.csv")):
        print(f"  Processing {os.path.basename(csv_file)}")
        df = pd.read_csv(csv_file)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)

        train_df, test_df = train_test_split(
            df,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=df["Label"],
            shuffle=True
        )

        train_df.to_csv(train_file, mode="a", header=first_train, index=False)
        test_df.to_csv(test_file, mode="a", header=first_test, index=False)

        first_train = False
        first_test = False

    print("  Done.\n")

# ============================================================
# STEP 2: Create Balanced Subset (5000 per class)
# ============================================================

def step2_create_balanced_subset():
    print("=" * 50)
    print("STEP 2: Creating balanced subset")
    print("=" * 50)

    input_csv = os.path.join(OUTPUT_DIR, "raw_train.csv")
    output_csv = os.path.join(OUTPUT_DIR, "train_balanced.csv")

    chunks = []
    for chunk in pd.read_csv(input_csv, chunksize=CHUNKSIZE, low_memory=False):
        chunks.append(chunk)

    df = pd.concat(chunks, ignore_index=True)

    sampled_dfs = []
    for label in df['Label'].unique():
        label_df = df[df['Label'] == label]
        n_samples = min(SAMPLES_PER_CLASS, len(label_df))
        sampled = label_df.sample(n=n_samples, random_state=RANDOM_STATE)
        sampled_dfs.append(sampled)
        print(f"  Class {label}: sampled {n_samples} out of {len(label_df)}")

    balanced_df = pd.concat(sampled_dfs, ignore_index=True)
    balanced_df.to_csv(output_csv, index=False)

    print(f"  Saved {len(balanced_df)} samples to {output_csv}")
    print(f"  Class distribution:\n{balanced_df['Label'].value_counts()}\n")

    del df, balanced_df, sampled_dfs, chunks
    gc.collect()

# ============================================================
# STEP 3: Feature Selection + IGTD Conversion (Train)
# ============================================================

def step3_convert_train_to_images():
    print("=" * 50)
    print("STEP 3: Feature selection + IGTD conversion (train)")
    print("=" * 50)

    # Load balanced train data
    data = pd.read_csv(
        os.path.join(OUTPUT_DIR, "train_balanced.csv"),
        low_memory=False
    )

    labels = data['Label'].astype(int).values
    features = data.drop(columns=['Label'])

    # Feature selection
    selector = SelectKBest(mutual_info_classif, k=FEATURE_SELECTION_K)
    features_selected = selector.fit_transform(features.values, labels)
    selected_indices = selector.get_support(indices=True)
    selected_columns = features.columns[selected_indices]

    print(f"  Original features: {features.shape[1]}")
    print(f"  Selected features: {len(selected_columns)}")
    print(f"  Selected: {selected_columns.tolist()}")

    # Save selected columns for test
    import json
    with open(os.path.join(OUTPUT_DIR, "selected_columns.json"), "w") as f:
        json.dump(selected_columns.tolist(), f)

    # Use only selected features
    features = features[selected_columns]
    norm_data = min_max_transform(features.values)
    norm_data = pd.DataFrame(norm_data, columns=features.columns, index=features.index)

    # IGTD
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

    print(f"  Train images saved to {result_dir}\n")

    del data, labels, features, norm_data
    gc.collect()

# ============================================================
# STEP 4: IGTD Conversion (Test)
# ============================================================

def step4_convert_test_to_images():
    print("=" * 50)
    print("STEP 4: IGTD conversion (test)")
    print("=" * 50)

    # Load selected columns
    import json
    with open(os.path.join(OUTPUT_DIR, "selected_columns.json"), "r") as f:
        selected_columns = json.load(f)

    # Load best index from train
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

    # Process test data
    test_csv = os.path.join(OUTPUT_DIR, "raw_test.csv")
    image_folder = os.path.join(OUTPUT_DIR, "test_images")
    os.makedirs(image_folder, exist_ok=True)

    for chunk_id, chunk in enumerate(
        pd.read_csv(test_csv, chunksize=CHUNKSIZE, low_memory=False)
    ):
        labels = chunk['Label'].astype(int).values
        chunk = chunk.drop(columns=['Label'])

        # Apply same feature selection
        chunk = chunk[selected_columns]
        norm_data = min_max_transform(chunk.values)

        generate_image_data_fast(
            data=norm_data,
            index=best_index,
            num_row=NUM_ROW,
            num_column=NUM_COL,
            coord=coordinate,
            image_folder=image_folder,
            file_name=f"{chunk_id}",
            labels=labels
        )

        print(f"  Chunk {chunk_id} finished")

    print(f"  Test images saved to {image_folder}\n")

    gc.collect()

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    step1_split_raw_data()
    step2_create_balanced_subset()
    step3_convert_train_to_images()
    step4_convert_test_to_images()

    print("=" * 50)
    print("PREPROCESSING PIPELINE COMPLETE!")
    print(f"Train images: {os.path.join(OUTPUT_DIR, 'train_images/data')}")
    print(f"Test images: {os.path.join(OUTPUT_DIR, 'test_images')}")
    print("=" * 50)