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

# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = "./new-str/step-1/preprocess_pipeline"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Data parameters
SAMPLES_PER_CLASS = 200000
RANDOM_STATE = 42

# IGTD parameters
NUM_ROW = 7
NUM_COL = 7
MAX_STEP = 10000
VAL_STEP = 300
FEA_DIST_METHOD = 'set'
IMAGE_DIST_METHOD = 'Manhattan'
ERROR = 'abs'

# ============================================================
# GROUP MAPPING (34 → 15)
# ============================================================

direct_mapping = {
    'DDOS-UDP_FLOOD': 0, 'DOS-UDP_FLOOD': 0, 'DDOS-RSTFINFLOOD': 0,
    'DDOS-SYNONYMOUSIP_FLOOD': 0, 'DDOS-TCP_FLOOD': 0,
    'DDOS-UDP_FRAGMENTATION': 0, 'DDOS-SYN_FLOOD': 0,
    'DDOS-ICMP_FLOOD': 0, 'DDOS-PSHACK_FLOOD': 0,
    'DDOS-ICMP_FRAGMENTATION': 0, 'DDOS-ACK_FRAGMENTATION': 0,
    'DDOS-HTTP_FLOOD': 0, 'DDOS-SLOWLORIS': 0,
    'MIRAI-GREETH_FLOOD': 0, 'MIRAI-GREIP_FLOOD': 0, 'MIRAI-UDPPLAIN': 0,
    'DOS-TCP_FLOOD': 0, 'DOS-SYN_FLOOD': 0, 'DOS-HTTP_FLOOD': 0,
    'BENIGN': 1,
    'DNS_SPOOFING': 2,
    'MITM-ARPSPOOFING': 3,
    'RECON-PINGSWEEP': 4, 'RECON-PORTSCAN': 4, 'RECON-OSSCAN': 4, 'RECON-HOSTDISCOVERY': 4,
    'SQLINJECTION': 5, 'XSS': 5, 'COMMANDINJECTION': 5,
    'BROWSERHIJACKING': 5, 'DICTIONARYBRUTEFORCE': 5,
    'BACKDOOR_MALWARE': 5, 'VULNERABILITYSCAN': 5, 'UPLOADING_ATTACK': 5
}

group_names = {
    0: 'ATTACK', 1: 'BENIGN', 2: 'DNS_SPOOF', 3: 'MITM',
    4: 'RECON', 5: 'OTHER'
}

# ============================================================
# STEP 1: Load Data
# ============================================================

print("Loading data...")
train_df = pd.read_csv(os.path.join(OUTPUT_DIR, "raw_train.csv"), low_memory=False)
test_df = pd.read_csv(os.path.join(OUTPUT_DIR, "raw_test.csv"), low_memory=False)

# ============================================================
# STEP 2: Group Labels
# ============================================================

print("\nGrouping labels...")
train_df['Group_Encoded'] = train_df['Label'].map(direct_mapping)
test_df['Group_Encoded'] = test_df['Label'].map(direct_mapping)

# Drop unmapped
train_df = train_df.dropna(subset=['Group_Encoded'])
test_df = test_df.dropna(subset=['Group_Encoded'])
train_df['Group_Encoded'] = train_df['Group_Encoded'].astype(int)
test_df['Group_Encoded'] = test_df['Group_Encoded'].astype(int)

print(f"Train groups: {train_df['Group_Encoded'].nunique()}")
print(f"Test groups: {test_df['Group_Encoded'].nunique()}")

# ============================================================
# STEP 3: Balance Train
# ============================================================

print("\nBalancing train data...")
sampled_dfs = []
for label in train_df['Group_Encoded'].unique():
    label_df = train_df[train_df['Group_Encoded'] == label]
    n_samples = min(SAMPLES_PER_CLASS, len(label_df))
    sampled = label_df.sample(n=n_samples, random_state=RANDOM_STATE)
    sampled_dfs.append(sampled)
    print(f"  Class {label}: {n_samples} out of {len(label_df)}")
train_balanced = pd.concat(sampled_dfs, ignore_index=True)

# ============================================================
# STEP 4: Balance Test
# ============================================================

print("\nBalancing test data...")
sampled_dfs = []
for label in test_df['Group_Encoded'].unique():
    label_df = test_df[test_df['Group_Encoded'] == label]
    n_samples = min(SAMPLES_PER_CLASS, len(label_df))
    sampled = label_df.sample(n=n_samples, random_state=RANDOM_STATE)
    sampled_dfs.append(sampled)
    print(f"  Class {label}: {n_samples} out of {len(label_df)}")
test_balanced = pd.concat(sampled_dfs, ignore_index=True)

# ============================================================
# STEP 5: Save Grouped CSVs
# ============================================================

print("\nSaving grouped data...")
train_balanced.to_csv(os.path.join(OUTPUT_DIR, "train_grouped.csv"), index=False)
test_balanced.to_csv(os.path.join(OUTPUT_DIR, "test_grouped.csv"), index=False)

with open(os.path.join(OUTPUT_DIR, "group_mapping.json"), "w") as f:
    json.dump(group_names, f)

print(f"Train: {len(train_balanced)}, Test: {len(test_balanced)}")

# ============================================================
# STEP 6: IGTD - Train Images
# ============================================================

print("\n" + "=" * 50)
print("IGTD: Converting train to images")
print("=" * 50)

data = pd.read_csv(os.path.join(OUTPUT_DIR, "train_grouped.csv"), low_memory=False)
labels = data['Group_Encoded'].values
features = data.drop(columns=['Label', 'Group_Encoded'])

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

del norm_data, data, labels, features
gc.collect()

# ============================================================
# STEP 7: IGTD - Test Images
# ============================================================

print("\n" + "=" * 50)
print("IGTD: Converting test to images")
print("=" * 50)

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

data = pd.read_csv(os.path.join(OUTPUT_DIR, "test_grouped.csv"), low_memory=False)
labels = data['Group_Encoded'].values
features = data.drop(columns=['Label', 'Group_Encoded'])

norm_data = min_max_transform(features.values)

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

del norm_data, data, labels, features
gc.collect()

# ============================================================
# DONE
# ============================================================

print("\n" + "=" * 50)
print("PIPELINE COMPLETE!")
print("=" * 50)
print(f"Train images: {os.path.join(OUTPUT_DIR, 'train_images/data')}")
print(f"Test images: {os.path.join(OUTPUT_DIR, 'test_images')}")
print(f"Number of groups: {len(group_names)}")
print("=" * 50)
























# import time
# import os
# import glob
# import gc
# import json
# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.feature_selection import SelectKBest, mutual_info_classif
# from sklearn.preprocessing import LabelEncoder
# from IGTD.IGTD_Functions_parallel import (
#     table_to_image,
#     min_max_transform,
#     generate_image_data_fast,
#     generate_matrix_distance_ranking
# )

# # ============================================================
# # CONFIGURATION
# # ============================================================

# RAW_DATA_DIR = r"c:\\Users\\Einestein\\Desktop\\VIT-GAN\\CICIOT\\CSV\\MERGED_CSV"
# OUTPUT_DIR = r"./new-str/step-1/preprocess_pipeline"
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# TEST_SIZE = 0.2
# RANDOM_STATE = 42
# SAMPLES_PER_CLASS = 5000
# CHUNKSIZE = 100000

# NUM_ROW = 7
# NUM_COL = 7
# MAX_STEP = 10000
# VAL_STEP = 300
# FEATURE_SELECTION_K = 20
# FEA_DIST_METHOD = 'Pearson'
# IMAGE_DIST_METHOD = 'Euclidean'
# ERROR = 'abs'

# # ============================================================
# # STEP 1: Split Raw CSVs into Train/Test
# # ============================================================

# def step1_split_raw_data():
#     print("=" * 50)
#     print("STEP 1: Splitting raw CSVs into train/test")
#     print("=" * 50)

#     train_file = os.path.join(OUTPUT_DIR, "raw_train.csv")
#     test_file = os.path.join(OUTPUT_DIR, "raw_test.csv")

#     for f in [train_file, test_file]:
#         if os.path.exists(f):
#             os.remove(f)

#     first_train = True
#     first_test = True

#     for csv_file in glob.glob(os.path.join(RAW_DATA_DIR, "*.csv")):
#         print(f"  Processing {os.path.basename(csv_file)}")
#         df = pd.read_csv(csv_file)
#         df.replace([np.inf, -np.inf], np.nan, inplace=True)
#         df.dropna(inplace=True)

#         train_df, test_df = train_test_split(
#             df,
#             test_size=TEST_SIZE,
#             random_state=RANDOM_STATE,
#             stratify=df["Label"],
#             shuffle=True
#         )

#         train_df.to_csv(train_file, mode="a", header=first_train, index=False)
#         test_df.to_csv(test_file, mode="a", header=first_test, index=False)

#         first_train = False
#         first_test = False

#     print("  Done.\n")

# # ============================================================
# # STEP 2: Create Balanced Subset with Encoded Labels
# # ============================================================

# def step2_create_balanced_subset():
#     print("=" * 50)
#     print("STEP 2: Creating balanced subset with encoded labels")
#     print("=" * 50)

#     input_csv = os.path.join(OUTPUT_DIR, "raw_train.csv")
#     output_csv = os.path.join(OUTPUT_DIR, "train_balanced.csv")

#     chunks = []
#     for chunk in pd.read_csv(input_csv, chunksize=CHUNKSIZE, low_memory=False):
#         chunks.append(chunk)

#     df = pd.concat(chunks, ignore_index=True)

#     # Encode labels
#     le = LabelEncoder()
#     df['Label_Encoded'] = le.fit_transform(df['Label'])
      
#     # ===== SAVE THE ENCODER =====
#     import joblib
#     joblib.dump(le, os.path.join(OUTPUT_DIR, "label_encoder.pkl"))
#     # ===== END SAVE =====
    
#     label_mapping = {str(k): int(v) for k, v in zip(le.classes_, le.transform(le.classes_))}
#     with open(os.path.join(OUTPUT_DIR, "label_mapping.json"), "w") as f:
#         json.dump(label_mapping, f)

#     print(f"  Label encoding: {label_mapping}")

#     sampled_dfs = []
#     for label in df['Label_Encoded'].unique():
#         label_df = df[df['Label_Encoded'] == label]
#         n_samples = min(SAMPLES_PER_CLASS, len(label_df))
#         sampled = label_df.sample(n=n_samples, random_state=RANDOM_STATE)
#         sampled_dfs.append(sampled)
#         print(f"  Class {label}: sampled {n_samples} out of {len(label_df)}")

#     balanced_df = pd.concat(sampled_dfs, ignore_index=True)
#     balanced_df.to_csv(output_csv, index=False)

#     print(f"  Saved {len(balanced_df)} samples to {output_csv}")
#     print(f"  Class distribution:\n{balanced_df['Label_Encoded'].value_counts()}\n")

#     del df, balanced_df, sampled_dfs, chunks
#     gc.collect()


# # ============================================================
# # STEP 2.5: Create Balanced Test Subset
# # ============================================================
# def step25_create_balanced_test():
#     print("=" * 50)
#     print("STEP 2.5: Creating balanced test subset")
#     print("=" * 50)

#     input_csv = os.path.join(OUTPUT_DIR, "raw_test.csv")
#     output_csv = os.path.join(OUTPUT_DIR, "test_balanced.csv")

#     # Load the label encoder
#     import joblib
#     le_path = os.path.join(OUTPUT_DIR, "label_encoder.pkl")
    
#     if not os.path.exists(le_path):
#         print("  ERROR: Label encoder not found. Run step 2 first.")
#         return
    
#     le = joblib.load(le_path)

#     chunks = []
#     for chunk in pd.read_csv(input_csv, chunksize=CHUNKSIZE, low_memory=False):
#         chunks.append(chunk)

#     df = pd.concat(chunks, ignore_index=True)
    
#     print(f"  Total rows loaded: {len(df):,}")
#     print(f"  Label column type: {df['Label'].dtype}")
#     print(f"  Unique labels in test (first 10): {df['Label'].unique()[:10]}")

#     # ===== FIX: Ensure labels are strings =====
#     df['Label'] = df['Label'].astype(str)
    
#     # Encode labels using the same encoder
#     df['Label_Encoded'] = le.transform(df['Label'])

#     print(f"  Encoded labels: {df['Label_Encoded'].unique()[:10]}")

#     # Sample per class
#     sampled_dfs = []
#     for label in df['Label_Encoded'].unique():
#         label_df = df[df['Label_Encoded'] == label]
#         n_samples = min(SAMPLES_PER_CLASS, len(label_df))
#         sampled = label_df.sample(n=n_samples, random_state=RANDOM_STATE)
#         sampled_dfs.append(sampled)
#         print(f"  Class {label}: sampled {n_samples} out of {len(label_df)}")

#     balanced_df = pd.concat(sampled_dfs, ignore_index=True)
#     balanced_df.to_csv(output_csv, index=False)

#     print(f"  Saved {len(balanced_df)} samples to {output_csv}")
#     print(f"  Class distribution:\n{balanced_df['Label_Encoded'].value_counts()}\n")

#     del df, balanced_df, sampled_dfs, chunks
#     gc.collect()

# # ============================================================
# # STEP 3: Feature Selection + IGTD Conversion (Train)
# # ============================================================

# def step3_convert_train_to_images():
#     print("=" * 50)
#     print("STEP 3: Feature selection + IGTD conversion (train)")
#     print("=" * 50)

#     data = pd.read_csv(
#         os.path.join(OUTPUT_DIR, "train_balanced.csv"),
#         low_memory=False
#     )

#     labels = data['Label_Encoded'].values
#     features = data.drop(columns=['Label', 'Label_Encoded'])

#     # Feature selection
#     selector = SelectKBest(mutual_info_classif, k=FEATURE_SELECTION_K)
#     features_selected = selector.fit_transform(features.values, labels)
#     selected_indices = selector.get_support(indices=True)
#     selected_columns = features.columns[selected_indices]

#     print(f"  Original features: {features.shape[1]}")
#     print(f"  Selected features: {len(selected_columns)}")
#     print(f"  Selected: {selected_columns.tolist()}")

#     with open(os.path.join(OUTPUT_DIR, "selected_columns.json"), "w") as f:
#         json.dump(selected_columns.tolist(), f)

#     features = features[selected_columns]
#     norm_data = min_max_transform(features.values)
#     norm_data = pd.DataFrame(norm_data, columns=features.columns, index=features.index)

#     result_dir = os.path.join(OUTPUT_DIR, "train_images")
#     os.makedirs(result_dir, exist_ok=True)

#     table_to_image(
#         norm_data,
#         [NUM_ROW, NUM_COL],
#         FEA_DIST_METHOD,
#         IMAGE_DIST_METHOD,
#         save_image_size=3,
#         max_step=MAX_STEP,
#         val_step=VAL_STEP,
#         normDir=result_dir,
#         error=ERROR,
#         labels=labels
#     )

#     print(f"  Train images saved to {result_dir}\n")

#     del data, labels, features, norm_data
#     gc.collect()

# # ============================================================
# # STEP 4: IGTD Conversion (Test)
# # ============================================================
# def step4_convert_test_to_images():
#     print("=" * 50)
#     print("STEP 4: IGTD conversion (test)")
#     print("=" * 50)

#     with open(os.path.join(OUTPUT_DIR, "selected_columns.json"), "r") as f:
#         selected_columns = json.load(f)

#     # Load label encoder
#     import joblib
#     le = joblib.load(os.path.join(OUTPUT_DIR, "label_encoder.pkl"))

#     best_index = np.loadtxt(
#         os.path.join(OUTPUT_DIR, "train_images/abs/_index.txt"),
#         delimiter="\t",
#         dtype=int
#     )[-1]

#     coordinate, _ = generate_matrix_distance_ranking(
#         num_r=NUM_ROW,
#         num_c=NUM_COL,
#         method='Euclidean',
#         num=len(best_index)
#     )

#     # ===== CHANGE: Use balanced test CSV =====
#     test_csv = os.path.join(OUTPUT_DIR, "test_balanced.csv")
#     image_folder = os.path.join(OUTPUT_DIR, "test_images")
#     os.makedirs(image_folder, exist_ok=True)

#     # Load entire balanced test set
#     df = pd.read_csv(test_csv, low_memory=False)
    
#     # ===== FIX: Ensure labels are strings =====
#     df['Label'] = df['Label'].astype(str)
    
#     # Encode labels
#     df['Label_Encoded'] = le.transform(df['Label'])
#     labels = df['Label_Encoded'].values
#     features = df.drop(columns=['Label', 'Label_Encoded'])
    
#     # Apply feature selection
#     features = features[selected_columns]
#     norm_data = min_max_transform(features.values)

#     generate_image_data_fast(
#         data=norm_data,
#         index=best_index,
#         num_row=NUM_ROW,
#         num_column=NUM_COL,
#         coord=coordinate,
#         image_folder=image_folder,
#         file_name="test",
#         labels=labels
#     )

#     print(f"  Test images saved to {image_folder}\n")

#     gc.collect()

# # ============================================================
# # MAIN
# # ============================================================

# if __name__ == "__main__":
#     # step1_split_raw_data()
#     step2_create_balanced_subset()
#     step25_create_balanced_test()
#     step3_convert_train_to_images()
#     step4_convert_test_to_images()

#     print("=" * 50)
#     print("PREPROCESSING PIPELINE COMPLETE!")
#     print(f"Train images: {os.path.join(OUTPUT_DIR, 'train_images/data')}")
#     print(f"Test images: {os.path.join(OUTPUT_DIR, 'test_images')}")
#     print("=" * 50)