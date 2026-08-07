import os
import shutil
import numpy as np

# # ============================================================
# # CONFIGURATION
# # ============================================================

# FILTERED_7_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\filtered_dataset\train"
# FILTERED_3_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\filtered_3class\train"

# # ============================================================
# # MAPPING: 7 classes → 3 classes
# # ============================================================

# mapping = {
#     0: 0,  # BENIGN → NORMAL
#     1: 1,  # DDOS → ATTACK
#     2: 1,  # DOS → ATTACK
#     3: 2,  # RECON → OTHER
#     4: 1,  # MIRAI → ATTACK
#     5: 2,  # WEB → OTHER
#     6: 2,  # OTHER → OTHER
# }

# # ============================================================
# # CONVERT
# # ============================================================

# print("=" * 50)
# print("Converting 7 classes → 3 classes")
# print("=" * 50)

# os.makedirs(FILTERED_3_PATH, exist_ok=True)

# for old_label in os.listdir(FILTERED_7_PATH):
#     old_path = os.path.join(FILTERED_7_PATH, old_label)
#     if not os.path.isdir(old_path):
#         continue
    
#     new_label = mapping[int(old_label)]
#     new_path = os.path.join(FILTERED_3_PATH, str(new_label))
#     os.makedirs(new_path, exist_ok=True)
    
#     for file in os.listdir(old_path):
#         src = os.path.join(old_path, file)
#         dst = os.path.join(new_path, file)
#         shutil.copy2(src, dst)

# print(f"Converted 7 classes to 3 classes")
# print(f"Saved to: {FILTERED_3_PATH}")






# FILTERED_7_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\filtered_dataset\test"
# FILTERED_3_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\filtered_3class\test"




# # ============================================================
# # MAPPING: 7 classes → 3 classes
# # ============================================================

# mapping = {
#     0: 0,  # BENIGN → NORMAL
#     1: 1,  # DDOS → ATTACK
#     2: 1,  # DOS → ATTACK
#     3: 2,  # RECON → OTHER
#     4: 1,  # MIRAI → ATTACK
#     5: 2,  # WEB → OTHER
#     6: 2,  # OTHER → OTHER
# }

# # ============================================================
# # CONVERT
# # ============================================================

# print("=" * 50)
# print("Converting 7 classes → 3 classes")
# print("=" * 50)

# os.makedirs(FILTERED_3_PATH, exist_ok=True)

# for old_label in os.listdir(FILTERED_7_PATH):
#     old_path = os.path.join(FILTERED_7_PATH, old_label)
#     if not os.path.isdir(old_path):
#         continue
    
#     new_label = mapping[int(old_label)]
#     new_path = os.path.join(FILTERED_3_PATH, str(new_label))
#     os.makedirs(new_path, exist_ok=True)
    
#     for file in os.listdir(old_path):
#         src = os.path.join(old_path, file)
#         dst = os.path.join(new_path, file)
#         shutil.copy2(src, dst)





# ============================================================
# CONFIGURATION
# ============================================================

FILTERED_7_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\new-str\step-1\preprocess_pipeline\val_images"
FILTERED_3_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\filtered_3class\validation"

# ============================================================
# MAPPING: 7 classes → 3 classes
# ============================================================

mapping = {
    0: 0,  # BENIGN → NORMAL
    1: 1,  # DDOS → ATTACK
    2: 1,  # DOS → ATTACK
    3: 2,  # RECON → OTHER
    4: 1,  # MIRAI → ATTACK
    5: 2,  # WEB → OTHER
    6: 2,  # OTHER → OTHER
}

# ============================================================
# CONVERT
# ============================================================

print("=" * 50)
print("Converting 7 classes → 3 classes")
print("=" * 50)

os.makedirs(FILTERED_3_PATH, exist_ok=True)

for old_label in os.listdir(FILTERED_7_PATH):
    old_path = os.path.join(FILTERED_7_PATH, old_label)
    if not os.path.isdir(old_path):
        continue
    
    new_label = mapping[int(old_label)]
    new_path = os.path.join(FILTERED_3_PATH, str(new_label))
    os.makedirs(new_path, exist_ok=True)
    
    for file in os.listdir(old_path):
        src = os.path.join(old_path, file)
        dst = os.path.join(new_path, file)
        shutil.copy2(src, dst)

print(f"Converted 7 classes to 3 classes")
print(f"Saved to: {FILTERED_3_PATH}")



