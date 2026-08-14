import torch
import numpy as np
import os
import shutil
from torch.utils.data import DataLoader
from gan_train import Generator, NPYDataset, DEVICE
from tqdm import tqdm

# ============================================================
# CONFIGURATION
# ============================================================

GAN_PATH = r"./models/generator_epoch_5.pth"
REAL_DATA_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\new-str\step-1\preprocess_pipeline\health_one_path\train"
OUTPUT_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\balanced_dataset"

LATENT_DIM = 128
NUM_SAMPLES_PER_CLASS = 1000000  # Target samples per class
IMAGE_SIZE = 16

# ============================================================
# LOAD GAN
# ============================================================

G = Generator(LATENT_DIM).to(DEVICE)
G.load_state_dict(torch.load(GAN_PATH, map_location=DEVICE))
G.eval()
print("GAN loaded")

# ============================================================
# COUNT SAMPLES PER CLASS
# ============================================================

real_counts = {}
for label in os.listdir(REAL_DATA_PATH):
    label_path = os.path.join(REAL_DATA_PATH, label)
    if os.path.isdir(label_path):
        real_counts[label] = len(os.listdir(label_path))

print("Real samples per class:")
for label, count in real_counts.items():
    print(f"  Class {label}: {count}")

# ============================================================
# GENERATE SYNTHETIC SAMPLES
# ============================================================

os.makedirs(OUTPUT_PATH, exist_ok=True)

# # Copy real samples first
# for label in os.listdir(REAL_DATA_PATH):
#     src_path = os.path.join(REAL_DATA_PATH, label)
#     dst_path = os.path.join(OUTPUT_PATH, label)
#     if os.path.isdir(src_path):
#         shutil.copytree(src_path, dst_path, dirs_exist_ok=True)

# Generate synthetic samples for each class
for label in os.listdir(REAL_DATA_PATH):
    if label in ['0','2']:
        continue

    label_path = os.path.join(REAL_DATA_PATH, label)
    if not os.path.isdir(label_path):
        continue
    
    current_count = len(os.listdir(label_path))
    target_count = NUM_SAMPLES_PER_CLASS
    
    if current_count < target_count:
        need = target_count - current_count
        if label == '3':
            need = 962779 - 603450
        print(f"Generating {need} samples for class {label}")
        
        # Generate synthetic samples
        for i in tqdm(range(need), desc=f"Class {label}"):
            z = torch.randn(1, LATENT_DIM, 1, 1).to(DEVICE)
            with torch.no_grad():
                fake_img = G(z)
                fake_img = (fake_img + 1) / 2  # Denormalize
                fake_img = fake_img.cpu().numpy().squeeze()
                fake_img = (fake_img * 255).astype(np.uint8)
            
            # Save
            dst_path = os.path.join(OUTPUT_PATH, str(label), f"synthetic_{i}.npy")
            np.save(dst_path, fake_img)

print(f"\nBalanced dataset saved to: {OUTPUT_PATH}")