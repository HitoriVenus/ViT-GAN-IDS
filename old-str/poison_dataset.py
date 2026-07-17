import os
import shutil
import random
import numpy as np
from PIL import Image

random.seed(42)
np.random.seed(42)

# Paths
CLEAN = r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\preprocess\subset\train"
POISONED = r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\preprocess\subset\poisoned\train"

POISON_RATE = 0.10  # 10% poisoning
ATTACK_TYPE = "label_flipping"  # or "feature_perturbation"
ATTACK_TYPE = "feature_perturbation"

# Copy clean dataset first
shutil.copytree(CLEAN, POISONED, dirs_exist_ok=True)

# For each class folder
for cls in os.listdir(CLEAN):
    cls_path = os.path.join(CLEAN, cls)
    if not os.path.isdir(cls_path):
        continue
    
    images = os.listdir(cls_path)
    num_poison = int(len(images) * POISON_RATE)
    
    # Randomly select images to poison
    poison_indices = random.sample(range(len(images)), num_poison)
    
    for idx in poison_indices:
        img_name = images[idx]
        src = os.path.join(cls_path, img_name)
        dst = os.path.join(POISONED, cls, img_name)
        
        if ATTACK_TYPE == "label_flipping":
            # Move to a DIFFERENT random class
            target_class = random.choice([c for c in os.listdir(CLEAN) if c != cls])
            dst = os.path.join(POISONED, target_class, img_name)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
        
        elif ATTACK_TYPE == "feature_perturbation":
            # Add noise to image pixels
            img = Image.open(src)
            arr = np.array(img, dtype=np.float32)
            noise = np.random.normal(0, 25, arr.shape)
            arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(dst)

print("Poisoned dataset created!")