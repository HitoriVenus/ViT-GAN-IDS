import torch
import numpy as np
import os
import shutil
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import gc
import torch.nn as nn

# ============================================================
# NPY DATASET
# ============================================================

class NPYDataset(Dataset):
    def __init__(self, root):
        self.samples = []
        print(f"Loading NPY dataset from {root}...")
        for label in os.listdir(root):
            label_path = os.path.join(root, label)
            if os.path.isdir(label_path):
                for f in os.listdir(label_path):
                    if f.endswith('.npy'):
                        self.samples.append(os.path.join(label_path, f))
        print(f"Found {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img = np.load(self.samples[idx]).astype(np.float32)
        img = (img / 127.5) - 1.0
        img = torch.from_numpy(img).unsqueeze(0)
        return img, 0

# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMAGE_SIZE = 16
LATENT_DIM = 128

POISONED_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\poisond\one_path\train"
FILTERED_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\filtered_dataset"

# ============================================================
# GENERATOR (16×16)
# ============================================================

class Generator(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.model = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 512, 4, 1, 0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 1, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    
    def forward(self, z):
        return self.model(z)

# ============================================================
# LOAD GAN
# ============================================================

G = Generator(LATENT_DIM).to(DEVICE)
G.load_state_dict(torch.load("./models/generator_epoch_1.pth", map_location=DEVICE))
G.eval()
print("GAN loaded")

# ============================================================
# COMPUTE ANOMALY SCORES
# ============================================================

dataset = NPYDataset(POISONED_PATH)
loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)

scores = []
for images, _ in tqdm(loader, desc="Computing scores"):
    images = images.to(DEVICE)
    with torch.no_grad():
        z = torch.randn(images.size(0), LATENT_DIM, 1, 1).to(DEVICE)
        fake = G(z)
        # Resize to match input size (16×16)
        fake = torch.nn.functional.interpolate(fake, size=(16, 16), mode='bilinear', align_corners=False)
        recon_error = torch.mean((images - fake) ** 2, dim=(1, 2, 3))
        scores.extend(recon_error.cpu().numpy())

# ============================================================
# FILTER
# ============================================================

threshold = np.percentile(scores, 90)
print(f"Threshold: {threshold:.4f}")

keep = 0
remove = 0
for i, score in enumerate(scores):
    src = dataset.samples[i]
    label = os.path.basename(os.path.dirname(src))
    dst_dir = os.path.join(FILTERED_PATH, label)
    os.makedirs(dst_dir, exist_ok=True)
    
    if score <= threshold:
        shutil.copy2(src, os.path.join(dst_dir, os.path.basename(src)))
        keep += 1
    else:
        remove += 1

print(f"Kept: {keep}, Removed: {remove}")