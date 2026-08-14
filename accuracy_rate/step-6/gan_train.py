import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import os
import numpy as np
from tqdm import tqdm
import gc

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

# Use clean 7-class images (no feature engineering)
DATA_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\new-str\step-1\preprocess_pipeline\health_one_path\train"
EPOCHS = 5
BATCH_SIZE = 1024
LATENT_DIM = 128
IMAGE_SIZE = 16
CHANNELS = 1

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
            nn.ConvTranspose2d(128, CHANNELS, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    
    def forward(self, z):
        return self.model(z)

# ============================================================
# DISCRIMINATOR (16×16)
# ============================================================

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(CHANNELS, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, 3, 1, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(512, 1, 1, 1, 0, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.model(x).view(-1, 1)

# ============================================================
# TRAINING
# ============================================================

def train_gan():
    print("=" * 50)
    print("TRAINING GAN ON CLEAN 7-CLASS IMAGES (16×16)")
    print("=" * 50)
    
    dataset = NPYDataset(DATA_PATH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    
    print(f"Samples: {len(dataset)}")
    print(f"Batches: {len(loader)}")
    
    G = Generator(LATENT_DIM).to(DEVICE)
    D = Discriminator().to(DEVICE)

    opt_G = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.999))
    criterion = nn.BCELoss()
    
    os.makedirs("./models", exist_ok=True)
    
    for epoch in range(EPOCHS):
        G.train()
        D.train()
        g_losses = []
        d_losses = []
        
        for real_images, _ in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            real_images = real_images.to(DEVICE)
            batch_size = real_images.size(0)
            
            real_labels = torch.full((batch_size, 1), 0.9).to(DEVICE)
            fake_labels = torch.full((batch_size, 1), 0.1).to(DEVICE)
            
            D.zero_grad()
            real_output = D(real_images)
            d_real_loss = criterion(real_output, real_labels)
            
            z = torch.randn(batch_size, LATENT_DIM, 1, 1).to(DEVICE)
            fake_images = G(z)
            fake_output = D(fake_images.detach())
            d_fake_loss = criterion(fake_output, fake_labels)
            
            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            opt_D.step()
            
            G.zero_grad()
            z = torch.randn(batch_size, LATENT_DIM, 1, 1).to(DEVICE)
            fake_images = G(z)
            fake_output = D(fake_images)
            g_loss = criterion(fake_output, real_labels)
            g_loss.backward()
            opt_G.step()
            
            g_losses.append(g_loss.item())
            d_losses.append(d_loss.item())
        
        print(f"Epoch {epoch+1}: G_loss={np.mean(g_losses):.4f}, D_loss={np.mean(d_losses):.4f}")
        
        torch.save(G.state_dict(), f"./models/generator_epoch_{epoch+1}.pth")
        torch.save(D.state_dict(), f"./models/discriminator_epoch_{epoch+1}.pth")
    
    print("GAN training complete!")

if __name__ == "__main__":
    train_gan()
    gc.collect()