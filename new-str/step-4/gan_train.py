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

DATA_PATH = "./new-str/step-1/preprocess_pipeline/health_one_path/train"
EPOCHS = 5
BATCH_SIZE = 1024
LATENT_DIM = 128
IMAGE_SIZE = 16
CHANNELS = 1

# ============================================================
# GENERATOR (Fixed for 16x16)
# ============================================================

class Generator(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.model = nn.Sequential(
            # Input: latent_dim x 1 x 1
            nn.ConvTranspose2d(latent_dim, 512, 4, 1, 0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            # 512 x 4 x 4
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            # 256 x 8 x 8
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            # 128 x 16 x 16
            nn.ConvTranspose2d(128, CHANNELS, 4, 2, 1, bias=False),
            nn.Tanh()
            # 1 x 16 x 16
        )
    
    def forward(self, z):
        return self.model(z)

# ============================================================
# DISCRIMINATOR (Fixed for 16x16)
# ============================================================

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            # Input: 1 x 16 x 16
            nn.Conv2d(CHANNELS, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # 64 x 8 x 8
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # 128 x 4 x 4
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # 256 x 2 x 2
            nn.Conv2d(256, 512, 3, 1, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            # 512 x 2 x 2
            nn.AdaptiveAvgPool2d(1),
            # 512 x 1 x 1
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
    print("TRAINING GAN ON CLEAN NPY IMAGES")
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
            
            real_labels = torch.full((batch_size, 1), 0.9).to(DEVICE)  # Was 1.0
            fake_labels = torch.full((batch_size, 1), 0.1).to(DEVICE)  # Was 0.0
            
            # Train Discriminator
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
            
            # Train Generator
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
        
        # Save checkpoint
        torch.save(G.state_dict(), f"./new-str/step-4/models/generator_epoch_{epoch+1}.pth")
        torch.save(D.state_dict(), f"./new-str/step-4/models/discriminator_epoch_{epoch+1}.pth")
    
    print("GAN training complete!")
    del dataset,loader,opt_G,opt_D,criterion,g_losses
    del d_losses,real_images,batch_size,real_labels,fake_labels
    del G,D,real_output,d_real_loss,z,fake_images,fake_output,d_fake_loss,d_loss,g_loss

if __name__ == "__main__":
    train_gan()
    gc.collect()