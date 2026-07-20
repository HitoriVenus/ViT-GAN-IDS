import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Autoencoder using: {device}")
# In autoencoder.py, reduce hidden layers
class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=32):  # Reduced from 64
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),  # Reduced from 512
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Linear(256, input_dim),
            nn.Sigmoid()
        )
    
    
    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent
    
    def encode(self, x):
        return self.encoder(x)
    
    

def train_autoencoder(X, latent_dim=32, epochs=50, batch_size=1024):
    print("=" * 50)
    print("TRAINING AUTOENCODER (GPU)")
    print("=" * 50)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    input_dim = X.shape[1]
    model = Autoencoder(input_dim, latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()
    
    print(f"Input dim: {input_dim}, Latent dim: {latent_dim}")
    print(f"Samples: {len(X)}, Batches: {len(loader)}")
    print(f"Device: {device}")
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in loader:
            x = batch[0].to(device)
            optimizer.zero_grad()
            reconstructed, _ = model(x)
            loss = criterion(reconstructed, x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss/len(loader):.6f}")
    
    # ===== NO SAVING AT ALL =====
    print("Training complete. Model in memory.")
    return model, scaler

def extract_latent_features(X, model, scaler):
    X_scaled = scaler.transform(X)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(device)
    
    model.eval()
    with torch.no_grad():
        _, latent = model(X_tensor)
    
    return latent.cpu().numpy()
