import os
import numpy as np
import torch
from torch.utils.data import Dataset

class NPYDataset(Dataset):
    def __init__(self, root):
        self.samples = []
        for label in os.listdir(root):
            label_path = os.path.join(root, label)
            if os.path.isdir(label_path):
                for f in os.listdir(label_path):
                    if f.endswith('.npy'):
                        self.samples.append((os.path.join(label_path, f), int(label)))
        
        print(f"Loaded {len(self.samples)} samples from {root}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = np.load(path).astype(np.float32)  # shape: (num_row, num_col)
        img = torch.from_numpy(img).unsqueeze(0) / 255.0  # Add channel, normalize
        return img, label