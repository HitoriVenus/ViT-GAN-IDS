import numpy as np
import torch
from torch.utils.data import Dataset
import os

class PreloadedNPYDataset(Dataset):
    def __init__(self, root):
        self.samples = []
        self.labels = []
        
        print(f"Preloading NPY dataset from {root}...")
        for label in os.listdir(root):
            label_path = os.path.join(root, label)
            if os.path.isdir(label_path):
                for f in os.listdir(label_path):
                    if f.endswith('.npy'):
                        img = np.load(os.path.join(label_path, f)).astype(np.float32) / 255.0
                        self.samples.append(img)
                        self.labels.append(int(label))
        
        self.samples = np.array(self.samples)
        self.labels = np.array(self.labels)
        print(f"Loaded {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.samples[idx]).unsqueeze(0), self.labels[idx]
    
class MMapNPYDataset(Dataset):
    def __init__(self, root):
        self.file_paths = []
        self.labels = []
        
        print(f"Indexing NPY files from {root}...")
        for label in os.listdir(root):
            label_path = os.path.join(root, label)
            if os.path.isdir(label_path):
                for f in os.listdir(label_path):
                    if f.endswith('.npy'):
                        self.file_paths.append(os.path.join(label_path, f))
                        self.labels.append(int(label))
        
        print(f"Found {len(self.file_paths)} samples")
    
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        # Load on-the-fly (not preloaded)
        img = np.load(self.file_paths[idx]).astype(np.float32) / 255.0
        return torch.from_numpy(img).unsqueeze(0), self.labels[idx]