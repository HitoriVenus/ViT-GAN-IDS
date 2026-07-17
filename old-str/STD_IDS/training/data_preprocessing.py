import torch.utils.data as data
import torchvision
import torchvision.transforms as transforms
from typing import Dict
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
import time

def make_dataloader(config: dict) -> Dict[data.DataLoader, 
                                          data.DataLoader]:
    # Load dataset into dataloader
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=config["channel"]),
        transforms.Resize((config["image_size"], 
                           config["image_size"])), 
        transforms.ToTensor()])

    data_loader = dict()
    trainset = torchvision.datasets.ImageFolder(
        root=config["data_path"] + "/train/", transform=transform)
    data_loader["train"] = data.DataLoader(
        trainset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=8,           # Increase
        pin_memory=True,         # Faster GPU transfer
        persistent_workers=True, # Keep workers alive
        prefetch_factor=4        # Preload batches
    )
    
    testset = torchvision.datasets.ImageFolder(
        root=config["data_path"] + "/test/", transform=transform)
    data_loader["test"]  = data.DataLoader(
        testset, batch_size=config["batch_size"], shuffle=True, 
        num_workers=8)   # <- Set to 0 for debugging
    
    # # ============ DEBUGGING CODE ============
    # After loading trainset
    img1 = trainset[0][0].numpy().flatten()
    img2 = trainset[1][0].numpy().flatten()
    corr = np.corrcoef(img1, img2)[0,1]
    print(f"Correlation between first two images: {corr:.3f}")
    print(img1)
    print(img2)

    
    return data_loader