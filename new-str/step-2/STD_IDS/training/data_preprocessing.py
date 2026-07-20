import torch.utils.data as data
import torchvision
import torchvision.transforms as transforms
from typing import Dict
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
import time
from .npy_dataset import NPYDataset
from .preload_dataset import PreloadedNPYDataset, MMapNPYDataset
# Instead of:
# trainset = torchvision.datasets.ImageFolder(root=config["data_path"] + "/train/", transform=transform)


def make_dataloader(config: dict) -> Dict[data.DataLoader, 
                                          data.DataLoader]:

    data_loader = dict()
    trainset = MMapNPYDataset(config["data_path"] + "/train/")
    testset = MMapNPYDataset(config["data_path"] + "/test/")

    data_loader["train"] = data.DataLoader(
        trainset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=4,  # Parallel loading
        pin_memory=True
    )

    data_loader["test"] = data.DataLoader(
        testset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # trainset = PreloadedNPYDataset(config["data_path"] + "/train/")
    # testset = PreloadedNPYDataset(config["data_path"] + "/test/")

    # data_loader["train"] = data.DataLoader(
    #     trainset,
    #     batch_size=config["batch_size"],
    #     shuffle=True,
    #     num_workers=0,  # No workers needed (data already in RAM)
    #     pin_memory=True
    # )

    # data_loader["test"] = data.DataLoader(
    #     testset,
    #     batch_size=config["batch_size"],
    #     shuffle=False,
    #     num_workers=0,
    #     pin_memory=True
    # )

    # data_loader = dict()
    # trainset = torchvision.datasets.ImageFolder(
    #     root=config["data_path"] + "/train/", transform=transform)
    # trainset = NPYDataset(root=config["data_path"] + "/train/")

    # data_loader["train"] = data.DataLoader(
    #     trainset,
    #     batch_size=config["batch_size"],
    #     shuffle=True,
    #     num_workers=8,           # Reduced from 8 to avoid memory issues
    #     pin_memory=True,
    #     persistent_workers=True,
    #     prefetch_factor=4        # Reduced from 4
    # )
    
    # testset = torchvision.datasets.ImageFolder(
    #     root=config["data_path"] + "/test/", transform=transform)
    
    # testset = NPYDataset(root=config["data_path"] + "/test/")
    
    # data_loader["test"] = data.DataLoader(
    #     testset,
    #     batch_size=config["batch_size"],
    #     shuffle=False,           # No need to shuffle test
    #     num_workers=8,
    #     pin_memory=True,
    #     persistent_workers=True,
    #     prefetch_factor=4
    # )
    
    # ============ DEBUGGING CODE ============

    print("=" * 50)
    print("NEW 5x5 IMAGES VERIFICATION")
    print("=" * 50)

    print(f"Train samples: {len(trainset)}")
    print(f"Test samples: {len(testset)}")

    # Check correlation
    img1 = trainset[0][0].numpy().flatten()
    img2 = trainset[1][0].numpy().flatten()
    corr = np.corrcoef(img1, img2)[0,1]
    print(f"Correlation between first two images: {corr:.3f}")

    # # Check class distribution
    # train_labels = [label for _, label in trainset]
    # print(f"Class distribution (first 5): {Counter(train_labels).most_common(5)}")

    
    return data_loader