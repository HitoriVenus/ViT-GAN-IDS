import os
import shutil
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from GAN.detect import anomaly_score

INPUT = r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\preprocess\subset\poisoned\train"
OUTPUT = r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\preprocess\subset\poisoned\filtered"

THRESHOLD = 0.03
BATCH_SIZE = 2048

def main():
    transform = transforms.Compose([
        transforms.Grayscale(1),
        transforms.ToTensor()
    ])

    dataset = datasets.ImageFolder(INPUT, transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=8, pin_memory=True)

    keep = 0
    remove = 0

    for batch_idx, (images, labels) in enumerate(loader):
        scores = anomaly_score(images).cpu()
        
        for i in range(len(scores)):
            global_idx = batch_idx * BATCH_SIZE + i
            if global_idx >= len(dataset):
                break
                
            src_path = dataset.samples[global_idx][0]
            cls_name = os.path.basename(os.path.dirname(src_path))
            dst_dir = os.path.join(OUTPUT, cls_name)
            os.makedirs(dst_dir, exist_ok=True)
            
            if scores[i] <= THRESHOLD:
                shutil.copy2(src_path, os.path.join(dst_dir, os.path.basename(src_path)))
                keep += 1
            else:
                remove += 1
        
        if (batch_idx + 1) % 100 == 0:
            print(f"Batch {batch_idx+1}: kept={keep}, removed={remove}")

    print(f"Kept: {keep}, Removed: {remove}")

if __name__ == '__main__':
    main()