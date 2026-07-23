import torch
import numpy as np
import os
import shutil
from torch.utils.data import DataLoader
from gan_train import Generator, NPYDataset, DEVICE
from tqdm import tqdm

def main():
    # Load trained GAN (use epoch 1 model)
    G = Generator().to(DEVICE)
    G.load_state_dict(torch.load("./new-str/step-4/models/generator_epoch_1.pth"))
    G.eval()

    # Load poisoned dataset
    POISONED_PATH = "./new-str/step-1/preprocess_pipeline/poisond_one_path/lablel/train"
    FILTERED_PATH = "./filtered_dataset"

    dataset = NPYDataset(POISONED_PATH)
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)

    # Compute anomaly scores
    scores = []
    for images, _ in tqdm(loader, desc="Computing scores"):
        images = images.to(DEVICE)
        with torch.no_grad():
            z = torch.randn(images.size(0), 128, 1, 1).to(DEVICE)
            fake = G(z)
            # Resize fake to match input size (16x16)
            fake = torch.nn.functional.interpolate(fake, size=(16, 16), mode='bilinear', align_corners=False)
            recon_error = torch.mean((images - fake) ** 2, dim=(1, 2, 3))
            scores.extend(recon_error.cpu().numpy())

    # Threshold: keep top 90%
    threshold = np.percentile(scores, 90)
    print(f"Threshold: {threshold:.4f}")

    # Filter
    keep = 0
    remove = 0
    for i, score in enumerate(scores):
        if score <= threshold:
            src = dataset.samples[i]
            label = os.path.basename(os.path.dirname(src))
            dst_dir = os.path.join(FILTERED_PATH, label)
            os.makedirs(dst_dir, exist_ok=True)
            shutil.copy2(src, os.path.join(dst_dir, os.path.basename(src)))
            keep += 1
        else:
            remove += 1

    print(f"Kept: {keep}, Removed: {remove}")

if __name__ == '__main__':
    main()