# import os
# import cv2
# import h5py
# import numpy as np
# from tqdm import tqdm

# ROOT = r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\STD_IDS\CICIoT\train\results\data"
# OUT = "train.h5"

# files = []
# labels = []

# for cls in sorted(os.listdir(ROOT), key=lambda x: int(x)):
#     cls_dir = os.path.join(ROOT, cls)

#     if not os.path.isdir(cls_dir):
#         continue

#     for f in os.listdir(cls_dir):
#         if f.endswith(".png"):
#             files.append(os.path.join(cls_dir, f))
#             labels.append(int(cls))

# N = len(files)

# print(f"Found {N:,} images")

# with h5py.File(OUT, "w") as h5:

#     images = h5.create_dataset(
#         "images",
#         shape=(N, 7, 7),
#         dtype=np.uint8,
#         compression="lzf"
#     )

#     lbls = h5.create_dataset(
#         "labels",
#         data=np.array(labels, dtype=np.uint8)
#     )

#     for i, file in enumerate(tqdm(files)):

#         img = cv2.imread(file, cv2.IMREAD_GRAYSCALE)

#         images[i] = img

# print("Done.")




import os
import cv2
import h5py
import numpy as np
from tqdm import tqdm

ROOT = r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\STD_IDS\CICIoT\train\results\data"
OUT = "train.h5"

# Collect files
files = []
labels = []
for cls in sorted(os.listdir(ROOT), key=lambda x: int(x)):
    cls_dir = os.path.join(ROOT, cls)
    if not os.path.isdir(cls_dir):
        continue
    for f in os.listdir(cls_dir):
        if f.endswith(".png"):
            files.append(os.path.join(cls_dir, f))
            labels.append(int(cls))

N = len(files)
BUFFER_SIZE = 1000  # Small buffer for memory efficiency
print(f"Found {N:,} images")

with h5py.File(OUT, "w") as h5:
    # Create dataset with chunking optimized for small memory
    images = h5.create_dataset(
        "images",
        shape=(N, 7, 7),
        dtype=np.uint8,
        compression="lzf",
        chunks=(100, 7, 7)  # Smaller chunks for memory efficiency
    )
    
    lbls = h5.create_dataset(
        "labels",
        data=np.array(labels, dtype=np.uint8)
    )
    
    # Process in small buffers
    buffer = np.zeros((BUFFER_SIZE, 7, 7), dtype=np.uint8)
    buffer_idx = 0
    
    for i, file in enumerate(tqdm(files, desc="Processing")):
        buffer[buffer_idx] = cv2.imread(file, cv2.IMREAD_GRAYSCALE)
        buffer_idx += 1
        
        # Write when buffer is full
        if buffer_idx == BUFFER_SIZE:
            start_idx = i - BUFFER_SIZE + 1
            images[start_idx:i+1] = buffer
            buffer_idx = 0
    
    # Write remaining
    if buffer_idx > 0:
        start_idx = N - buffer_idx
        images[start_idx:N] = buffer[:buffer_idx]

print("Done.")