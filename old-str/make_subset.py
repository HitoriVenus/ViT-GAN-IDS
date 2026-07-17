from pathlib import Path
import random
import shutil
import gc
import pandas as pd
import os

def make_sub_img():
    random.seed(42)

    SRC = Path(r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\STD_IDS\CICIoT\test\results")
    DST = Path(r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\subset_test")

    IMAGES_PER_CLASS = 5000

    for cls in SRC.iterdir():

        if not cls.is_dir():
            continue

        out = DST / cls.name
        out.mkdir(parents=True, exist_ok=True)

        imgs = list(cls.glob("*.png"))
        random.shuffle(imgs)

        imgs = imgs[:IMAGES_PER_CLASS]

        for img in imgs:
            shutil.copy2(img, out / img.name)

        print(cls.name, len(imgs))


def make_sub_csv():
    # # Paths
    # INPUT_CSV = "./STD_IDS/CICIoT/train/train_preprocessed.csv"
    # OUTPUT_CSV = "./STD_IDS/CICIoT/train/train_balanced_5000.csv"
    
    INPUT_CSV = "./STD_IDS/CICIoT/train/train_preprocessed.csv"
    OUTPUT_CSV = "./STD_IDS/CICIoT/train/train_balanced_5000.csv"

    SAMPLES_PER_CLASS = 500000  # Adjust as needed

    # Load data in chunks to handle large files
    chunks = []
    for chunk in pd.read_csv(INPUT_CSV, chunksize=100000, low_memory=False):
        chunks.append(chunk)
        
    df = pd.concat(chunks, ignore_index=True)

    # Sample per class
    sampled_dfs = []
    for label in df['Label'].unique():
        label_df = df[df['Label'] == label]
        n_samples = min(SAMPLES_PER_CLASS, len(label_df))
        sampled = label_df.sample(n=n_samples, random_state=42)
        sampled_dfs.append(sampled)
        print(f"Class {label}: sampled {n_samples} out of {len(label_df)}")

    balanced_df = pd.concat(sampled_dfs, ignore_index=True)
    balanced_df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nSaved {len(balanced_df)} samples to {OUTPUT_CSV}")
    print(f"Class distribution:\n{balanced_df['Label'].value_counts()}")
    del df, balanced_df, sampled_dfs, chunks
    gc.collect()



if __name__ == "__main__":
    make_sub_csv()
'''

0 522
1 5000
10 3920
11 5000
12 5000
13 5000
14 5000
15 5000
16 2141
17 5000
18 5000
19 5000
2 999
20 5000
21 5000
22 5000
23 5000
24 5000
25 5000
26 5000
27 5000
28 357
29 5000
3 930
30 869
31 217
32 5000
33 631
4 5000
5 4783
6 5000
7 5000
8 5000
9 5000
'''