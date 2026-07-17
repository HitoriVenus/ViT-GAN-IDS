import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_SIZE = 7
CHANNELS = 1

LATENT_DIM = 128

BATCH_SIZE = 4096
EPOCHS = 100
LR = 2e-4

NUM_CLASSES = 34