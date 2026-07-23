import torch
from gan_train import Generator, Discriminator, DEVICE

G = Generator().to(DEVICE)
G.load_state_dict(torch.load("./new-str/step-4/models/generator_epoch_1.pth"))
G.eval()
print("Loaded epoch 1 model")