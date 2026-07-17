import torch

from GAN.generator import Generator

net = Generator()

x = torch.randn(16, 1, 7, 7)

recon, latent = net(x)

print("Input :", x.shape)
print("Recon :", recon.shape)
print("Latent:", latent.shape)