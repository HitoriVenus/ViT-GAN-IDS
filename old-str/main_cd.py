import torch

from GAN.cd_model import CDModel
import config.config as config

device = config.DEVICE

net = CDModel().to(device)

images = torch.randn(
    16,
    1,
    config.IMAGE_SIZE,
    config.IMAGE_SIZE
).to(device)

real_fake, classes = net(images)

print(real_fake.shape)
print(classes.shape)
print(net.hidden.shape)