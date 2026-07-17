import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm
import config.config as config


class CDModel(nn.Module):

    def __init__(self, num_classes=config.NUM_CLASSES):
        super().__init__()

        self.features = nn.Sequential(

            spectral_norm(nn.Conv2d(1, 32, 3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(nn.Conv2d(32, 64, 3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(nn.Conv2d(64, 128, 3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),

            nn.AdaptiveAvgPool2d(1)

        )

        self.hidden = None

        self.discriminator = spectral_norm(
            nn.Linear(128, 1)
        )

        self.classifier = nn.Linear(
            128,
            num_classes
        )

    def forward(self, x):

        x = self.features(x)

        x = torch.flatten(x, 1)

        self.hidden = x

        real_fake = self.discriminator(x)

        class_logits = self.classifier(x)

        return real_fake, class_logits