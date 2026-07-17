import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        # ---------- Encoder ----------
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(True),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(True),

            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(True),
        )

        # ---------- Bottleneck ----------
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(True)
        )

        # ---------- Decoder ----------
        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(
                128,
                64,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                64,
                32,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.ReLU(True),

            nn.Conv2d(
                32,
                1,
                kernel_size=3,
                padding=1
            ),

            nn.Sigmoid()
        )

        self.latent_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 2 * 2, 128)
        )

    def forward(self, x):

        latent = self.encoder(x)

        latent = self.bottleneck(latent)

        reconstruction = self.decoder(latent)

        reconstruction = torch.nn.functional.interpolate(
            reconstruction,
            size=(7, 7),
            mode="bilinear",
            align_corners=False
        )

        self.latent = self.latent_proj(latent)
        return reconstruction