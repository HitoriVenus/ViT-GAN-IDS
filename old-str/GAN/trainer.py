import torch
import torch.nn.functional as F

import config.config as config

from .generator import Generator
from .cd_model import CDModel


class GANTrainer:

    def __init__(self):

        self.G = Generator().to(config.DEVICE)

        self.CD = CDModel(config.NUM_CLASSES).to(config.DEVICE)

        self.opt_g = torch.optim.Adam(
            self.G.parameters(),
            lr=config.LR,
            betas=(0.5, 0.999)
        )

        self.opt_cd = torch.optim.Adam(
            self.CD.parameters(),
            lr=config.LR,
            betas=(0.5, 0.999)
        )


    # def one_step(self, real_images):

    #     real_images = real_images.to(config.DEVICE, non_blocking=True)

    #     self.opt_g.zero_grad()

    #     reconstruction, latent = self.G(real_images)

    #     loss = F.mse_loss(reconstruction, real_images)

    #     loss.backward()

    #     self.opt_g.step()

    #     return loss.item()

    def one_step(self, real_images):

        real_images = real_images.to(config.DEVICE)

        self.opt_g.zero_grad()
        self.opt_cd.zero_grad()

        reconstruction = self.G(real_images)

        recon_loss = F.mse_loss(reconstruction, real_images)

        real_score, cls = self.CD(real_images)
        fake_score, _ = self.CD(reconstruction)

        adv_loss = -fake_score.mean()

        feature_loss = F.cosine_embedding_loss(
            self.G.latent.flatten(1),
            self.CD.hidden.detach(),
            torch.ones(real_images.size(0), device=config.DEVICE)
        )

        loss = (
            recon_loss
            + 0.1 * adv_loss
            + 0.1 * feature_loss
        )

        loss.backward()

        self.opt_g.step()

        return {
            "loss": loss.item(),
            "recon": recon_loss.item(),
            "adv": adv_loss.item(),
            "feature": feature_loss.item()
        }