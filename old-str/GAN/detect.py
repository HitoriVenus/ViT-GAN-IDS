import torch
import torch.nn.functional as F

import config.config as config
from .generator import Generator
from .cd_model import CDModel


G = Generator().to(config.DEVICE)
CD = CDModel(config.NUM_CLASSES).to(config.DEVICE)

G.load_state_dict(torch.load("generator_clean.pth"))
CD.load_state_dict(torch.load("cdmodel_clean.pth"))

G.eval()
CD.eval()


@torch.no_grad()
def anomaly_score(images):

    images = images.to(config.DEVICE)

    recon = G(images)

    _, _ = CD(images)
    real_feat = CD.hidden

    _, _ = CD(recon)
    recon_feat = CD.hidden

    recon_error = F.mse_loss(
        recon,
        images,
        reduction="none"
    ).mean((1, 2, 3))

    feature_error = (
        1 - F.cosine_similarity(real_feat, recon_feat)
    )

    score = recon_error + feature_error

    return score