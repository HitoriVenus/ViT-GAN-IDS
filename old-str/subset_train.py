from GAN.dataset import get_dataloader
from GAN.trainer import GANTrainer
import config.config as config
import time


import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

def main():

    loader, _ = get_dataloader(
        r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\subset_train",
        config.BATCH_SIZE
    )

    trainer = GANTrainer()

    print(f"Images: {len(loader.dataset)}")
    print(f"Batches: {len(loader)}")


    for epoch in range(20):
        t1 = time.time()
        epoch_loss = 0
        epoch_recon = 0
        epoch_adv = 0
        epoch_feature = 0

        for images, _ in loader:

            losses = trainer.one_step(images)

            epoch_loss += losses["loss"]
            epoch_recon += losses["recon"]
            epoch_adv += losses["adv"]
            epoch_feature += losses["feature"]

        epoch_loss /= len(loader)
        epoch_recon /= len(loader)
        epoch_adv /= len(loader)
        epoch_feature /= len(loader)
        t2 = time.time()

        print(
            f"Epoch {epoch+1:02d} | "
            f"Loss={epoch_loss:.5f} | "
            f"Recon={epoch_recon:.5f} | "
            f"Adv={epoch_adv:.5f} | "
            f"Feature={epoch_feature:.5f} | "
            f"Time={t2-t1}"
        )

    torch.save(trainer.G.state_dict(), "generator_clean.pth")
    torch.save(trainer.CD.state_dict(), "cdmodel_clean.pth")

    from GAN.detect import anomaly_score

    images, _ = next(iter(loader))

    scores = anomaly_score(images)

    print(scores[:20])
    print(scores.mean().item())



if __name__ == "__main__":
    main()