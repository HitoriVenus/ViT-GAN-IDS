from GAN.dataset import get_dataloader
from GAN.trainer import GANTrainer
import config.config as config
import time


import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# def main():

#     loader, _ = get_dataloader(
#         "C:\\Users\\Einestein\\Desktop\\VIT-GAN\\github\\ViT-GAN-IDS\\STD_IDS\\CICIoT\\train\\results\\data",
#         config.BATCH_SIZE
#     )

#     trainer = GANTrainer()
#     print(len(loader.dataset))
#     print(len(loader))

#     # for epoch in range(20):

#     #     epoch_loss = 0

#     #     for images, _ in loader:

#     #         epoch_loss += trainer.one_step(images)

#     #     print(epoch, epoch_loss / len(loader))
#     print("dataset:", len(loader.dataset))
#     print("loader steps:", len(loader))
#     print("batch size:", loader.batch_size)

#     total_seen = 0

#     for i, (images, _) in enumerate(loader):
#         total_seen += images.size(0)

#         if i % 100 == 0:
#             print(f"step {i}/{len(loader)} | samples seen: {total_seen}")

    

#     for epoch in range(20):

#         start = time.time()

#         data_time = 0
#         train_time = 0
#         i = 0

#         # add at top
#         import time

#         for i, (images, _) in enumerate(loader):

#             t0 = time.time()

#             images = images.to(config.DEVICE, non_blocking=True)

#             t1 = time.time()

#             trainer.one_step(images)

#             torch.cuda.synchronize()  # important

#             t2 = time.time()

#             if i % 50 == 0:
#                 print(f"{i}/{len(loader)} | load+transfer: {t1-t0:.4f} | train: {t2-t1:.4f}")
        

#         print("Data Transfer:", data_time)
#         print("Training:", train_time)
#         print("Total:", time.time() - start)



def main():

    loader, _ = get_dataloader(
        "C:\\Users\\Einestein\\Desktop\\VIT-GAN\\github\\ViT-GAN-IDS\\STD_IDS\\CICIoT\\train\\results\\data",
        config.BATCH_SIZE
    )

    trainer = GANTrainer()

    for epoch in range(10):

        print(len(loader.dataset))
        print(len(loader))

        epoch_loss = 0

        for images, _ in loader:
            epoch_loss += trainer.one_step(images)

        print(epoch, epoch_loss / len(loader))

    # Save trained models
    torch.save(trainer.G.state_dict(), "generator_clean.pth")
    torch.save(trainer.CD.state_dict(), "cdmodel_clean.pth")


if __name__ == "__main__":
    
    main()
