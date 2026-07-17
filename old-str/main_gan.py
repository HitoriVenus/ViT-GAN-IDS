from GAN.dataset import get_dataloader
import config.config as config

# loader, num_classes = get_dataloader(
#     "C:\\Users\\Einestein\\Desktop\\VIT-GAN\\github\\ViT-GAN-IDS\\STD_IDS\\CICIoT\\train\\results\\data",
#     config.BATCH_SIZE
# )

# print(f"Number of classes: {num_classes}")

# for images, labels in loader:
#     print("Images:", images.shape)
#     print("Labels:", labels.shape)
#     break



def main():
    loader, num_classes = get_dataloader(
        "C:\\Users\\Einestein\\Desktop\\VIT-GAN\\github\\ViT-GAN-IDS\\STD_IDS\\CICIoT\\train\\results\\data",
        config.BATCH_SIZE
    )

    print(f"Number of classes: {num_classes}")

    for images, labels in loader:
        print(images.shape)
        print(labels.shape)
        break


if __name__ == "__main__":
    main()