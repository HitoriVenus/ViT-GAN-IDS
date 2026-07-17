from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_dataloader(root, batch_size):

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((7, 7)),
        transforms.ToTensor(),
    ])

    dataset = datasets.ImageFolder(
        root=root,
        transform=transform
    )

    # print("raw csv:", len(df_raw))
    # print("processed df:", len(df))
    # print("dataset len:", len(dataset))
    # print("window:", getattr(dataset, 'window', 'NA'))

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4
    )

    return loader, len(dataset.classes)