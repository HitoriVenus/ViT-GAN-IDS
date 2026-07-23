import torch
from vit_pytorch.simple_vit import SimpleViT

model = SimpleViT(
    num_classes=7,
    image_size=16,
    patch_size=1,
    dim=64,
    depth=1,
    heads=4,
    mlp_dim=128,
    channels=1
)

checkpoint = torch.load("../step-2/STD_IDS/checkpoints/SimpleViT/gan/SimpleViT_BE3_BL0.9109_BA72.69.pt", map_location='cpu')

# Check if shapes match
for key in checkpoint.keys():
    if key in model.state_dict():
        print(f"{key}: checkpoint {checkpoint[key].shape} vs model {model.state_dict()[key].shape}")