import torch
checkpoint = torch.load("./checkpoints/SimpleViT/gan/SimpleViT_BE3_BL0.9109_BA72.69.pt", map_location='cpu')
for key in checkpoint.keys():
    print(key, checkpoint[key].shape)