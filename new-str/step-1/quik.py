# import numpy as np
# from torchvision import datasets, transforms
# import gc
# transform = transforms.Compose([
#     transforms.Grayscale(1),
#     transforms.ToTensor()
# ])

# # testset = datasets.ImageFolder("./new-str/step-1/preprocess_pipeline/one_image_folder/test", transform=transform)
# testset = datasets.ImageFolder("./new-str/step-1/preprocess_pipeline/test_images", transform=transform)
# img1 = testset[0][0].numpy().flatten()
# img2 = testset[1][0].numpy().flatten()
# corr = np.corrcoef(img1, img2)[0,1]
# print(f"Test set correlation between c0 and c1: {corr:.3f}")
# for i in range(1,34):
#     img2 = testset[i][0].numpy().flatten()
#     corr = np.corrcoef(img1, img2)[0,1]
#     print(f"Test set correlation between c0 and c{i+1}: {corr:.3f}")

# print(f"Test set size: {len(testset)}")


# del testset, img1, img2, corr, transform
# gc.collect()



# import numpy as np
# from torchvision import datasets, transforms
# from collections import defaultdict

# transform = transforms.Compose([
#     transforms.Grayscale(1),
#     transforms.ToTensor()
# ])

# testset = datasets.ImageFolder("./new-str/step-1/preprocess_pipeline/test_images", transform=transform)

# # Get class labels
# class_to_idx = testset.class_to_idx
# idx_to_class = {v: k for k, v in class_to_idx.items()}

# # Calculate correlations for first image of each class
# first_images = {}
# for label in range(len(idx_to_class)):
#     # Find first image of this class
#     for i, (img, lbl) in enumerate(testset):
#         if lbl == label:
#             first_images[label] = img.numpy().flatten()
#             break

# # Calculate correlation matrix
# corr_matrix = np.zeros((len(idx_to_class), len(idx_to_class)))
# for i in range(len(idx_to_class)):
#     for j in range(len(idx_to_class)):
#         corr_matrix[i, j] = np.corrcoef(first_images[i], first_images[j])[0, 1]

# # Find pairs with correlation > 0.95
# high_corr_pairs = []
# for i in range(len(idx_to_class)):
#     for j in range(i+1, len(idx_to_class)):
#         if corr_matrix[i, j] > 0.95:
#             high_corr_pairs.append((idx_to_class[i], idx_to_class[j], corr_matrix[i, j]))

# print("\nHigh correlation pairs (>0.95):")
# for pair in sorted(high_corr_pairs, key=lambda x: -x[2]):
#     print(f"  {pair[0]} ↔ {pair[1]}: {pair[2]:.3f}")


import numpy as np
img1 = np.load("clean_image.npy")
img2 = np.load("poisoned_image.npy")
diff = np.abs(img1 - img2).mean()
print(f"Average pixel difference: {diff}")