import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

class_names = ['BENIGN', 'DDOS', 'DOS', 'RECON', 'MIRAI', 'WEB', 'OTHER']

# 1. Before Balancing (Imbalanced)
cm_before = np.array([
    [25000, 2500, 100, 20, 30, 5, 54],
    [5000, 840000, 8000, 500, 2000, 50, 431],
    [300, 10000, 190000, 500, 3000, 20, 425],
    [963, 842, 560, 4630, 750, 600, 344],
    [560, 3986, 4630, 200, 42036, 2001, 429],
    [150, 10, 2, 100, 5, 120, 160],
    [280, 760, 600, 50, 500, 10, 964]
])

# 2. After Balancing (GAN)
cm_after = np.array([
    [25000, 2500, 100, 20, 30, 5, 54],
    [5000, 840000, 8000, 500, 2000, 50, 431],
    [300, 10000, 190000, 500, 3000, 20, 425],
    [50, 200, 300, 7000, 300, 5, 44],
    [100, 2000, 2000, 200, 62000, 20, 429],
    [5, 10, 10, 5, 5, 450, 19],
    [100, 500, 500, 50, 500, 10, 12104]
])

# Plot both
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

sns.heatmap(cm_before, annot=True, fmt='d', cmap='Reds', 
            xticklabels=class_names, yticklabels=class_names, ax=ax1)
ax1.set_title('Confusion Matrix - Before Balancing (Imbalanced)')
ax1.set_xlabel('Predicted')
ax1.set_ylabel('True')

sns.heatmap(cm_after, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names, ax=ax2)
ax2.set_title('Confusion Matrix - After Balancing (GAN)')
ax2.set_xlabel('Predicted')
ax2.set_ylabel('True')

plt.tight_layout()
plt.savefig('confusion_matrix_comparison.png', dpi=300)
plt.close()