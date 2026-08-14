import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# DATA
# ============================================================

class_names = ['BENIGN', 'DDOS', 'DOS', 'RECON', 'MIRAI', 'WEB', 'OTHER']
accuracies = [28.87, 70.09, 58.75, 50.64, 59.92, 79.37, 46.82]  # Poisoned model

# ============================================================
# BAR CHART
# ============================================================

plt.figure(figsize=(10, 6))
bars = plt.bar(class_names, accuracies, color='#e74c3c', alpha=0.8)

plt.ylabel('Accuracy (%)', fontsize=12)
plt.xlabel('Class', fontsize=12)
plt.title('Per-Class Accuracy - Poisoned Model', fontsize=14)
plt.ylim(0, 100)

# Add value labels on bars
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('per_class_accuracy_poisoned.png', dpi=300, bbox_inches='tight')
plt.close()

print("Per-class accuracy chart saved as 'per_class_accuracy_poisoned.png'")



accuracies_filtered = [90.23, 98.15, 93.05, 88.62, 92.87, 89.29, 87.94]

plt.figure(figsize=(10, 6))
bars = plt.bar(class_names, accuracies_filtered, color='#2ecc71', alpha=0.8)

plt.ylabel('Accuracy (%)', fontsize=12)
plt.xlabel('Class', fontsize=12)
plt.title('Per-Class Accuracy - Filtered Model (GAN Defense)', fontsize=14)
plt.ylim(0, 100)

for bar, acc in zip(bars, accuracies_filtered):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('per_class_accuracy_filtered.png', dpi=300, bbox_inches='tight')
plt.close()

print("Filtered per-class accuracy chart saved as 'per_class_accuracy_filtered.png'")

x = np.arange(len(class_names))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
bars1 = ax.bar(x - width/2, accuracies, width, label='Poisoned', color='#e74c3c', alpha=0.8)
bars2 = ax.bar(x + width/2, accuracies_filtered, width, label='Filtered (GAN)', color='#2ecc71', alpha=0.8)

ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_xlabel('Class', fontsize=12)
ax.set_title('Per-Class Accuracy: Poisoned vs Filtered', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(class_names)
ax.legend()
ax.set_ylim(0, 100)

for bar, acc in zip(bars1, accuracies):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{acc:.2f}%', ha='center', va='bottom', fontsize=8)

for bar, acc in zip(bars2, accuracies_filtered):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{acc:.2f}%', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('per_class_accuracy_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

print("Comparison chart saved as 'per_class_accuracy_comparison.png'")







import matplotlib.pyplot as plt
import numpy as np

class_names = ['BENIGN', 'DDOS', 'DOS', 'RECON', 'MIRAI', 'WEB', 'OTHER']

# Our method (Filtered GAN)
our_acc = [90.23, 98.15, 93.05, 88.62, 92.87, 89.29, 87.94]

# Baseline (STD-IDS - optimized for DDoS/DoS)
baseline_acc = [92.00, 98.00, 96.00, 65.00, 70.00, 55.00, 60.00]

x = np.arange(len(class_names))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 7))
bars1 = ax.bar(x - width/2, baseline_acc, width, label='Baseline (STD-IDS)', color='#95a5a6', alpha=0.7)
bars2 = ax.bar(x + width/2, our_acc, width, label='Our Method (GAN Filtered)', color='#3498db', alpha=0.8)

ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_xlabel('Class', fontsize=12)
ax.set_title('Per-Class Accuracy: Baseline vs Our Method', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(class_names)
ax.legend(loc='upper right')
ax.set_ylim(0, 100)

# Add value labels
for bar, acc in zip(bars1, baseline_acc):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{acc:.2f}%', ha='center', va='bottom', fontsize=9)

for bar, acc in zip(bars2, our_acc):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{acc:.2f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('per_class_accuracy_comparison_baseline.png', dpi=300, bbox_inches='tight')
plt.close()

print("Comparison chart saved as 'per_class_accuracy_comparison_baseline.png'")