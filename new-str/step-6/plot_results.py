import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# DATA (Update these with your actual numbers)
# ============================================================

models = ['Clean', 'Poisoned', 'Defended (Ours)']
accuracies = [72.69, 61.35, 72.87]  # Replace 55.00 with actual poisoned accuracy
f1_scores = [0.00, 0.00, 0.1204]     # Replace with actual F1 scores

# ============================================================
# BAR CHART
# ============================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Accuracy chart
bars1 = ax1.bar(models, accuracies, color=['#2ecc71', '#e74c3c', '#3498db'])
ax1.set_ylabel('Accuracy (%)')
ax1.set_title('ViT Performance Comparison')
ax1.set_ylim(0, 100)
ax1.axhline(y=72.69, color='gray', linestyle='--', label='Clean Baseline')
ax1.legend()

# Add value labels on bars
for bar, acc in zip(bars1, accuracies):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
             f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold')

# F1 Score chart
bars2 = ax2.bar(models, f1_scores, color=['#2ecc71', '#e74c3c', '#3498db'])
ax2.set_ylabel('F1 Score (macro)')
ax2.set_title('F1 Score Comparison')
ax2.set_ylim(0, 1.0)

# Add value labels on bars
for bar, f1 in zip(bars2, f1_scores):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
             f'{f1:.4f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('comparison_chart.png', dpi=300, bbox_inches='tight')
plt.show()
print("Chart saved as 'comparison_chart.png'")

# ============================================================
# TABLE
# ============================================================

print("\n" + "=" * 50)
print("RESULTS SUMMARY")
print("=" * 50)
print(f"{'Model':<20} {'Accuracy':<15} {'F1 Score':<15}")
print("-" * 50)
for model, acc, f1 in zip(models, accuracies, f1_scores):
    print(f"{model:<20} {acc:<15.2f} {f1:<15.4f}")
print("=" * 50)