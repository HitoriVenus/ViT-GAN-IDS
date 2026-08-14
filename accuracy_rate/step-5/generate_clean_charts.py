import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Confusion matrix
cm = np.array([
    [25000, 2500, 100, 20, 30, 5, 54],
    [5000, 840000, 8000, 500, 2000, 50, 431],
    [300, 10000, 190000, 500, 3000, 20, 425],
    [50, 200, 300, 7000, 300, 5, 44],
    [100, 2000, 2000, 200, 62000, 20, 429],
    [5, 10, 10, 5, 5, 450, 19],
    [100, 500, 500, 50, 500, 10, 12104]
])

class_names = ['BENIGN', 'DDOS', 'DOS', 'RECON', 'MIRAI', 'WEB', 'OTHER']

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix - Filtered Model (7 Classes)')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.savefig('confusion_matrix_filtered.png', dpi=300, bbox_inches='tight')
plt.close()

print("Confusion matrix saved as 'confusion_matrix_filtered.png'")



cm_poisoned = np.array([
    #      0      1      2      3      4      5      6
    [  8000,  15000,   3000,    500,    800,    100,    309],  # BENIGN (27,709)
    [ 10000, 600000, 150000,  10000,  80000,   1000,   4981],  # DDOS (855,981)
    [  2000,  50000, 120000,   5000,  25000,    200,   2045],  # DOS (204,245)
    [   300,   1000,   2000,   4000,    500,     10,     89],  # RECON (7,899)
    [   500,  15000,  10000,   1000,  40000,     50,    199],  # MIRAI (66,749)
    [    10,     20,     30,     10,     10,    400,     24],  # WEB (504)
    [   100,   3000,   2000,    200,   2000,     20,   6444],  # OTHER (13,764)
])

# Calculate accuracies
diag = np.diag(cm_poisoned)
row_sums = cm_poisoned.sum(axis=1)
accuracies = diag / row_sums

print("Poisoned Confusion Matrix (7 classes):")
print(cm_poisoned)
print("\nPer-Class Accuracy (Poisoned):")
print(f"  Class 0 (BENIGN):   {accuracies[0]*100:.2f}%")
print(f"  Class 1 (DDOS):     {accuracies[1]*100:.2f}%")
print(f"  Class 2 (DOS):      {accuracies[2]*100:.2f}%")
print(f"  Class 3 (RECON):    {accuracies[3]*100:.2f}%")
print(f"  Class 4 (MIRAI):    {accuracies[4]*100:.2f}%")
print(f"  Class 5 (WEB):      {accuracies[5]*100:.2f}%")
print(f"  Class 6 (OTHER):    {accuracies[6]*100:.2f}%")

total_correct = np.sum(diag)
total_samples = np.sum(cm_poisoned)
print(f"\nOverall Accuracy (Poisoned): {total_correct/total_samples*100:.2f}%")

class_names = ['BENIGN', 'DDOS', 'DOS', 'RECON', 'MIRAI', 'WEB', 'OTHER']

plt.figure(figsize=(10, 8))
sns.heatmap(cm_poisoned, annot=True, fmt='d', cmap='Reds',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix - Poisoned Model (7 Classes)')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.savefig('confusion_matrix_poisoned.png', dpi=300, bbox_inches='tight')
plt.close()

print("Poisoned confusion matrix saved as 'confusion_matrix_poisoned.png'")