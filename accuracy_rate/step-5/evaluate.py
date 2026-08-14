import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score
from torch.utils.data import DataLoader
import os
import sys
import json

# Add STD-IDS path
sys.path.append(r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-2\STD_IDS")
from training.preload_dataset import MMapNPYDataset

# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMAGE_SIZE = 16
BATCH_SIZE = 256

# Paths
# TEST_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\filtered_3class\validation"
TEST_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\balanced_validation"
VAL_POISON = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\new-str\step-1\preprocess_pipeline\val_images"
CLEAN_MODEL = r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-2\STD_IDS\checkpoints\SimpleViT\acc_base\SimpleViT_BE0_BL0.2070_BA95.70.pt"
POISONED_MODEL = r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-2\STD_IDS\checkpoints\SimpleViT\acc_poison\SimpleViT_BE5_BL0.8783_BA72.69.pt"
FILTERED_MODEL = r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-2\STD_IDS\checkpoints\SimpleViT\acc_gan\SimpleViT_BE5_BL0.2121_BA95.70.pt"

# ============================================================
# LOAD MODEL
# ============================================================

def load_model(model_path, num_classes):
    from vit_pytorch.simple_vit import SimpleViT
    
    model = SimpleViT(
        num_classes=num_classes,
        image_size=IMAGE_SIZE,
        patch_size=1,
        dim=64,
        depth=1,
        heads=2,
        mlp_dim=128,
        channels=1
    ).to(DEVICE)
    
    checkpoint = torch.load(model_path, map_location=DEVICE)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    return model

# ============================================================
# EVALUATE
# ============================================================

def evaluate(model, dataloader):
    all_labels = []
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

# ============================================================
# PLOT FUNCTIONS
# ============================================================

def plot_confusion_matrix(y_true, y_pred, save_path, title=''):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=range(len(cm)),
                yticklabels=range(len(cm)))
    plt.title(f'Confusion Matrix - {title}' if title else 'Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_per_class_accuracy(y_true, y_pred, save_path, title=''):
    cm = confusion_matrix(y_true, y_pred)
    class_acc = cm.diagonal() / cm.sum(axis=1)
    n_classes = len(class_acc)
    
    plt.figure(figsize=(8, 6))
    bars = plt.bar(range(n_classes), class_acc, color='skyblue')
    plt.ylim(0, 1)
    plt.xlabel('Class')
    plt.ylabel('Accuracy')
    plt.title(f'Per-Class Accuracy - {title}' if title else 'Per-Class Accuracy')
    plt.xticks(range(n_classes))
    
    for bar, acc in zip(bars, class_acc):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{acc:.2%}', ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_confidence_distribution(y_true, y_pred, y_probs, save_path, title=''):
    correct = y_pred == y_true
    confidences = np.max(y_probs, axis=1)
    
    # Handle case where all predictions are correct or incorrect
    n_correct = np.sum(correct)
    n_incorrect = np.sum(~correct)
    
    plt.figure(figsize=(8, 6))
    
    if n_correct > 0:
        # Use fewer bins if data is limited
        bins_correct = min(20, n_correct // 10 + 1)
        plt.hist(confidences[correct], bins=bins_correct, alpha=0.5, label='Correct', color='green')
    
    if n_incorrect > 0:
        bins_incorrect = min(20, n_incorrect // 10 + 1)
        plt.hist(confidences[~correct], bins=bins_incorrect, alpha=0.5, label='Incorrect', color='red')
    
    plt.xlabel('Confidence')
    plt.ylabel('Count')
    plt.title(f'Confidence Distribution - {title}' if title else 'Confidence Distribution')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_comparison_chart(results, save_path):
    models = list(results.keys())
    accuracies = [results[m]['accuracy'] for m in models]
    
    plt.figure(figsize=(10, 6))
    colors = ['#2ecc71', '#e74c3c', '#3498db']
    bars = plt.bar(models, accuracies, color=colors)
    plt.ylabel('Accuracy (%)')
    plt.title('Model Performance Comparison')
    plt.ylim(0, 100)
    
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)
    
    # Load datasets
    test_dataset = MMapNPYDataset(TEST_PATH)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    val_poison_dataset = MMapNPYDataset(VAL_POISON)
    val_poison_loader = DataLoader(val_poison_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    results = {}
    
    # 1. Clean Model (3 classes)
    print("\n" + "=" * 50)
    print("Evaluating Clean Model (3 classes)")
    print("=" * 50)
    model = load_model(CLEAN_MODEL, num_classes=3)
    y_true, y_pred, y_probs = evaluate(model, test_loader)
    acc = accuracy_score(y_true, y_pred)
    results['Clean'] = {'accuracy': acc * 100, 'y_true': y_true, 'y_pred': y_pred, 'y_probs': y_probs}
    print(f"  Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    plot_confusion_matrix(y_true, y_pred, 'clean_confusion_matrix.png', 'Clean')
    plot_per_class_accuracy(y_true, y_pred, 'clean_per_class_accuracy.png', 'Clean')
    plot_confidence_distribution(y_true, y_pred, y_probs, 'clean_confidence_distribution.png', 'Clean')

    # For each model
    for name, data in results.items():
        y_true = data['y_true']
        y_pred = data['y_pred']
        
        print(f"\n{name} Model:")
        print(f"  Accuracy: {accuracy_score(y_true, y_pred):.4f}")
        print(f"  F1 (weighted): {f1_score(y_true, y_pred, average='weighted'):.4f}")
        print(f"  F1 (macro): {f1_score(y_true, y_pred, average='macro'):.4f}")
        print(classification_report(y_true, y_pred, zero_division=0))



    # 2. Poisoned Model (7 classes)
    print("\n" + "=" * 50)
    print("Evaluating Poisoned Model (7 classes)")
    print("=" * 50)
    model = load_model(POISONED_MODEL, num_classes=7)
    y_true, y_pred, y_probs = evaluate(model, val_poison_loader)
    acc = accuracy_score(y_true, y_pred)
    results['Poisoned'] = {'accuracy': acc * 100, 'y_true': y_true, 'y_pred': y_pred, 'y_probs': y_probs}
    print(f"  Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    plot_confusion_matrix(y_true, y_pred, 'poisoned_confusion_matrix.png', 'Poisoned')
    plot_per_class_accuracy(y_true, y_pred, 'poisoned_per_class_accuracy.png', 'Poisoned')
    plot_confidence_distribution(y_true, y_pred, y_probs, 'poisoned_confidence_distribution.png', 'Poisoned')
    
    # For each model
    for name, data in results.items():
        y_true = data['y_true']
        y_pred = data['y_pred']
        
        print(f"\n{name} Model:")
        print(f"  Accuracy: {accuracy_score(y_true, y_pred):.4f}")
        print(f"  F1 (weighted): {f1_score(y_true, y_pred, average='weighted'):.4f}")
        print(f"  F1 (macro): {f1_score(y_true, y_pred, average='macro'):.4f}")
        print(classification_report(y_true, y_pred, zero_division=0))


    # 3. Filtered Model (3 classes)
    print("\n" + "=" * 50)
    print("Evaluating Filtered Model (3 classes)")
    print("=" * 50)
    model = load_model(FILTERED_MODEL, num_classes=3)
    y_true, y_pred, y_probs = evaluate(model, test_loader)
    acc = accuracy_score(y_true, y_pred)
    results['Filtered'] = {'accuracy': acc * 100, 'y_true': y_true, 'y_pred': y_pred, 'y_probs': y_probs}
    print(f"  Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    plot_confusion_matrix(y_true, y_pred, 'filtered_confusion_matrix.png', 'Filtered')
    plot_per_class_accuracy(y_true, y_pred, 'filtered_per_class_accuracy.png', 'Filtered')
    plot_confidence_distribution(y_true, y_pred, y_probs, 'filtered_confidence_distribution.png', 'Filtered')

    # For each model
    for name, data in results.items():
        y_true = data['y_true']
        y_pred = data['y_pred']
        
        print(f"\n{name} Model:")
        print(f"  Accuracy: {accuracy_score(y_true, y_pred):.4f}")
        print(f"  F1 (weighted): {f1_score(y_true, y_pred, average='weighted'):.4f}")
        print(f"  F1 (macro): {f1_score(y_true, y_pred, average='macro'):.4f}")
        print(classification_report(y_true, y_pred, zero_division=0))



    # Comparison chart
    comparison_results = {k: {'accuracy': v['accuracy']} for k, v in results.items()}
    plot_comparison_chart(comparison_results, 'comparison_chart.png')
    
    # Save results
    with open('results.json', 'w') as f:
        json.dump({k: {'accuracy': v['accuracy']} for k, v in results.items()}, f, indent=2)
    
    print("\n" + "=" * 50)
    print("EVALUATION COMPLETE!")
    print("=" * 50)
    for name, data in results.items():
        print(f"{name}: {data['accuracy']:.2f}%")
    print("=" * 50)



if __name__ == "__main__":
    main()