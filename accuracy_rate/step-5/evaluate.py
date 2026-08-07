
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import json

# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 3
IMAGE_SIZE = 16
BATCH_SIZE = 1024

# Paths
TEST_PATH = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\filtered_3class\test"
CLEAN_MODEL = r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-2\STD_IDS\checkpoints\SimpleViT\acc_base\SimpleViT_BE0_BL0.2070_BA95.70.pt"
POISONED_MODEL = r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-2\STD_IDS\checkpoints\SimpleViT\SimpleViT_is16_ps1_ch1_nc7_dim64_md128_dp1_h2_bs1024_epo5_20260804_102401\SimpleViT_BE5_BL0.8783_BA72.69.pt"
FILTERED_MODEL = r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-2\STD_IDS\checkpoints\SimpleViT\SimpleViT_is16_ps1_ch1_nc3_dim64_md128_dp1_h2_bs1024_epo5_20260806_055225\SimpleViT_BE5_BL0.2121_BA95.70.pt"

# ============================================================
# LOAD MODEL
# ============================================================

def load_model(model_path):
    from vit_pytorch.simple_vit import SimpleViT
    
    model = SimpleViT(
        num_classes=NUM_CLASSES,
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

def plot_confusion_matrix(y_true, y_pred, title, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=range(NUM_CLASSES),
                yticklabels=range(NUM_CLASSES))
    plt.title(f'Confusion Matrix - {title}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_per_class_accuracy(cm, title, save_path):
    class_acc = cm.diagonal() / cm.sum(axis=1)
    plt.figure(figsize=(8, 6))
    bars = plt.bar(range(NUM_CLASSES), class_acc, color='skyblue')
    plt.ylim(0, 1)
    plt.xlabel('Class')
    plt.ylabel('Accuracy')
    plt.title(f'Per-Class Accuracy - {title}')
    plt.xticks(range(NUM_CLASSES), ['NORMAL', 'ATTACK', 'OTHER'])
    
    for bar, acc in zip(bars, class_acc):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{acc:.2%}', ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_confidence_distribution(y_true, y_pred, y_probs, title, save_path):
    correct = y_pred == y_true
    confidences = np.max(y_probs, axis=1)
    
    plt.figure(figsize=(8, 6))
    plt.hist(confidences[correct], bins=20, alpha=0.5, label='Correct', color='green')
    plt.hist(confidences[~correct], bins=20, alpha=0.5, label='Incorrect', color='red')
    plt.xlabel('Confidence')
    plt.ylabel('Count')
    plt.title(f'Confidence Distribution - {title}')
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
    # Load test data
    transform = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor()
    ])
    test_dataset = datasets.ImageFolder(TEST_PATH, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    results = {}
    
    # Evaluate each model
    for name, model_path in [('Clean', CLEAN_MODEL), ('Poisoned', POISONED_MODEL), ('Filtered', FILTERED_MODEL)]:
        print(f"\nEvaluating {name} model...")
        model = load_model(model_path)
        y_true, y_pred, y_probs = evaluate(model, test_loader)
        
        acc = accuracy_score(y_true, y_pred)
        results[name] = {'accuracy': acc * 100, 'y_true': y_true, 'y_pred': y_pred, 'y_probs': y_probs}
        
        print(f"  Accuracy: {acc:.4f} ({acc*100:.2f}%)")
        
        # Generate plots
        plot_confusion_matrix(y_true, y_pred, name, f'{name.lower()}_confusion_matrix.png')
        cm = confusion_matrix(y_true, y_pred)
        plot_per_class_accuracy(cm, name, f'{name.lower()}_per_class_accuracy.png')
        plot_confidence_distribution(y_true, y_pred, y_probs, name, f'{name.lower()}_confidence_distribution.png')
    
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