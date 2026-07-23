import sys
sys.path.append(r"C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-2\STD_IDS")

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import argparse
import json

# ============================================================
# PARSE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument('--model-path', type=str, required=True)
parser.add_argument('--data-path', type=str, required=True)
parser.add_argument('--num-classes', type=int, default=7)
parser.add_argument('--image-size', type=int, default=16)
parser.add_argument('--batch-size', type=int, default=256)
parser.add_argument('--output-dir', type=str, default='./evaluation_results')
args = parser.parse_args()

# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(args.output_dir, exist_ok=True)

# ============================================================
# LOAD MODEL (from vit_pytorch)
# ============================================================

def load_model(model_path, num_classes, image_size):
    from vit_pytorch.simple_vit import SimpleViT
    
    # Create model with exact checkpoint parameters
    model = SimpleViT(
        num_classes=num_classes,
        image_size=image_size,
        patch_size=1,
        dim=64,
        depth=1,
        heads=4,  # This should be 4
        mlp_dim=128,
        channels=1
    )
    
    # Force the model to use the correct heads
    # The checkpoint shows to_qkv is 384, which is 64 * 4 * 1.5
    # So heads=4 is correct
    
    model.to(DEVICE)
    
    checkpoint = torch.load(model_path, map_location=DEVICE)
    
    # Load only matching keys
    model_dict = model.state_dict()
    filtered_dict = {k: v for k, v in checkpoint.items() if k in model_dict and model_dict[k].shape == v.shape}
    
    model_dict.update(filtered_dict)
    model.load_state_dict(model_dict)
    
    model.eval()
    print(f"Model loaded from {model_path}")
    print(f"Loaded {len(filtered_dict)}/{len(checkpoint)} layers")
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
# PLOTS
# ============================================================

def plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(args.num_classes), 
                yticklabels=range(args.num_classes))
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_per_class_accuracy(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    class_acc = cm.diagonal() / cm.sum(axis=1)
    classes = range(len(class_acc))
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(classes, class_acc, color='skyblue')
    plt.ylim(0, 1)
    plt.xlabel('Class')
    plt.ylabel('Accuracy')
    plt.title('Per-Class Accuracy')
    plt.xticks(classes)
    
    for bar, acc in zip(bars, class_acc):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                 f'{acc:.2%}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_confidence_distribution(y_true, y_pred, y_probs, save_path):
    correct = y_pred == y_true
    confidences = np.max(y_probs, axis=1)
    
    plt.figure(figsize=(10, 6))
    plt.hist(confidences[correct], bins=20, alpha=0.5, label='Correct', color='green')
    plt.hist(confidences[~correct], bins=20, alpha=0.5, label='Incorrect', color='red')
    plt.xlabel('Confidence')
    plt.ylabel('Count')
    plt.title('Confidence Distribution')
    plt.legend()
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
    
    # Load model
    model = load_model(args.model_path, args.num_classes, args.image_size)
    
    # Load data
    print(f"Loading data from {args.data_path}...")
    transform = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor()
    ])
    
    # dataset = datasets.ImageFolder(args.data_path, transform=transform)
    from training.preload_dataset import MMapNPYDataset

    dataset = MMapNPYDataset(args.data_path)

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    print(f"Samples: {len(dataset)}")
    
    # Evaluate
    print("Evaluating...")
    y_true, y_pred, y_probs = evaluate(model, dataloader)
    
    # Metrics
    acc = accuracy_score(y_true, y_pred)
    print(f"\nValidation Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    
    # Classification report
    print("\n" + "=" * 50)
    print("CLASSIFICATION REPORT")
    print("=" * 50)
    print(classification_report(y_true, y_pred, digits=4))
    
    # Save results
    model_name = os.path.basename(os.path.dirname(args.model_path))
    np.save(os.path.join(args.output_dir, f"{model_name}_y_true.npy"), y_true)
    np.save(os.path.join(args.output_dir, f"{model_name}_y_pred.npy"), y_pred)
    np.save(os.path.join(args.output_dir, f"{model_name}_y_probs.npy"), y_probs)
    
    # Generate plots
    plot_confusion_matrix(y_true, y_pred, os.path.join(args.output_dir, f"{model_name}_confusion_matrix.png"))
    plot_per_class_accuracy(y_true, y_pred, os.path.join(args.output_dir, f"{model_name}_per_class_accuracy.png"))
    plot_confidence_distribution(y_true, y_pred, y_probs, os.path.join(args.output_dir, f"{model_name}_confidence_distribution.png"))
    
    # Save metrics
    with open(os.path.join(args.output_dir, f"{model_name}_metrics.json"), "w") as f:
        json.dump({
            "accuracy": float(acc),
            "num_samples": len(dataset),
            "model_path": args.model_path,
            "data_path": args.data_path
        }, f, indent=2)
    
    print(f"\nResults saved to {args.output_dir}")
    print("=" * 50)

if __name__ == "__main__":
    main()