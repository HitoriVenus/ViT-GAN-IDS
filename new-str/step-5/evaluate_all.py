import os
import subprocess
import json

# ============================================================
# CONFIGURATION
# ============================================================

CHECKPOINT_DIR = "./checkpoints/SimpleViT"
DATA_PATHS = {
    "clean": "./new-str/step-1/preprocess_pipeline/train_images/data",
    "poisoned": "./new-str/step-1/preprocess_pipeline/poisoned_images/data",
    "filtered": "./filtered_dataset"
}

OUTPUT_DIR = "./evaluation_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# FIND LATEST CHECKPOINT FOR EACH MODEL
# ============================================================

def find_latest_checkpoint(model_name):
    """Find the latest checkpoint for a given model"""
    import glob
    pattern = os.path.join(CHECKPOINT_DIR, f"*{model_name}*", "checkpoint_latest.pt")
    files = glob.glob(pattern)
    if not files:
        return None
    return max(files, key=os.path.getmtime)

# ============================================================
# RUN EVALUATION
# ============================================================

results = {}

for name, data_path in DATA_PATHS.items():
    print(f"\n{'='*50}")
    print(f"Evaluating: {name.upper()}")
    print(f"{'='*50}")
    
    # Find checkpoint
    checkpoint = find_latest_checkpoint(name)
    if not checkpoint:
        print(f"⚠️ No checkpoint found for {name}")
        continue
    
    print(f"Checkpoint: {checkpoint}")
    print(f"Data: {data_path}")
    
    # Run evaluation
    cmd = [
        "python", "evaluate_model.py",
        "--model-path", checkpoint,
        "--data-path", data_path,
        "--output-dir", os.path.join(OUTPUT_DIR, name)
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"✅ {name} evaluation complete")
        
        # Load results
        with open(os.path.join(OUTPUT_DIR, name, "metrics.json"), "r") as f:
            results[name] = json.load(f)
            
    except subprocess.CalledProcessError as e:
        print(f"❌ {name} evaluation failed: {e}")

# ============================================================
# COMPARE RESULTS
# ============================================================

print("\n" + "=" * 50)
print("COMPARISON SUMMARY")
print("=" * 50)

for name, data in results.items():
    print(f"{name.upper()}: {data['accuracy']*100:.2f}%")

# Generate comparison bar chart
if results:
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(8, 6))
    names = [k.upper() for k in results.keys()]
    accuracies = [v['accuracy']*100 for v in results.values()]
    
    bars = plt.bar(names, accuracies, color=['green', 'red', 'blue'])
    plt.ylabel('Accuracy (%)')
    plt.title('ViT Performance Comparison')
    plt.ylim(0, 100)
    
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                 f'{acc:.2f}%', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "comparison_chart.png"), dpi=300)
    print(f"\nComparison chart saved to {os.path.join(OUTPUT_DIR, 'comparison_chart.png')}")