import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import time

# ============================================================
# PATHS
# ============================================================

CLEAN_CSV = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\poisond\train_grouped_7.csv"
POISONED_CSV = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\poisond\train_poisond.csv"
TEST_CSV = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\poisond\test_grouped_7.csv"

# ============================================================
# LOAD DATA
# ============================================================

def load_data(csv_path):
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path, low_memory=False)
    
    # Remove Perfect_Predictor
    if 'Perfect_Predictor' in df.columns:
        df = df.drop(columns=['Perfect_Predictor'])
        print("  Removed Perfect_Predictor")
    
    # Only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    
    # Get labels
    if 'Class_3' in numeric_df.columns:
        labels = numeric_df['Class_3'].values
        features = numeric_df.drop(columns=['Class_3'], errors='ignore')
    elif 'Group_Encoded' in numeric_df.columns:
        labels = numeric_df['Group_Encoded'].values
        features = numeric_df.drop(columns=['Group_Encoded'], errors='ignore')
    else:
        raise ValueError("No label column found")
    
    # Handle infinite values
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(0)
    
    print(f"  Features: {features.shape[1]}, Samples: {len(features)}")
    return features.values, labels

# ============================================================
# LOAD DATA
# ============================================================

print("Loading data...")
X_clean, y_clean = load_data(CLEAN_CSV)
X_poisoned, y_poisoned = load_data(POISONED_CSV)
X_test, y_test = load_data(TEST_CSV)

# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

def train_random_forest(X_train, y_train, X_test, y_test, name="Model"):
    print(f"\n{'='*50}")
    print(f"Training Random Forest - {name}")
    print(f"{'='*50}")
    
    start_time = time.time()
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    elapsed = time.time() - start_time
    print(f"Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"F1-Macro: {f1_macro:.4f}")
    print(f"F1-Weighted: {f1_weighted:.4f}")
    print(f"Time: {elapsed:.2f}s")
    
    return model, scaler, {'accuracy': acc, 'f1_macro': f1_macro, 'f1_weighted': f1_weighted}

# ============================================================
# TRAIN
# ============================================================

_, _, results_clean = train_random_forest(X_clean, y_clean, X_test, y_test, "Clean Data")
_, _, results_poisoned = train_random_forest(X_poisoned, y_poisoned, X_test, y_test, "Poisoned Data")

# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 50)
print("RANDOM FOREST COMPARISON")
print("=" * 50)
print(f"Clean Model:     Accuracy: {results_clean['accuracy']*100:.2f}%, F1-Macro: {results_clean['f1_macro']:.4f}")
print(f"Poisoned Model:  Accuracy: {results_poisoned['accuracy']*100:.2f}%, F1-Macro: {results_poisoned['f1_macro']:.4f}")
print(f"Drop:            {results_clean['accuracy'] - results_poisoned['accuracy']:.2%}")
print("=" * 50)