import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import xgboost as xgb
import time

# ============================================================
# PATHS
# ============================================================

RAW_TRAIN = r"C:\Users\Einestein\Desktop\VIT-GAN\CICIOT\new-ciciot\CICIOT23\train\train.csv"
RAW_TEST = r"C:\Users\Einestein\Desktop\VIT-GAN\CICIOT\new-ciciot\CICIOT23\test\test.csv"

# ============================================================
# LOAD DATA
# ============================================================

def load_raw_data(csv_path, label_col='label'):
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path, low_memory=False)
    
    # Encode labels
    le = LabelEncoder()
    labels = le.fit_transform(df[label_col].astype(str))
    
    # Drop non-feature columns
    drop_cols = ['Flow ID', 'Src IP', 'Src Port', 'Dst IP', 'Dst Port', 'Timestamp', label_col]
    features = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
    
    # Keep only numeric columns
    features = features.select_dtypes(include=[np.number])
    
    # Handle infinite values
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(0)
    
    print(f"  Features: {features.shape[1]}, Samples: {len(features)}")
    print(f"  Classes: {len(le.classes_)}")
    return features.values, labels, le

print("Loading raw data...")
X_train, y_train, le = load_raw_data(RAW_TRAIN)
X_test, y_test, _ = load_raw_data(RAW_TEST)

# ============================================================
# CREATE POISONED DATA (Label Flipping on the Fly)
# ============================================================

def poison_labels(y, poison_rate=0.10):
    """Flip labels randomly"""
    y_poisoned = y.copy()
    n_samples = len(y)
    n_poison = int(n_samples * poison_rate)
    
    np.random.seed(42)
    poison_indices = np.random.choice(n_samples, size=n_poison, replace=False)
    
    # Flip labels
    classes = np.unique(y)
    for idx in poison_indices:
        current_label = y[idx]
        possible_labels = [c for c in classes if c != current_label]
        y_poisoned[idx] = np.random.choice(possible_labels)
    
    print(f"Poisoned {n_poison} samples ({poison_rate*100:.0f}%)")
    return y_poisoned

y_train_poisoned = poison_labels(y_train, poison_rate=0.10)

# ============================================================
# TRAIN XGBOOST
# ============================================================

def train_xgboost(X_train, y_train, X_test, y_test, name="Model"):
    print(f"\n{'='*50}")
    print(f"Training XGBoost - {name}")
    print(f"{'='*50}")
    
    start_time = time.time()
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='mlogloss'
    )
    
    model.fit(X_train_scaled, y_train)
    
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

_, _, results_clean = train_xgboost(X_train, y_train, X_test, y_test, "Clean Data")
_, _, results_poisoned = train_xgboost(X_train, y_train_poisoned, X_test, y_test, "Poisoned Data")

# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 50)
print("XGBoost COMPARISON (Raw Data, 33 Classes)")
print("=" * 50)
print(f"Clean Model:     Accuracy: {results_clean['accuracy']*100:.2f}%, F1-Macro: {results_clean['f1_macro']:.4f}")
print(f"Poisoned Model:  Accuracy: {results_poisoned['accuracy']*100:.2f}%, F1-Macro: {results_poisoned['f1_macro']:.4f}")
print(f"Drop:            {results_clean['accuracy'] - results_poisoned['accuracy']:.2%}")
print("=" * 50)