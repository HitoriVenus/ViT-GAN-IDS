import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import time

print("=" * 50)
print("LIGHTGBM WITH GPU (15 GROUPS)")
print("=" * 50)

# Load data
df = pd.read_csv("./STD_IDS/CICIoT/train/train_balanced_5000.csv")

# Group mapping
group_mapping = {
    0: 'BACKDOOR', 1: 'BENIGN', 2: 'BROWSER', 3: 'COMMAND',
    4: 'DDOS', 5: 'DDOS', 6: 'DDOS', 7: 'DDOS', 8: 'DDOS',
    9: 'DDOS', 10: 'DDOS', 11: 'DDOS', 12: 'DDOS', 13: 'DDOS',
    14: 'DDOS', 15: 'DDOS', 16: 'BRUTEFORCE', 17: 'DNS',
    18: 'DOS', 19: 'DOS', 20: 'DOS', 21: 'DOS',
    22: 'MIRAI', 23: 'MIRAI', 24: 'MIRAI',
    25: 'MITM', 26: 'RECON', 27: 'RECON', 28: 'RECON', 29: 'RECON',
    30: 'SQL', 31: 'UPLOAD', 32: 'VULNERABILITY', 33: 'XSS'
}

df['Grouped'] = df['Label'].map(group_mapping)
le = LabelEncoder()
df['Grouped_Encoded'] = le.fit_transform(df['Grouped'])

print(f"Grouped classes: {df['Grouped'].nunique()}")

# Use all features
X = df.drop(columns=['Label', 'Grouped', 'Grouped_Encoded']).values
y = df['Grouped_Encoded'].values

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {len(X_train)}, Test: {len(X_test)}")
print(f"Features: {X.shape[1]}")

# LightGBM with GPU
start = time.time()
model = lgb.LGBMClassifier(
    n_estimators=500,
    num_leaves=31,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    device='gpu',           # Enable GPU
    gpu_use_dp=False,       # Use float32 (faster)
    random_state=42,
    n_jobs=-1,
    verbosity=-1            # Reduce warnings
)

print("\nTraining LightGBM with GPU...")
model.fit(X_train, y_train)
train_time = time.time() - start

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\nTraining time: {train_time:.2f}s")
print(f"LightGBM Accuracy: {acc:.2%}")