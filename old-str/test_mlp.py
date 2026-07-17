import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from collections import Counter

print("=" * 50)
print("MLP ON RAW TABULAR DATA")
print("=" * 50)

# Load data
df = pd.read_csv("./STD_IDS/CICIoT/train/train_balanced_5000.csv")
print(f"Total samples: {len(df)}")
print(f"Classes: {df['Label'].nunique()}")

# Separate features and labels
X = df.drop(columns=['Label']).values
y = df['Label'].values

print(f"Features: {X.shape[1]}")
print(f"Class distribution: {Counter(y).most_common(3)}")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# MLP
mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    max_iter=100,
    random_state=42,
    verbose=True
)
mlp.fit(X_train, y_train)

# Evaluate
y_pred = mlp.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("\n" + "=" * 50)
print(f"MLP Accuracy: {acc:.2%}")
print("=" * 50)
print("\nClassification Report (first 5 classes):")
print(classification_report(y_test, y_pred, zero_division=0)[:500])