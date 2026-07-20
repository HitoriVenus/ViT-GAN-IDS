import xgboost as xgb
import numpy as np
from sklearn.metrics import accuracy_score
import time

# Load data
X_train = np.load("./new-str/step-1/preprocess_pipeline/X_train.npy")
X_test = np.load("./new-str/step-1/preprocess_pipeline/X_test.npy")
y_train = np.load("./new-str/step-1/preprocess_pipeline/y_train.npy")
y_test = np.load("./new-str/step-1/preprocess_pipeline/y_test.npy")

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# XGBoost with GPU
start = time.time()
model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    tree_method='hist',
    device='cuda',
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

print("Training XGBoost with GPU...")
model.fit(X_train, y_train)
train_time = time.time() - start

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\nTraining time: {train_time:.2f}s")
print(f"XGBoost Accuracy: {acc:.2%}")