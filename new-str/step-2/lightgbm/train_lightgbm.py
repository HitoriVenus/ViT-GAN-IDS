import numpy as np
import lightgbm as lgb
from sklearn.metrics import accuracy_score
import time

# Load data
X_train = np.load("./new-str/step-1/preprocess_pipeline/X_train.npy")
X_test = np.load("./new-str/step-1/preprocess_pipeline/X_test.npy")
y_train = np.load("./new-str/step-1/preprocess_pipeline/y_train.npy")
y_test = np.load("./new-str/step-1/preprocess_pipeline/y_test.npy")

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# LightGBM with GPU
start = time.time()
model = lgb.LGBMClassifier(
    n_estimators=500,
    num_leaves=31,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    device='gpu',
    gpu_use_dp=False,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

print("Training LightGBM with GPU...")
model.fit(X_train, y_train)
train_time = time.time() - start

# Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\nTraining time: {train_time:.2f}s")
print(f"LightGBM Accuracy: {acc:.2%}")