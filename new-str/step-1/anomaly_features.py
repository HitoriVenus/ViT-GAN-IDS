from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os

def generate_anomaly_features(X):
    """
    Generate Isolation Forest and LOF scores
    """
    print("=" * 50)
    print("GENERATING ANOMALY FEATURES")
    print("=" * 50)
    
    # Scale data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Isolation Forest
    print("Fitting Isolation Forest...")
    iso_forest = IsolationForest(
        n_estimators=100,
        contamination='auto',
        random_state=42
    )
    iso_scores = iso_forest.fit_predict(X_scaled)
    iso_scores = np.where(iso_scores == 1, 0, 1)  # 0 = normal, 1 = anomaly
    
    # Local Outlier Factor
    print("Fitting LOF...")
    lof = LocalOutlierFactor(
        n_neighbors=20,
        contamination='auto',
        novelty=False
    )
    lof_scores = lof.fit_predict(X_scaled)
    lof_scores = np.where(lof_scores == 1, 0, 1)  # 0 = normal, 1 = anomaly
    
    # Negative outlier factor (lower = more anomalous)
    lof_neg = lof.negative_outlier_factor_
    
    # Save
    os.makedirs("./models", exist_ok=True)
    joblib.dump(iso_forest, "./models/isolation_forest.pkl")
    joblib.dump(lof, "./models/lof.pkl")
    joblib.dump(scaler, "./models/anomaly_scaler.pkl")
    
    result = pd.DataFrame({
        'Isolation_Forest': iso_scores,
        'LOF_Score': lof_scores,
        'LOF_Negative': lof_neg
    })
    
    print(f"Anomaly features shape: {result.shape}")
    print(f"Isolation Forest anomalies: {iso_scores.sum()}")
    print(f"LOF anomalies: {lof_scores.sum()}")
    
    return result