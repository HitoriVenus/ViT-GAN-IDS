from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import numpy as np
import joblib
import os

def generate_pca_features(X, n_components=32):
    print("=" * 50)
    print("GENERATING PCA FEATURES")
    print("=" * 50)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=n_components, random_state=42)
    pca_features = pca.fit_transform(X_scaled)
    
    print(f"Explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    
    os.makedirs("./models", exist_ok=True)
    joblib.dump(pca, "./models/pca.pkl")
    joblib.dump(scaler, "./models/pca_scaler.pkl")
    
    return pca_features, pca, scaler

def transform_pca(X, pca, scaler):
    X_scaled = scaler.transform(X)
    return pca.transform(X_scaled)