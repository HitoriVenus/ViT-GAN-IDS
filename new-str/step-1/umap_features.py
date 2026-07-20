import umap
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os

def generate_umap_features(X, n_components=10, n_neighbors=30, min_dist=0.1):
    """
    Generate UMAP embedding features
    """
    print("=" * 50)
    print("GENERATING UMAP FEATURES")
    print("=" * 50)
    
    # Scale data for UMAP
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Fit UMAP
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=42,
        verbose=True
    )
    
    print(f"Fitting UMAP with {n_components} components...")
    embedding = reducer.fit_transform(X_scaled)
    
    # Save
    os.makedirs("./models", exist_ok=True)
    joblib.dump(reducer, "./models/umap_reducer.pkl")
    joblib.dump(scaler, "./models/umap_scaler.pkl")
    
    print(f"UMAP embedding shape: {embedding.shape}")
    
    return embedding, reducer, scaler

def transform_umap(X, reducer, scaler):
    """Transform new data using trained UMAP"""
    X_scaled = scaler.transform(X)
    return reducer.transform(X_scaled)