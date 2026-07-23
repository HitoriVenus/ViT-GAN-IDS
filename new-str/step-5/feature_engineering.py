
import pandas as pd
import numpy as np

def engineer_features(df):
    """
    Add engineered features to the dataset.
    """
    df_new = df.copy()
    
    # ============================================================
    # RATIO FEATURES
    # ============================================================
    
    # Protocol ratios
    df_new['Rate_per_Protocol'] = df_new['Rate'] / (df_new['TCP'] + df_new['UDP'] + 1)
    df_new['TCP_Ratio'] = df_new['TCP'] / (df_new['TCP'] + df_new['UDP'] + df_new['ICMP'] + 1)
    df_new['UDP_Ratio'] = df_new['UDP'] / (df_new['TCP'] + df_new['UDP'] + df_new['ICMP'] + 1)
    
    # Flag ratios
    df_new['ACK_SYN_Ratio'] = df_new['ack_count'] / (df_new['syn_count'] + 1)
    df_new['FIN_RST_Ratio'] = df_new['fin_count'] / (df_new['rst_count'] + 1)
    df_new['SYN_RST_Ratio'] = df_new['syn_count'] / (df_new['rst_count'] + 1)
    df_new['ACK_FIN_Ratio'] = df_new['ack_count'] / (df_new['fin_count'] + 1)
    
    # ============================================================
    # INTERACTION FEATURES
    # ============================================================
    
    # Protocol × Flag combinations
    df_new['TCP_SYN'] = df_new['TCP'] * df_new['syn_flag_number']
    df_new['TCP_ACK'] = df_new['TCP'] * df_new['ack_flag_number']
    df_new['TCP_RST'] = df_new['TCP'] * df_new['rst_flag_number']
    df_new['UDP_ACK'] = df_new['UDP'] * df_new['ack_flag_number']
    df_new['HTTP_ACK'] = df_new['HTTP'] * df_new['ack_count']
    df_new['HTTPS_SYN'] = df_new['HTTPS'] * df_new['syn_count']
    
    # ============================================================
    # SPREAD / STATISTICAL FEATURES
    # ============================================================
    
    df_new['Size_Spread'] = df_new['Max'] - df_new['Min']
    df_new['Variance_Scale'] = df_new['Variance'] / (df_new['AVG'] + 1)
    df_new['IAT_Spread'] = df_new['IAT'] * df_new['Number']
    df_new['Std_Scale'] = df_new['Std'] / (df_new['AVG'] + 1)
    df_new['Tot_Size_Per_Packet'] = df_new['Tot size'] / (df_new['Number'] + 1)
    df_new['Rate_Per_Size'] = df_new['Rate'] / (df_new['Tot size'] + 1)
    
    # ============================================================
    # LOG TRANSFORMATIONS (for skewed features)
    # ============================================================
    
    df_new['Log_Rate'] = np.log1p(df_new['Rate'])
    df_new['Log_Size'] = np.log1p(df_new['Tot size'])
    df_new['Log_IAT'] = np.log1p(df_new['IAT'])
    df_new['Log_Variance'] = np.log1p(df_new['Variance'])
    
    # ============================================================
    # BINARY / THRESHOLD FEATURES
    # ============================================================
    
    # Is this a high-rate attack?
    df_new['High_Rate'] = (df_new['Rate'] > df_new['Rate'].median()).astype(int)
    df_new['High_Variance'] = (df_new['Variance'] > df_new['Variance'].median()).astype(int)
    df_new['Large_Size'] = (df_new['Tot size'] > df_new['Tot size'].median()).astype(int)
    
    # ============================================================
    # PROTOCOL FLAGS (already have binary protocol columns)
    # ============================================================
    
    # Count how many protocols are active
    
    all_protocol_cols = ['TCP', 'UDP', 'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC', 'DHCP', 'ARP', 'ICMP', 'IGMP', 'IPv', 'LLC']
    protocol_cols = [col for col in all_protocol_cols if col in df.columns]
    df_new['Protocol_Count'] = df_new[protocol_cols].sum(axis=1)
    
    # Count how many flags are active
    flag_cols = ['fin_flag_number', 'syn_flag_number', 'rst_flag_number', 'psh_flag_number', 'ack_flag_number', 'ece_flag_number', 'cwr_flag_number']
    df_new['Flag_Count'] = df_new[flag_cols].sum(axis=1)
    
    return df_new




# from pca_features import generate_pca_features, transform_pca
# import pandas as pd
# import numpy as np
# import joblib
# import os
# import torch
# from autoencoder import train_autoencoder, extract_latent_features, Autoencoder
# from umap_features import generate_umap_features, transform_umap
# from anomaly_features import generate_anomaly_features

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# # ============================================================
# # LOAD AUTOENCODER FROM CHECKPOINT
# # ============================================================

# def load_autoencoder(input_dim, latent_dim=32, checkpoint_path="./models/autoencoder_final.pth"):
#     """Load trained autoencoder from checkpoint"""
#     model = Autoencoder(input_dim, latent_dim).to(device)
    
#     if os.path.exists(checkpoint_path):
#         model.load_state_dict(torch.load(checkpoint_path, map_location=device))
#         print(f"Loaded model from {checkpoint_path}")
#     else:
#         print(f"Model not found at {checkpoint_path}")
    
#     return model

# # ============================================================
# # ENHANCED FEATURE ENGINEERING
# # ============================================================



# def engineer_features(df, train_mode=True, pca_dims=32, umap_dims=10):
#     print("=" * 50)
#     print("ENHANCED FEATURE ENGINEERING (PCA + UMAP)")
#     print("=" * 50)
    
#     X = df.drop(columns=['label', 'Group', 'Group_Encoded'], errors='ignore')
#     print(f"Original features: {X.shape[1]}")
    
#     # 1. PCA features (instead of autoencoder)
#     if train_mode:
#         print("\nGenerating PCA features...")
#         pca_features, pca, scaler = generate_pca_features(X.values, n_components=pca_dims)
#     else:
#         print("\nLoading PCA...")
#         pca = joblib.load("./models/pca.pkl")
#         scaler = joblib.load("./models/pca_scaler.pkl")
#         pca_features = transform_pca(X.values, pca, scaler)
    
#     pca_df = pd.DataFrame(pca_features, columns=[f'PCA_{i}' for i in range(pca_dims)])
    
#     # 2. UMAP features (optional, skip if too slow)
#     # 3. Anomaly features (optional)
    
#     # Combine
#     result = pd.concat([X.reset_index(drop=True), pca_df], axis=1)
    
#     for col in ['label', 'Group', 'Group_Encoded']:
#         if col in df.columns:
#             result[col] = df[col].values
    
#     print(f"Total features: {result.shape[1] - 3}")
#     return result


