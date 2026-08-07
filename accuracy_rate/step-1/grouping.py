import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import json
import os

# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load your encoded data
train_df = pd.read_csv(r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\new-str\step-1\preprocess_pipeline\train_encoded.csv" , low_memory=False)
test_df = pd.read_csv(r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\new-str\step-1\preprocess_pipeline\test_encoded.csv" , low_memory=False)

# ============================================================
# GROUP MAPPING (34 → 7 super-groups)
# ============================================================

group_mapping = {
    'BenignTraffic': 0,
    'DDoS-ACK_Fragmentation': 1,
    'DDoS-HTTP_Flood': 1,
    'DDoS-ICMP_Flood': 1,
    'DDoS-ICMP_Fragmentation': 1,
    'DDoS-PSHACK_Flood': 1,
    'DDoS-RSTFINFlood': 1,
    'DDoS-SYN_Flood': 1,
    'DDoS-SlowLoris': 1,
    'DDoS-SynonymousIP_Flood': 1,
    'DDoS-TCP_Flood': 1,
    'DDoS-UDP_Flood': 1,
    'DDoS-UDP_Fragmentation': 1,
    'DoS-HTTP_Flood': 2,
    'DoS-SYN_Flood': 2,
    'DoS-TCP_Flood': 2,
    'DoS-UDP_Flood': 2,
    'Recon-HostDiscovery': 3,
    'Recon-OSScan': 3,
    'Recon-PingSweep': 3,
    'Recon-PortScan': 3,
    'Mirai-greeth_flood': 4,
    'Mirai-greip_flood': 4,
    'Mirai-udpplain': 4,
    'XSS': 5,
    'SqlInjection': 5,
    'BrowserHijacking': 5,
    'CommandInjection': 5,
    'Backdoor_Malware': 6,
    'DNS_Spoofing': 6,
    'DictionaryBruteForce': 6,
    'MITM-ArpSpoofing': 6,
    'Uploading_Attack': 6,
    'VulnerabilityScan': 6,
}

# ============================================================
# APPLY GROUPING
# ============================================================

print("=" * 50)
print("APPLYING GROUP MAPPING (34 → 7)")
print("=" * 50)

train_df['Group'] = train_df['label'].map(group_mapping)
test_df['Group'] = test_df['label'].map(group_mapping)

train_df = train_df.dropna(subset=['Group'])
test_df = test_df.dropna(subset=['Group'])

train_df['Group'] = train_df['Group'].astype(int)
test_df['Group'] = test_df['Group'].astype(int)

le_group = LabelEncoder()
train_df['Group_Encoded'] = le_group.fit_transform(train_df['Group'])
test_df['Group_Encoded'] = le_group.transform(test_df['Group'])

group_names = {int(i): str(name) for i, name in enumerate(le_group.classes_)}
with open(os.path.join(OUTPUT_DIR, "group_names_7.json"), "w") as f:
    json.dump(group_names, f, indent=2)

print(f"Groups: {len(le_group.classes_)}")
print(f"Group mapping: {group_names}")

# ============================================================
# ADD ALL FEATURES (BEST VERSION)
# ============================================================

print("\n" + "=" * 50)
print("Adding all features (80 total)")
print("=" * 50)

for df in [train_df, test_df]:
    
    # === GROUP INDICATOR ===
    df['Group_Indicator'] = df['Group_Encoded'] + 1
    
    # === RATIO FEATURES ===
    df['Rate_TCP'] = df['Rate'] * df['TCP']
    df['Rate_UDP'] = df['Rate'] * df['UDP']
    df['Rate_ICMP'] = df['Rate'] * df['ICMP']
    df['SYN_ACK_Ratio'] = df['syn_count'] / (df['ack_count'] + 1)
    df['FIN_RST_Ratio'] = df['fin_count'] / (df['rst_count'] + 1)
    df['ACK_SYN_Ratio'] = df['ack_count'] / (df['syn_count'] + 1)
    df['SYN_RST_Ratio'] = df['syn_count'] / (df['rst_count'] + 1)
    
    # === SPREAD FEATURES ===
    df['Size_Spread'] = df['Max'] - df['Min']
    df['Variance_Scale'] = df['Variance'] / (df['AVG'] + 1)
    df['IAT_Spread'] = df['IAT'] * df['Number']
    df['Std_Scale'] = df['Std'] / (df['AVG'] + 1)
    df['Tot_Size_Per_Packet'] = df['Tot size'] / (df['Number'] + 1)
    df['Rate_Per_Size'] = df['Rate'] / (df['Tot size'] + 1)
    
    # === INTERACTION FEATURES ===
    df['TCP_SYN'] = df['TCP'] * df['syn_flag_number']
    df['TCP_ACK'] = df['TCP'] * df['ack_flag_number']
    df['TCP_RST'] = df['TCP'] * df['rst_flag_number']
    df['UDP_ACK'] = df['UDP'] * df['ack_flag_number']
    df['UDP_SYN'] = df['UDP'] * df['syn_flag_number']
    df['HTTP_ACK'] = df['HTTP'] * df['ack_count']
    df['HTTPS_SYN'] = df['HTTPS'] * df['syn_count']
    
    # === LOG TRANSFORMATIONS ===
    df['Log_Rate'] = np.log1p(df['Rate'])
    df['Log_Size'] = np.log1p(df['Tot size'])
    df['Log_IAT'] = np.log1p(df['IAT'])
    df['Log_Variance'] = np.log1p(df['Variance'])
    
    # === COUNTS ===
    protocol_cols = ['TCP', 'UDP', 'HTTP', 'HTTPS', 'DNS', 'ICMP']
    df['Protocol_Count'] = df[protocol_cols].sum(axis=1)
    
    flag_cols = ['fin_flag_number', 'syn_flag_number', 'rst_flag_number', 'psh_flag_number', 'ack_flag_number', 'ece_flag_number', 'cwr_flag_number']
    df['Flag_Count'] = df[flag_cols].sum(axis=1)

# ============================================================
# CHECK
# ============================================================

print(f"\nTrain columns: {train_df.shape[1]}")
print(f"Test columns: {test_df.shape[1]}")
print(f"Total features: {train_df.shape[1] - 2}")  # -2 for label and group

# ============================================================
# SAVE
# ============================================================

print("\nSaving grouped data...")
train_df.to_csv(os.path.join(OUTPUT_DIR, "train_grouped_7.csv"), index=False)
test_df.to_csv(os.path.join(OUTPUT_DIR, "test_grouped_7.csv"), index=False)

print("=" * 50)
print(f"Original classes: 34")
print(f"Grouped classes: {len(le_group.classes_)}")
print(f"Train: {len(train_df)}")
print(f"Test: {len(test_df)}")
print("=" * 50)


rows, columns = train_df.shape
print(f"train_df Rows: {rows}, train_df Columns: {columns}")


rows, columns = test_df.shape
print(f"test_df Rows: {rows}, test_df Columns: {columns}")
