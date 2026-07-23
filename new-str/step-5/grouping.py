import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import json
import os

# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = "./new-str/step-1/preprocess_pipeline"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load your encoded data
validation_df = pd.read_csv(r"c:\Users\Einestein\Desktop\VIT-GAN\CICIOT\new-ciciot\CICIOT23\validation\validation.csv", low_memory=False)

# ============================================================
# GROUP MAPPING (34 → 7 super-groups, matching STD-IDS)
# ============================================================

group_mapping = {
    # Group 0: BENIGN
    'BenignTraffic': 0,
    
    # Group 1: DDOS (all DDoS attacks)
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
    
    # Group 2: DOS (all DoS attacks)
    'DoS-HTTP_Flood': 2,
    'DoS-SYN_Flood': 2,
    'DoS-TCP_Flood': 2,
    'DoS-UDP_Flood': 2,
    
    # Group 3: RECON (all Recon attacks)
    'Recon-HostDiscovery': 3,
    'Recon-OSScan': 3,
    'Recon-PingSweep': 3,
    'Recon-PortScan': 3,
    
    # Group 4: MIRAI (all Mirai attacks)
    'Mirai-greeth_flood': 4,
    'Mirai-greip_flood': 4,
    'Mirai-udpplain': 4,
    
    # Group 5: WEB (web-based attacks)
    'XSS': 5,
    'SqlInjection': 5,
    'BrowserHijacking': 5,
    'CommandInjection': 5,
    
    # Group 6: OTHER (remaining attacks)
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
print("APPLYING GROUP MAPPING (34 → 7 super-groups)")
print("=" * 50)

# Map labels to groups
validation_df['Group'] = validation_df['label'].map(group_mapping)


# Drop any unmapped rows
unmapped_val = validation_df[validation_df['Group'].isna()]


if len(unmapped_val) > 0:
    print(f"WARNING: {len(unmapped_val)} unmapped train samples")
    print(f"Examples: {unmapped_val['label'].unique()}")
    validation_df = validation_df.dropna(subset=['Group'])




    

validation_df['Group'] = validation_df['Group'].astype(int)


# Encode groups
le_group = LabelEncoder()
validation_df['Group_Encoded'] = le_group.fit_transform(validation_df['Group'])


# Save mapping
group_names = {int(i): str(name) for i, name in enumerate(le_group.classes_)}
with open(os.path.join(OUTPUT_DIR, "group_names_7.json"), "w") as f:
    json.dump(group_names, f, indent=2)

print(f"Groups: {len(le_group.classes_)}")
print(f"Group mapping: {group_names}")

# ============================================================
# CHECK DISTRIBUTION
# ============================================================

print("\nTrain distribution:")
print(validation_df['Group_Encoded'].value_counts().sort_index())


# ============================================================
# SAVE GROUPED DATA
# ============================================================

print("\nSaving grouped data...")
validation_df.to_csv(os.path.join(OUTPUT_DIR, "val_grouped_7.csv"), index=False)

print("=" * 50)
print(f"Original classes: 34")
print(f"Grouped classes: {len(le_group.classes_)}")
print(f"Train: {len(validation_df)}")
print("=" * 50)