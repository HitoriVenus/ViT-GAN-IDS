import pandas as pd
import numpy as np

CLEAN_CSV = r"C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\poisond\train_grouped_7.csv"

df = pd.read_csv(CLEAN_CSV, low_memory=False)

# Check if any feature is exactly the label
for col in df.columns:
    if col not in ['label', 'Group', 'Group_Encoded', 'Class_3', 'Perfect_Predictor']:
        # Check if this column is perfectly correlated with Group_Encoded
        if df[col].nunique() == df['Group_Encoded'].nunique():
            print(f"Potential perfect predictor: {col}")
            print(f"  Unique values: {df[col].unique()[:10]}")
            print(f"  Correlation with Group_Encoded: {df[col].corr(df['Group_Encoded'])}")