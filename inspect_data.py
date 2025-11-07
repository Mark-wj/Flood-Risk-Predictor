"""
Quick script to inspect your Kaggle dataset
"""

import pandas as pd
import numpy as np

print("="*70)
print("DATASET INSPECTOR")
print("="*70)

# Load the dataset
try:
    df = pd.read_csv('flood.csv')
    print(f"\n✓ Successfully loaded: flood.csv")
    print(f"✓ Shape: {df.shape[0]} rows × {df.shape[1]} columns")
except FileNotFoundError:
    print("\n❌ File not found: flood.csv")
    print("Please make sure the file is in the current directory")
    exit(1)

# Display basic info
print("\n" + "="*70)
print("COLUMN NAMES")
print("="*70)
for i, col in enumerate(df.columns, 1):
    print(f"{i:2d}. {col}")

# Data types
print("\n" + "="*70)
print("DATA TYPES")
print("="*70)
print(df.dtypes)

# First few rows
print("\n" + "="*70)
print("FIRST 5 ROWS")
print("="*70)
print(df.head())

# Check for target column
print("\n" + "="*70)
print("TARGET VARIABLE")
print("="*70)

if 'FloodRisk' in df.columns:
    print("✓ FloodRisk column exists")
    print(f"\nValue counts:")
    print(df['FloodRisk'].value_counts())
elif 'FloodProbability' in df.columns:
    print("⚠ FloodRisk not found, but FloodProbability exists")
    print(f"\nFloodProbability statistics:")
    print(df['FloodProbability'].describe())
    print(f"\nWe can create FloodRisk categories from this!")
    
    # Show how we'll categorize
    df['FloodRisk_temp'] = pd.cut(df['FloodProbability'], 
                                   bins=[0, 0.33, 0.66, 1.0],
                                   labels=['Low', 'Medium', 'High'])
    print(f"\nProposed FloodRisk distribution:")
    print(df['FloodRisk_temp'].value_counts())
else:
    print("❌ Neither FloodRisk nor FloodProbability found!")
    print("Available columns:", df.columns.tolist())

# Missing values
print("\n" + "="*70)
print("MISSING VALUES")
print("="*70)
missing = df.isnull().sum()
if missing.sum() == 0:
    print("✓ No missing values!")
else:
    print(missing[missing > 0])

# Numeric columns
print("\n" + "="*70)
print("NUMERIC FEATURES")
print("="*70)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print(f"Found {len(numeric_cols)} numeric columns:")
for col in numeric_cols:
    print(f"  • {col}")

# Summary statistics
print("\n" + "="*70)
print("SUMMARY STATISTICS")
print("="*70)
print(df.describe())

print("\n" + "="*70)
print("✅ INSPECTION COMPLETE")
print("="*70)
print("\nThe pipeline will automatically adapt to your dataset structure!")