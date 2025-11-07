"""
SIMPLIFIED FLOOD RISK PREDICTION PIPELINE
Using Real Kaggle Dataset Structure
Dataset: Flood Prediction Dataset (Kaggle)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import warnings
warnings.filterwarnings('ignore')


def load_or_create_data():
    """Load real data or create sample matching Kaggle structure"""
    try:
        # Try to load real Kaggle data
        df = pd.read_csv('flood.csv')
        print("✓ Real Kaggle dataset loaded!")
        return df
    except FileNotFoundError:
        print("⚠ Kaggle dataset not found. Creating sample data...")
        print("Download from: https://www.kaggle.com/datasets/naiyakhalid/flood-prediction-dataset")


print("="*70)
print("FLOOD RISK PREDICTION - SIMPLIFIED PIPELINE")
print("="*70)

df = load_or_create_data()
print(f"\nDataset Shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nColumn names in dataset:")
print(df.columns.tolist())

print("\n" + "="*70)
print("FEATURE SELECTION")
print("="*70)


available_features = df.columns.tolist()
print(f"\nAvailable features in dataset: {len(available_features)}")

desired_features = [
    'MonsoonIntensity',
    'TopographyDrainage', 
    'RiverManagement',
    'Deforestation',
    'Urbanization',
    'ClimateChange'
]

# Use only features that exist in the dataset
selected_features = [f for f in desired_features if f in available_features]

if len(selected_features) < 3:
    print(f"⚠ Warning: Only {len(selected_features)} desired features found.")
    print(f"⚠ Using all available numeric features instead...")
    # Use all numeric columns except the target
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if 'FloodProbability' in numeric_cols:
        numeric_cols.remove('FloodProbability')
    selected_features = numeric_cols[:6]  # Take first 6 numeric features

print(f"\n✓ Selected {len(selected_features)} features: {selected_features}")

X = df[selected_features]

# Create target variable from FloodProbability if FloodRisk doesn't exist
if 'FloodRisk' in df.columns:
    y = df['FloodRisk']
    print(f"✓ Using existing FloodRisk column")
else:
    print(f"⚠ FloodRisk column not found. Creating from FloodProbability...")
    # Create risk categories from probability
    df['FloodRisk'] = pd.cut(df['FloodProbability'], 
                              bins=[0, 0.33, 0.66, 1.0],
                              labels=['Low', 'Medium', 'High'])
    y = df['FloodRisk']
    print(f"✓ Created FloodRisk categories from FloodProbability")

print(f"\nSelected Features: {selected_features}")
print(f"Target Variable: FloodRisk (Low, Medium, High)")
print(f"\nTarget distribution:")
print(y.value_counts())


print("\n" + "="*70)
print("PREPROCESSING")
print("="*70)

# Handle any missing values
X = X.fillna(X.mean())
print("✓ Missing values handled")

# Encode target
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"✓ Target encoded: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("✓ Features scaled")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"✓ Train: {len(X_train)} | Test: {len(X_test)}")


print("\n" + "="*70)
print("MODEL TRAINING")
print("="*70)

model = RandomForestClassifier(
    n_estimators=50,  
    max_depth=8,      
    random_state=42,
    n_jobs=-1
)

print("Training Random Forest (50 trees, max_depth=8)...")
model.fit(X_train, y_train)
print("✓ Training complete!")

print("\n" + "="*70)
print("MODEL EVALUATION")
print("="*70)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n✓ Accuracy: {accuracy:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Low', 'Medium', 'High']))

# Feature Importance
feature_importance = pd.DataFrame({
    'Feature': selected_features,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# Confusion Matrix Visualization
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Low', 'Medium', 'High'],
            yticklabels=['Low', 'Medium', 'High'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\n✓ Confusion matrix saved: confusion_matrix.png")


print("\n" + "="*70)
print("SAVING MODEL")
print("="*70)

# Save model
with open('flood_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("✓ Model saved: flood_model.pkl")

# Save scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✓ Scaler saved: scaler.pkl")

# Save label encoder
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)
print("✓ Label encoder saved: label_encoder.pkl")

# Save feature names
with open('features.pkl', 'wb') as f:
    pickle.dump(selected_features, f)
print("✓ Features saved: features.pkl")


print("\n" + "="*70)
print("TEST PREDICTIONS")
print("="*70)

def predict_flood_risk(input_data):
    """
    Make prediction with input data
    input_data: dict with feature values
    """
    # Convert to array
    features = [input_data[f] for f in selected_features]
    features_array = np.array([features])
    
    # Scale
    features_scaled = scaler.transform(features_array)
    
    # Predict
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    risk_level = le.inverse_transform([prediction])[0]
    confidence = probabilities[prediction] * 100
    
    return {
        'risk_level': risk_level,
        'confidence': round(confidence, 2),
        'probabilities': {
            'Low': round(probabilities[0] * 100, 2),
            'Medium': round(probabilities[1] * 100, 2),
            'High': round(probabilities[2] * 100, 2)
        }
    }

# Test case 1: High risk
test_high = {
    'MonsoonIntensity': 9.0,
    'TopographyDrainage': 8.5,
    'RiverManagement': 2.0,
    'Deforestation': 9.0,
    'Urbanization': 8.0,
    'ClimateChange': 9.0
}

result = predict_flood_risk(test_high)
print("\n🌧️ Test Case 1 (High Risk Scenario):")
print(f"   Prediction: {result['risk_level']} Risk")
print(f"   Confidence: {result['confidence']}%")
print(f"   Probabilities: {result['probabilities']}")

# Test case 2: Low risk
test_low = {
    'MonsoonIntensity': 3.0,
    'TopographyDrainage': 3.0,
    'RiverManagement': 8.0,
    'Deforestation': 2.0,
    'Urbanization': 3.0,
    'ClimateChange': 3.0
}

result = predict_flood_risk(test_low)
print("\n☀️ Test Case 2 (Low Risk Scenario):")
print(f"   Prediction: {result['risk_level']} Risk")
print(f"   Confidence: {result['confidence']}%")
print(f"   Probabilities: {result['probabilities']}")

print("\n" + "="*70)
print("✅ PIPELINE COMPLETE!")
print("="*70)
