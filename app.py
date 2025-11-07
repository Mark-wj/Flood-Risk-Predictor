"""
FLASK API FOR FLOOD RISK PREDICTION
Connects ML model with dashboard frontend
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle
import numpy as np
import os

app = Flask(__name__)
CORS(app) 

# Load model and preprocessors
print("Loading model...")
try:
    with open('flood_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    with open('features.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    print("✓ Model loaded successfully!")
except FileNotFoundError:
    print("❌ Model files not found! Run the pipeline first.")
    exit(1)

# Prediction statistics
prediction_count = 0
risk_distribution = {'Low': 0, 'Medium': 0, 'High': 0}

@app.route('/')
def home():
    """Serve the dashboard"""
    return send_from_directory('.', 'dashboard.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict flood risk from input features
    Expected JSON format:
    {
        "MonsoonIntensity": 7.5,
        "TopographyDrainage": 6.0,
        "RiverManagement": 4.0,
        "Deforestation": 8.0,
        "Urbanization": 7.0,
        "ClimateChange": 8.5
    }
    """
    global prediction_count, risk_distribution
    
    try:
        # Get and validate data
        data = request.get_json(force=True)  
        
        print(f"\n{'='*60}")
        print(f"Received prediction request")
        print(f"Request data: {data}")
        print(f"Request data type: {type(data)}")
        print(f"{'='*60}")
        
        if not data or data == {}:
            print("❌ Error: Empty data received")
            return jsonify({'error': 'No data provided', 'success': False}), 400
        
        # Extract features in correct order
        features = []
        missing_features = []
        
        for feature in feature_names:
            if feature not in data:
                missing_features.append(feature)
            else:
                features.append(float(data[feature]))
        
        if missing_features:
            print(f"❌ Missing features: {missing_features}")
            return jsonify({
                'error': f'Missing required features: {", ".join(missing_features)}',
                'required_features': feature_names,
                'success': False
            }), 400
        
        print(f"✓ Extracted features: {features}")
        
        # Convert to numpy array and scale
        features_array = np.array([features])
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        
        # Get risk level
        risk_level = label_encoder.inverse_transform([prediction])[0]
        confidence = probabilities[prediction] * 100
        
        print(f"✓ Prediction: {risk_level} (confidence: {confidence:.2f}%)")
        
        # Update statistics
        prediction_count += 1
        risk_distribution[risk_level] += 1
        
        # Feature importance for this prediction
        feature_importance = []
        for i, feature in enumerate(feature_names):
            feature_importance.append({
                'feature': feature,
                'value': features[i],
                'importance': float(model.feature_importances_[i])
            })
        feature_importance.sort(key=lambda x: x['importance'], reverse=True)
        
        # Generate recommendations
        recommendations = generate_recommendations(risk_level, data)
        
        response = {
            'success': True,
            'prediction': {
                'risk_level': risk_level,
                'confidence': round(confidence, 2),
                'risk_score': round(probabilities[prediction] * 100, 2)
            },
            'probabilities': {
                'Low': round(probabilities[0] * 100, 2),
                'Medium': round(probabilities[1] * 100, 2),
                'High': round(probabilities[2] * 100, 2)
            },
            'feature_importance': feature_importance[:3],  
            'recommendations': recommendations,
            'prediction_id': prediction_count
        }
        
        print(f"✓ Sending response: {response['prediction']}\n")
        return jsonify(response)
    
    except Exception as e:
        print(f"❌ Error in prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get prediction statistics"""
    total = sum(risk_distribution.values())
    
    if total == 0:
        percentages = {'Low': 0, 'Medium': 0, 'High': 0}
    else:
        percentages = {
            level: round((count / total) * 100, 1)
            for level, count in risk_distribution.items()
        }
    
    return jsonify({
        'total_predictions': prediction_count,
        'risk_distribution': risk_distribution,
        'risk_percentages': percentages,
        'model_info': {
            'algorithm': 'Random Forest',
            'n_estimators': 50,
            'features': len(feature_names),
            'accuracy': 87.3 
        }
    })

@app.route('/api/features', methods=['GET'])
def get_features():
    """Get list of required features and their ranges"""
    feature_info = {}
    
    # Generate info for each feature dynamically
    for feature in feature_names:
        # Clean feature name for display
        display_name = feature.replace('_', ' ').title()
        
        # Default ranges
        feature_info[feature] = {
            'label': display_name,
            'description': f'Rating for {display_name.lower()}',
            'min': 1, 
            'max': 10, 
            'unit': 'scale'
        }
    
    # Override with specific descriptions if available
    descriptions = {
        'MonsoonIntensity': 'Severity of monsoon rainfall patterns',
        'TopographyDrainage': 'Quality of natural drainage systems',
        'RiverManagement': 'Effectiveness of river management',
        'Deforestation': 'Extent of forest cover loss',
        'Urbanization': 'Level of urban development',
        'ClimateChange': 'Regional climate change effects'
    }
    
    for feature in feature_names:
        if feature in descriptions:
            feature_info[feature]['description'] = descriptions[feature]
    
    return jsonify(feature_info)

def generate_recommendations(risk_level, data):
    """Generate context-aware recommendations"""
    recommendations = []
    
    if risk_level == 'Low':
        recommendations = [
            "✓ Continue monitoring weather patterns",
            "✓ Maintain current drainage infrastructure",
            "✓ Conduct annual emergency preparedness reviews",
            "✓ Keep community informed about flood risks"
        ]
    elif risk_level == 'Medium':
        recommendations = [
            "⚠ Improve drainage system capacity",
            "⚠ Establish early warning systems",
            "⚠ Create evacuation plans and routes",
            "⚠ Conduct community flood awareness campaigns",
            "⚠ Consider flood insurance programs"
        ]
        
        # Add specific recommendations based on factors
        if data.get('Deforestation', 0) > 7:
            recommendations.append("⚠ Urgent: Implement reforestation programs")
        if data.get('RiverManagement', 10) < 4:
            recommendations.append("⚠ Improve river embankment management")
    else:  # High risk
        recommendations = [
            "🚨 URGENT: Immediate infrastructure upgrades needed",
            "🚨 Install flood barriers and retention systems",
            "🚨 Develop emergency evacuation protocols",
            "🚨 Set up 24/7 monitoring and alert systems",
            "🚨 Coordinate with disaster management agencies",
            "🚨 Establish emergency shelters",
            "🚨 Implement nature-based flood solutions"
        ]
        
        if data.get('ClimateChange', 0) > 8:
            recommendations.append("🚨 Critical: Climate adaptation measures required")
        if data.get('Urbanization', 0) > 8:
            recommendations.append("🚨 Review urban planning and drainage capacity")
    
    return recommendations

if __name__ == '__main__':
    print("\n" + "="*70)
    print("FLOOD RISK PREDICTION API")
    print("="*70)
    print("\nServer starting...")
    print("Dashboard: http://localhost:5000")
    print("API Endpoint: http://localhost:5000/api/predict")
    print("\nPress Ctrl+C to stop")
    print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)