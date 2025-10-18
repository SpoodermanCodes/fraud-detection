from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import sys

# Import our fraud detection system
try:
    from fraud_detection import FraudDetectionSystem
except ImportError:
    print("ERROR: fraud_detection.py not found!")
    print("Please ensure fraud_detection.py is in the same directory")
    sys.exit(1)

app = Flask(__name__)

# Global variable to store the fraud detector
fraud_detector = None

def initialize_detector():
    """Initialize the fraud detection system"""
    global fraud_detector
    fraud_detector = FraudDetectionSystem()
    
    # Try to load existing model
    if not fraud_detector.load_model():
        print("=" * 60)
        print("ERROR: No trained model found!")
        print("=" * 60)
        print("Please run the training script first:")
        print("  python fraud_detection.py")
        print("=" * 60)
        return False
    return True

@app.route('/')
def home():
    """Home page - serves the dashboard"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict_transaction():
    """API endpoint to predict if a transaction is fraudulent"""
    try:
        data = request.get_json()
        
        # Extract transaction features
        features = data.get('features', [])
        
        if not features:
            return jsonify({
                'success': False,
                'error': 'No features provided'
            })
        
        if len(features) != len(fraud_detector.feature_names):
            return jsonify({
                'success': False,
                'error': f'Expected {len(fraud_detector.feature_names)} features, got {len(features)}'
            })
        
        # Convert to DataFrame
        transaction_df = pd.DataFrame([features], columns=fraud_detector.feature_names)
        
        # Make prediction
        prediction, probability = fraud_detector.predict_transaction(transaction_df)
        
        result = {
            'success': True,
            'is_fraud': bool(prediction[0]),
            'fraud_probability': float(probability[0]),
            'model_used': fraud_detector.best_model_name
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Prediction error: {str(e)}'
        })

@app.route('/api/model_info')
def model_info():
    """API endpoint to get model information"""
    try:
        info = {
            'success': True,
            'model_name': fraud_detector.best_model_name,
            'num_features': len(fraud_detector.feature_names),
            'feature_names': fraud_detector.feature_names
        }
        return jsonify(info)
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/api/stats')
def get_stats():
    """API endpoint to get dataset statistics"""
    try:
        if fraud_detector.df is None:
            return jsonify({
                'success': False,
                'error': 'No dataset loaded'
            })
        
        stats = {
            'success': True,
            'total_transactions': int(len(fraud_detector.df)),
            'fraud_count': int(fraud_detector.df['Class'].sum()),
            'normal_count': int(len(fraud_detector.df) - fraud_detector.df['Class'].sum()),
            'fraud_percentage': float((fraud_detector.df['Class'].sum() / len(fraud_detector.df)) * 100)
        }
        return jsonify(stats)
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/api/generate_sample')
def generate_sample():
    """Generate a sample transaction for testing"""
    try:
        if fraud_detector.df is None:
            return jsonify({
                'success': False,
                'error': 'No dataset loaded'
            })
        
        # Get sample type from query parameter
        sample_type = request.args.get('type', 'random')
        
        if sample_type == 'fraud':
            # Get a fraud transaction
            fraud_df = fraud_detector.df[fraud_detector.df['Class'] == 1]
            if len(fraud_df) == 0:
                return jsonify({'success': False, 'error': 'No fraud samples available'})
            sample = fraud_df.sample(1)
        elif sample_type == 'normal':
            # Get a normal transaction
            normal_df = fraud_detector.df[fraud_detector.df['Class'] == 0]
            sample = normal_df.sample(1)
        else:
            # Random sample
            sample = fraud_detector.df.sample(1)
        
        features = sample.drop('Class', axis=1).values[0].tolist()
        actual_class = int(sample['Class'].values[0])
        
        return jsonify({
            'success': True,
            'features': features,
            'actual_class': actual_class,
            'sample_type': 'fraud' if actual_class == 1 else 'normal'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/api/test_predictions')
def test_predictions():
    """Test the model with known fraud and normal transactions"""
    try:
        if fraud_detector.df is None:
            return jsonify({'success': False, 'error': 'No dataset loaded'})
        
        results = []
        
        # Test 5 fraud transactions
        fraud_samples = fraud_detector.df[fraud_detector.df['Class'] == 1].sample(min(5, fraud_detector.df['Class'].sum()))
        for _, row in fraud_samples.iterrows():
            features = row.drop('Class').values.reshape(1, -1)
            pred, prob = fraud_detector.predict_transaction(features)
            results.append({
                'actual': 'FRAUD',
                'predicted': 'FRAUD' if pred[0] == 1 else 'NORMAL',
                'probability': float(prob[0]),
                'correct': pred[0] == 1
            })
        
        # Test 5 normal transactions
        normal_samples = fraud_detector.df[fraud_detector.df['Class'] == 0].sample(5)
        for _, row in normal_samples.iterrows():
            features = row.drop('Class').values.reshape(1, -1)
            pred, prob = fraud_detector.predict_transaction(features)
            results.append({
                'actual': 'NORMAL',
                'predicted': 'FRAUD' if pred[0] == 1 else 'NORMAL',
                'probability': float(prob[0]),
                'correct': pred[0] == 0
            })
        
        # Calculate accuracy
        correct = sum(1 for r in results if r['correct'])
        accuracy = (correct / len(results)) * 100
        
        return jsonify({
            'success': True,
            'results': results,
            'accuracy': accuracy,
            'total_tests': len(results)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    print("=" * 60)
    print("FRAUDGUARD V2 - FRAUD DETECTION SYSTEM")
    print("=" * 60)
    
    # Initialize the fraud detector
    if initialize_detector():
        print("\nFraud Detection System initialized successfully!")
        print(f"Model: {fraud_detector.best_model_name}")
        print(f"Features: {len(fraud_detector.feature_names)}")
        
        if fraud_detector.df is not None:
            print(f"\nDataset loaded:")
            print(f"- Total transactions: {len(fraud_detector.df):,}")
            print(f"- Fraud cases: {fraud_detector.df['Class'].sum():,}")
            print(f"- Normal cases: {len(fraud_detector.df) - fraud_detector.df['Class'].sum():,}")
        
        print("\n" + "=" * 60)
        print("Starting Flask server...")
        print("Dashboard: http://localhost:5000")
        print("=" * 60)
        print("\nPress CTRL+C to stop the server\n")
        
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("\nFailed to initialize fraud detection system.")
        print("Please run 'python fraud_detection.py' first to train the model.")
        sys.exit(1)