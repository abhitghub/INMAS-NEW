from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = 'nanotox_trained_model.pkl'

try:
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        if model is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please ensure nanotox_trained_model.pkl exists in the same directory.'
            }), 500
        
        # Get data from request
        data = request.get_json()
        
        # Extract features in the correct order
        input_data = {
            'nps': [data['nps']],
            'coresize': [float(data['coresize'])],
            'hydrosize': [float(data['hydrosize'])],
            'surfcharge': [float(data['surfcharge'])],
            'surfarea': [float(data['surfarea'])],
            'ec': [float(data['ec'])],
            'expotime': [float(data['expotime'])],
            'dosage': [float(data['dosage'])],
            'e': [float(data['e'])],
            'noxygen': [int(data['noxygen'])]
        }
        
        # Create DataFrame with correct column names
        df = pd.DataFrame(input_data)
        
        # Make prediction
        prediction = model.predict(df)
        
        # Get prediction result
        result = prediction[0]
        
        return jsonify({
            'success': True,
            'prediction': result
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    if not os.path.exists(MODEL_PATH):
        print(f"WARNING: Model file '{MODEL_PATH}' not found!")
        print("Please ensure the model file is in the same directory as app.py")
    
    app.run(debug=True, host='localhost', port=5000)
