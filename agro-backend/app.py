from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

# --- 1. INITIALIZE THE APP FIRST ---
app = Flask(__name__)
CORS(app) 

# --- 2. LOAD THE MODEL ---
try:
    model = joblib.load('agroprice_rf_model.joblib')
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# --- 3. DEFINE THE ROUTES ---
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from request
        data = request.get_json()
        print("Received data:", data)  # Debug log

        # Input validation
        required_fields = ['year', 'month', 'price_last_month', 'vegetable_type']
        for field in required_fields:
            if field not in data or data[field] == '' or data[field] is None:
                return jsonify({'error': f'Missing or empty field: {field}'}), 400

        # Validate year
        try:
            year = int(data['year'])
            if year < 2000 or year > 2100:
                return jsonify({'error': 'Invalid year. Must be between 2000 and 2100'}), 400
        except (ValueError, TypeError):
            return jsonify({'error': 'Year must be a valid integer'}), 400

        # Validate month
        try:
            month = int(data['month'])
            if month < 1 or month > 12:
                return jsonify({'error': 'Month must be between 1 and 12'}), 400
        except (ValueError, TypeError):
            return jsonify({'error': 'Month must be a valid integer'}), 400

        # Validate price_last_month
        try:
            price_last_month = float(data['price_last_month'])
            if price_last_month <= 0:
                return jsonify({'error': 'Price last month must be a positive number'}), 400
        except (ValueError, TypeError):
            return jsonify({'error': 'Price last month must be a valid number'}), 400

        # Validate vegetable_type
        veg_mapping = {"Tomato": 1, "Potato": 2, "Onion": 3, "Carrot": 4, "Cabbage": 5}
        if data['vegetable_type'] not in veg_mapping:
            return jsonify({'error': f'Invalid vegetable type. Must be one of: {", ".join(veg_mapping.keys())}'}), 400
        veg_id = veg_mapping[data['vegetable_type']]

        # Check if model is loaded
        if model is None:
            return jsonify({'error': 'Model not loaded. Please check server logs.'}), 500

        # Create input dataframe
        input_df = pd.DataFrame([{
            'year': year,
            'month': month,
            'price_last_month': price_last_month,
            'vegetable_type': veg_id
        }])

        print("Input DataFrame:", input_df)  # Debug log

        # Make prediction
        prediction = model.predict(input_df)
        predicted_price = round(float(prediction[0]), 2)
        
        print("Prediction:", predicted_price)  # Debug log

        return jsonify({
            'predicted_price': predicted_price,
            'status': 'success'
        }), 200

    except Exception as e:
        print(f"Error during prediction: {str(e)}")  # Debug log
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'running',
        'model_loaded': model is not None
    }), 200

# --- 4. RUN THE APP ---
if __name__ == '__main__':
    app.run(debug=True, port=5000, host='127.0.0.1')