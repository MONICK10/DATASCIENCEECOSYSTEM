from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)
os.makedirs('uploads', exist_ok=True)

# Load crop prediction model
crop_model = joblib.load('model.pkl')

# Crop info
crop_info = {
    'rice': 'Needs high rainfall and humidity. Suitable for tropical climate.',
    'wheat': 'Grows in cool, dry climate with well-drained soil.',
    'maize': 'Requires moderate rainfall and high sunlight.',
    'sugarcane': 'Needs hot climate, high rainfall, fertile soil.',
    'chickpea': 'Thrives in cool, dry weather and well-drained soil.',
    'mothbeans': 'Tolerant to drought, suitable for arid climates.',
    'mungbean': 'Prefers warm climate, short growing season.',
    'lentil': 'Cold season crop, requires moderate rainfall.',
}

# Load tomato disease model
disease_model = load_model('tomato_disease_model.h5')
disease_classes = ['Early Blight', 'Late Blight', 'Leaf Mold', 'Healthy']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        df = pd.DataFrame([data])
        prediction = crop_model.predict(df)[0]
        info = crop_info.get(prediction, "No extra details found for this crop.")
        return jsonify({'crop': prediction, 'info': info})
    except Exception as e:
        return jsonify({'error': str(e)})

# New route for disease page
@app.route('/disease')
def disease_page():
    return render_template('disease.html')

@app.route('/detect_disease', methods=['POST'])
def detect_disease():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'})
        file = request.files['file']
        img_path = os.path.join('uploads', file.filename)
        file.save(img_path)

        img = image.load_img(img_path, target_size=(128,128))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        pred = disease_model.predict(img_array)
        class_idx = np.argmax(pred[0])
        disease_name = disease_classes[class_idx]
        confidence = float(np.max(pred[0])*100)

        # Optional: Add suggestions for treatment
        suggestions = {
            'Early Blight': 'Remove infected leaves and apply fungicide.',
            'Late Blight': 'Use copper-based fungicide and ensure proper drainage.',
            'Leaf Mold': 'Improve air circulation and use appropriate fungicide.',
            'Healthy': 'No action needed. Keep monitoring.'
        }

        return jsonify({
            'disease': disease_name,
            'confidence': f"{confidence:.2f}%",
            'suggestion': suggestions[disease_name]
        })
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
