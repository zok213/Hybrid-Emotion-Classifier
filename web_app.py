"""
🌐 Flask Web Application for Emotion Classification
Simple web interface for real-time emotion recognition

Run this file to start the web server:
    python web_app.py
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for
import os
import base64
import io
import numpy as np
from PIL import Image
import cv2
from emotion_predictor_safetensors import EmotionPredictor
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Initialize emotion predictor
predictor = EmotionPredictor()

# Ensure upload folder exists
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle emotion prediction from uploaded image"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'})
        
        if file:
            # Save uploaded file
            filename = file.filename
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            
            # Make prediction
            emotion, confidence = predictor.predict_from_image(filepath)
            all_probabilities = predictor.get_all_predictions(filepath)
            
            # Clean up uploaded file
            try:
                os.remove(filepath)
            except:
                pass
            
            return jsonify({
                'success': True,
                'emotion': emotion,
                'confidence': round(confidence, 3),
                'all_probabilities': {
                    k: round(v, 3) for k, v in all_probabilities.items()
                }
            })
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)})

@app.route('/predict_webcam', methods=['POST'])
def predict_webcam():
    """Handle emotion prediction from webcam capture"""
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({'error': 'No image data provided'})
        
        # Decode base64 image
        image_data = data['image'].split(',')[1]  # Remove data:image/jpeg;base64,
        image_bytes = base64.b64decode(image_data)
        
        # Convert to numpy array
        image = Image.open(io.BytesIO(image_bytes))
        image_array = np.array(image)
        
        # Convert RGB to BGR for OpenCV
        if len(image_array.shape) == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        
        # Make prediction
        emotion, confidence = predictor.predict_from_array(image_array)
        all_probabilities = predictor.get_all_predictions(image_array)
        
        return jsonify({
            'success': True,
            'emotion': emotion,
            'confidence': round(confidence, 3),
            'all_probabilities': {
                k: round(v, 3) for k, v in all_probabilities.items()
            }
        })
    
    except Exception as e:
        logger.error(f"Webcam prediction error: {e}")
        return jsonify({'error': str(e)})

@app.route('/model_info')
def model_info():
    """Get model information"""
    try:
        info = predictor.get_model_info()
        return jsonify(info)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_ready': predictor.is_ready
    })

if __name__ == '__main__':
    print("🎭 Starting Emotion Classification Web App")
    print("=" * 50)
    
    # Show model status
    info = predictor.get_model_info()
    print(f"Model: {info['model_type']}")
    print(f"Ready: {info['is_ready']}")
    
    print("\n🌐 Access the web app at: http://localhost:5000")
    print("📱 Upload images or use webcam for real-time emotion detection")
    
    # Run the Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)
