import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import tensorflow as tf
import numpy as np
import cv2
import base64
import mediapipe as mp
from flask import Flask, request, jsonify, render_template
from collections import deque

app = Flask(__name__)

# Load model and classes
try:
    model = tf.keras.models.load_model('./landmark_model.h5')
    classes = np.load('classes.npy', allow_pickle=True)
    print('Model and classes loaded.')
except Exception as e:
    print(f'Load error: {e}')
    model = None
    classes = None

# MediaPipe setup (for live/streaming use static_image_mode=False)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)


# prediction smoothing (exponential moving average on probabilities)
prev_probs = None
alpha = 0.6 # smoothing factor (0..1) larger -> more weight to new prediction

def normalize_landmarks(coords):
    """Normalize landmarks: center on wrist and scale so max distance=1.
    coords: flat list or array length 42 (21 x,y pairs)
    returns flattened normalized (42,) numpy array
    """
    coords = np.array(coords).reshape(21, 2).astype(np.float32)
    wrist = coords[0]
    coords = coords - wrist
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 0:
        coords = coords / max_dist
    return coords.flatten()

def extract_landmarks_from_image_bytes(img_bytes):
    # decode bytes
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        coords = []
        for lm in hand_landmarks.landmark:
            coords.append(lm.x)
            coords.append(lm.y)
        # normalize to match training data
        coords = normalize_landmarks(coords)
        return np.array([coords])
    return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global prev_probs
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    try:
        data = request.json
        image_data = data.get('image')
        if not image_data:
             return jsonify({'error': 'No image provided'}), 400
        
        header, encoded = image_data.split(',', 1)
        img_bytes = base64.b64decode(encoded)
        input_data = extract_landmarks_from_image_bytes(img_bytes)
        
        if input_data is None:
            return jsonify({'prediction': 'El Bulunamadı', 'confidence': 0})
            
        # --- KRİTİK NOKTA: Modelin beklediği boyutu yazdıralım ---
        # Terminalde bu çıktıyı görerek sorunu anlayabilirsin.
        # print(f"Model Input Shape: {model.input_shape}")
        # print(f"Data Shape: {input_data.shape}")

        probs = model.predict(input_data)[0]

        if prev_probs is None:
            prev_probs = probs
        else:
            prev_probs = alpha * probs + (1 - alpha) * prev_probs

        class_idx = int(np.argmax(prev_probs))
        class_name = str(classes[class_idx])
        confidence = float(np.max(prev_probs))
        return jsonify({'prediction': class_name, 'confidence': confidence})

    except Exception as e:
        # Hata detayını terminale yazdır
        import traceback
        traceback.print_exc() 
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)