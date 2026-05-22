"""
HINGLISH HATE SPEECH DETECTION - BACKEND API
Flask server for real-time Hinglish hate speech detection
"""

import os
import json
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences
from preprocessing_hinglish import clean_hinglish_text

app = Flask(__name__)
CORS(app)

# ===========================================================
# PATHS
# ===========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..', '..'))  # Go up to HateGuard-AI root
MODELS_DIR = PROJECT_DIR
VOCAB_PATH = os.path.join(PROJECT_DIR, 'vocab_hinglish.json')
CONFIG_PATH = os.path.join(PROJECT_DIR, 'config_hinglish.json')

# ===========================================================
# CONFIG
# ===========================================================
CONFIG = {
    'vocab_size': 30_000,
    'max_seq_len': 60,
    'num_classes': 2,
}

LABEL_MAP = {0: 'non-hate', 1: 'hate'}

# ===========================================================
# GLOBAL STATE
# ===========================================================
model = None
vocab = None


# ===========================================================
# LOAD VOCABULARY
# ===========================================================
def load_vocab():
    global vocab
    if os.path.exists(VOCAB_PATH):
        with open(VOCAB_PATH, 'r', encoding='utf-8') as f:
            vocab = json.load(f)
        print(f"[vocab] Loaded from cache ({len(vocab):,} tokens)")
    else:
        print(f"[vocab] ERROR — Vocabulary not found at {VOCAB_PATH}")
        vocab = {}


# ===========================================================
# LOAD MODEL
# ===========================================================
def load_model():
    global model
    
    model_files = [
        'bilstm_hinglish_hate_detection.keras',
        'bilstm_hinglish_best.keras'
    ]
    
    for filename in model_files:
        path = os.path.join(MODELS_DIR, filename)
        if os.path.exists(path):
            model = keras.models.load_model(path)
            print(f"[model] Loaded from {path}")
            return
    
    print(f"[model] ERROR — No Hinglish model found. Please train first.")
    print(f"   Run: python train_hinglish_hate_detection.py")


# ===========================================================
# ENCODING HELPERS
# ===========================================================
def text_to_sequence(text):
    return [vocab.get(token, 1) for token in text.split()]


def encode_texts(texts):
    seqs = [text_to_sequence(t) for t in texts]
    return pad_sequences(seqs, maxlen=CONFIG['max_seq_len'],
                         padding='post', truncating='post', value=0)


# ===========================================================
# PREDICTION
# ===========================================================
def predict_single(text, threshold=0.5):
    if model is None or vocab is None:
        return None
    
    cleaned = clean_hinglish_text(text)
    encoded = encode_texts([cleaned])
    probas = model.predict(encoded, verbose=0)[0]
    
    hate_prob = float(probas[1])  # Index 1 = hate
    non_hate_prob = float(probas[0])  # Index 0 = non-hate
    
    if hate_prob >= threshold:
        prediction = 'hate'
        confidence = hate_prob
    else:
        prediction = 'non-hate'
        confidence = non_hate_prob
    
    return {
        'text': text,
        'cleaned': cleaned,
        'prediction': prediction,
        'confidence': round(confidence, 4),
        'probabilities': {
            'hate': round(hate_prob, 4),
            'non-hate': round(non_hate_prob, 4)
        },
        'flagged': prediction == 'hate',
    }


# ===========================================================
# API ROUTES
# ===========================================================
@app.route('/api/predict', methods=['POST'])
def api_predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Train first.'}), 503
    
    data = request.get_json(silent=True)
    if not data or 'text' not in data:
        return jsonify({'error': 'Missing "text" field'}), 400
    
    text = str(data['text'])
    threshold = float(data.get('threshold', 0.5))
    
    if not text.strip():
        return jsonify({'error': 'Empty text'}), 400
    
    result = predict_single(text, threshold)
    if result is None:
        return jsonify({'error': 'Prediction failed'}), 500
    
    return jsonify(result)


@app.route('/api/predict/batch', methods=['POST'])
def api_predict_batch():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 503
    
    data = request.get_json(silent=True)
    if not data or 'texts' not in data:
        return jsonify({'error': 'Missing "texts" field'}), 400
    
    texts = data['texts']
    threshold = float(data.get('threshold', 0.5))
    
    results = []
    for t in texts:
        r = predict_single(str(t), threshold)
        if r:
            results.append(r)
    
    return jsonify({'results': results})


@app.route('/api/health', methods=['GET'])
def api_health():
    return jsonify({
        'status': 'ok' if model is not None else 'error',
        'model_loaded': model is not None,
        'vocab_size': len(vocab) if vocab else 0,
        'language_support': ['English', 'Hinglish', 'Hindi (Devanagari)']
    })


@app.route('/api/stats', methods=['GET'])
def api_stats():
    return jsonify({
        'vocabulary_size': len(vocab) if vocab else 0,
        'max_seq_length': CONFIG['max_seq_len'],
        'num_classes': CONFIG['num_classes'],
        'label_map': LABEL_MAP
    })


# ===========================================================
# ENTRY POINT
# ===========================================================
if __name__ == '__main__':
    print("=" * 70)
    print("  HINGLISH HATE SPEECH DETECTION — BACKEND STARTING")
    print("=" * 70)
    load_vocab()
    load_model()
    print("=" * 70)
    print(f"  Model    : {'Loaded ✅' if model is not None else 'NOT LOADED ❌'}")
    print(f"  Vocab    : {len(vocab):,} tokens")
    print(f"  Server   : http://localhost:5001")
    print("=" * 70)
    
    if model is None:
        print("\n⚠️  WARNING: Model not loaded!")
        print("   Run this command first:")
        print("   python train_hinglish_hate_detection.py\n")
    
    app.run(debug=False, port=5001)
