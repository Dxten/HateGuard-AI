"""
QUICK PREDICTION EXAMPLE
Simple script to test the trained model with minimal code
"""

import json
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences
from preprocessing_3class import clean_hinglish_text

print("="*70)
print("QUICK PREDICTION EXAMPLE")
print("="*70)

# Load model
print("\n📦 Loading model...")
model = keras.models.load_model('bilstm_3class_best.keras')
print("✅ Model loaded!")

# Load vocabulary
with open('vocab_3class.json', 'r', encoding='utf-8') as f:
    vocab = json.load(f)
print(f"✅ Vocabulary loaded: {len(vocab):,} tokens")

# Test texts
test_texts = [
    "I love this content!",
    "You're an idiot",
    "meri maa ki chut bc",
    "Aaj mood achha hai",
]

# Predict
print("\n" + "="*70)
print("PREDICTIONS")
print("="*70)

labels = {0: 'SAFE ✅', 1: 'OFFENSIVE ⚠️', 2: 'HATE 🚨'}

for text in test_texts:
    # Preprocess
    cleaned = clean_hinglish_text(text)
    
    # Encode
    sequence = [vocab.get(token, 1) for token in cleaned.split()]
    padded = pad_sequences([sequence], maxlen=70, padding='post', value=0)
    
    # Predict
    probs = model.predict(padded, verbose=0)[0]
    pred_class = int(np.argmax(probs))
    confidence = probs[pred_class] * 100
    
    # Display
    print(f"\nText: {text}")
    print(f"Prediction: {labels[pred_class]}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"  SAFE: {probs[0]*100:.2f}% | OFFENSIVE: {probs[1]*100:.2f}% | HATE: {probs[2]*100:.2f}%")
    print("-" * 70)

print("\n✅ Done!")
