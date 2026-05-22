"""
TEST SCRIPT FOR 3-CLASS HINGLISH HATE SPEECH DETECTION MODEL
Use this script to test your trained model with custom inputs
"""

import os
import sys
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Import preprocessing functions
from preprocessing_3class import clean_hinglish_text

# ===========================================================
# LOAD MODEL AND VOCABULARY
# ===========================================================
def load_model_and_vocab():
    """Load the trained model and vocabulary"""
    
    # Load vocabulary
    vocab_path = 'vocab_3class.json'
    if not os.path.exists(vocab_path):
        print(f"❌ Error: Vocabulary file '{vocab_path}' not found!")
        print("   Please run training first: python train_3class_hate_detection.py")
        sys.exit(1)
    
    with open(vocab_path, 'r', encoding='utf-8') as f:
        vocab = json.load(f)
    print(f"✅ Loaded vocabulary: {len(vocab):,} tokens")
    
    # Load config
    config_path = 'config_3class.json'
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        max_seq_len = config.get('max_seq_len', 70)
        print(f"✅ Loaded config: max_seq_len={max_seq_len}")
    else:
        max_seq_len = 70
        print(f"⚠️  Config not found, using default max_seq_len={max_seq_len}")
    
    # Load model
    model_files = [
        'bilstm_3class_best.keras',
        'bilstm_3class_hate_detection.keras'
    ]
    
    model = None
    for model_file in model_files:
        if os.path.exists(model_file):
            model = keras.models.load_model(model_file)
            print(f"✅ Loaded model: {model_file}")
            break
    
    if model is None:
        print("❌ Error: No trained model found!")
        print("   Please run training first: python train_3class_hate_detection.py")
        sys.exit(1)
    
    return model, vocab, max_seq_len


# ===========================================================
# PREDICTION FUNCTION
# ===========================================================
def predict_text(model, vocab, max_seq_len, text):
    """Predict the class of a single text"""
    
    # Clean text
    cleaned = clean_hinglish_text(text)
    
    # Encode
    sequence = [vocab.get(token, 1) for token in cleaned.split()]
    padded = pad_sequences([sequence], maxlen=max_seq_len, 
                          padding='post', truncating='post', value=0)
    
    # Predict
    probabilities = model.predict(padded, verbose=0)[0]
    predicted_class = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_class])
    
    # Map to labels
    label_map = {0: 'NEUTRAL', 1: 'OFFENSIVE', 2: 'HATE'}
    emoji_map = {0: '✅', 1: '⚠️', 2: '🚨'}
    color_map = {0: 'GREEN', 1: 'ORANGE', 2: 'RED'}
    
    return {
        'text': text,
        'cleaned': cleaned,
        'prediction': label_map[predicted_class],
        'emoji': emoji_map[predicted_class],
        'confidence': confidence,
        'probabilities': {
            'NEUTRAL': float(probabilities[0]),
            'OFFENSIVE': float(probabilities[1]),
            'HATE': float(probabilities[2])
        },
        'color': color_map[predicted_class]
    }


# ===========================================================
# DISPLAY RESULTS
# ===========================================================
def display_result(result):
    """Display prediction result in a formatted way"""
    print("\n" + "="*70)
    print(f"Input: {result['text']}")
    print(f"Cleaned: {result['cleaned']}")
    print(f"\nPrediction: {result['emoji']} {result['prediction']}")
    print(f"Confidence: {result['confidence']*100:.2f}%")
    print(f"Severity: {result['color']}")
    print("\nProbabilities:")
    for label, prob in result['probabilities'].items():
        bar = '█' * int(prob * 40)
        print(f"  {label:12s}: {prob*100:6.2f}%  {bar}")
    print("="*70)


# ===========================================================
# BATCH TEST
# ===========================================================
def run_batch_tests(model, vocab, max_seq_len):
    """Test with multiple example texts"""
    
    test_texts = [
        # Neutral texts
        "I love this content! Great job!",
        "Aaj mood bahut achha hai",
        "Yaar tu toh great hai!",
        "This is wonderful and very interesting",
        
        # Offensive texts
        "You're an idiot",
        "Tum bahut bura insaan ho",
        "This is stupid and nonsense",
        "Bewakoof aur nalayak insaan",
        
        # Hate texts
        "meri maa ki chut bc",
        "Teri maa ko maar dunga",
        "All Muslims should die",
        "Hindu logon ko goli maaro",
        
        # Hinglish mixed
        "Yaar wo banda bahut ganda hai",
        "This movie is really bakwaas",
        "Tere jaise log society ke liye khatra hai",
    ]
    
    print("\n" + "="*70)
    print("BATCH TESTING - MULTIPLE EXAMPLES")
    print("="*70)
    
    for text in test_texts:
        result = predict_text(model, vocab, max_seq_len, text)
        display_result(result)
        print()


# ===========================================================
# INTERACTIVE MODE
# ===========================================================
def interactive_mode(model, vocab, max_seq_len):
    """Interactive mode - enter texts one by one"""
    
    print("\n" + "="*70)
    print("INTERACTIVE MODE - Enter texts to classify")
    print("Type 'quit' or 'exit' to stop")
    print("="*70)
    
    while True:
        print("\nEnter text (or 'quit' to exit): ", end='')
        try:
            user_input = input().strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nExiting interactive mode...")
            break
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Exiting interactive mode...")
            break
        
        if not user_input:
            continue
        
        result = predict_text(model, vocab, max_seq_len, user_input)
        display_result(result)


# ===========================================================
# MAIN
# ===========================================================
if __name__ == '__main__':
    print("="*70)
    print("3-CLASS HINGLISH HATE SPEECH DETECTION - TEST SCRIPT")
    print("="*70)
    
    # Load model and vocabulary
    model, vocab, max_seq_len = load_model_and_vocab()
    
    # Ask user for mode
    print("\nSelect mode:")
    print("1. Batch test with examples")
    print("2. Interactive mode (enter your own texts)")
    print("3. Both")
    
    choice = input("\nEnter choice (1/2/3) [default: 3]: ").strip()
    
    if choice == '1':
        run_batch_tests(model, vocab, max_seq_len)
    elif choice == '2':
        interactive_mode(model, vocab, max_seq_len)
    else:
        run_batch_tests(model, vocab, max_seq_len)
        interactive_mode(model, vocab, max_seq_len)
    
    print("\n" + "="*70)
    print("✅ Testing complete!")
    print("="*70)
