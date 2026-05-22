"""
COMBINED HATE SPEECH DETECTION - TRAINING ON CPU
Datasets: Davidson (English) + Combined (Hinglish)
Classes: Neutral (0), Offensive (1), Hate (2)
CPU Training to avoid GPU timeout errors
"""

import os
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger

# Import our preprocessing
from preprocessing_3class import clean_hinglish_text, assign_three_class_label

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# ===========================================================
# FORCE CPU USAGE - DISABLE GPU COMPLETELY
# ===========================================================
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_DIRECTML_KERNEL_CACHE'] = '0'

# Disable GPU before importing TensorFlow
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')

print("✅ Training on CPU (GPU completely disabled)")
print(f"   Physical devices: {tf.config.list_physical_devices()}")

SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

CONFIG = {
    'vocab_size': 30_000,      # Vocabulary size
    'max_seq_len': 50,         # Maximum sequence length
    'embedding_dim': 100,      # GloVe 100d
    'lstm_units': 64,          # BiLSTM units
    'dropout_rate': 0.4,
    'recurrent_dropout': 0.2,
    'batch_size': 32,          # Batch size (CPU-friendly)
    'epochs': 20,
    'learning_rate': 1e-3,
    'num_classes': 3,          # Neutral, Offensive, Hate
    'use_glove': True,
}

print("="*70)
print("COMBINED HATE SPEECH DETECTION - TRAINING PIPELINE")
print("Datasets: Davidson (English) + Combined (Hinglish)")
print("Classes: Neutral (0), Offensive (1), Hate (2)")
print("="*70)
print(f"\n📋 Configuration:")
for k, v in CONFIG.items():
    print(f"   {k}: {v}")

# ===========================================================
# LOAD DATASET 1: DAVIDSON (ENGLISH)
# ===========================================================
print("\n" + "="*70)
print("LOADING DATASET 1: DAVIDSON (ENGLISH)")
print("="*70)

try:
    from datasets import load_dataset
    print("⏳ Loading Davidson 2017 Hate Speech dataset from HuggingFace...")
    raw = load_dataset("hate_speech_offensive", split="train")
    df_davidson = pd.DataFrame(raw)
    print(f"✅ Loaded {len(df_davidson):,} Davidson samples")
    
    # Davidson labels: 0=hate, 1=offensive, 2=neither
    # Map to our format: 0=neutral, 1=offensive, 2=hate
    davidson_label_map = {0: 2, 1: 1, 2: 0}  # hate->2, offensive->1, neither->0
    df_davidson['three_class_label'] = df_davidson['class'].map(davidson_label_map)
    df_davidson['text'] = df_davidson['tweet']
    df_davidson['profanity_score'] = 0  # Default, will be calculated
    
    print(f"\n📊 Davidson Label Distribution:")
    label_names = {0: 'NEUTRAL', 1: 'OFFENSIVE', 2: 'HATE'}
    for label in [0, 1, 2]:
        count = len(df_davidson[df_davidson['three_class_label'] == label])
        print(f"  {label_names[label]:12s}: {count:6,} ({count/len(df_davidson)*100:.1f}%)")
        
except Exception as e:
    print(f"⚠️  Could not load Davidson dataset: {e}")
    print("   Continuing with Combined dataset only...")
    df_davidson = pd.DataFrame()

# ===========================================================
# LOAD DATASET 2: COMBINED (HINGLISH)
# ===========================================================
print("\n" + "="*70)
print("LOADING DATASET 2: COMBINED (HINGLISH)")
print("="*70)

df_combined = pd.read_csv('combined_hate_speech_dataset.csv')
print(f"✅ Loaded {len(df_combined):,} Combined samples")

# Create 3-class labels for combined dataset
print("\n🏷️  Creating 3-class labels for Combined dataset...")
df_combined['three_class_label'] = df_combined.apply(
    lambda row: assign_three_class_label(row['text'], row['hate_label'], row.get('profanity_score', 0)),
    axis=1
)

print(f"\n📊 Combined Label Distribution:")
for label in [0, 1, 2]:
    count = len(df_combined[df_combined['three_class_label'] == label])
    print(f"  {label_names[label]:12s}: {count:6,} ({count/len(df_combined)*100:.1f}%)")

# ===========================================================
# COMBINE DATASETS
# ===========================================================
print("\n" + "="*70)
print("COMBINING DATASETS")
print("="*70)

if len(df_davidson) > 0:
    # Select only needed columns from Davidson
    df_davidson_clean = df_davidson[['text', 'three_class_label', 'profanity_score']].copy()
    df_davidson_clean['source'] = 'davidson'
    
    # Add source to combined
    df_combined['source'] = 'combined'
    
    # Combine
    df = pd.concat([df_davidson_clean, df_combined], ignore_index=True)
    print(f"✅ Combined dataset: {len(df):,} total samples")
    print(f"   - Davidson: {len(df_davidson):,} (English)")
    print(f"   - Combined: {len(df_combined):,} (Hinglish)")
else:
    df = df_combined.copy()
    print(f"⚠️  Using Combined dataset only: {len(df):,} samples")

# Final label distribution
print(f"\n📊 Final Combined Label Distribution:")
for label in [0, 1, 2]:
    count = len(df[df['three_class_label'] == label])
    bar = '█' * int(count / len(df) * 40)
    print(f"  {label_names[label]:12s}: {count:6,} ({count/len(df)*100:.1f}%)  {bar}")

# ===========================================================
# TEXT PREPROCESSING
# ===========================================================
print("\n" + "="*70)
print("PREPROCESSING TEXT")
print("="*70)

print("Cleaning texts...")
df['cleaned_text'] = df['text'].apply(clean_hinglish_text)

# Remove empty texts
df = df[df['cleaned_text'].str.len() > 0]
print(f"✅ Cleaned {len(df):,} texts")

# ===========================================================
# BUILD VOCABULARY
# ===========================================================
print("\n" + "="*70)
print("BUILDING VOCABULARY")
print("="*70)

word_counts = Counter()
for text in df['cleaned_text']:
    word_counts.update(text.split())

print(f"Total unique words: {len(word_counts):,}")

# Take top vocab_size words
vocab_size = CONFIG['vocab_size']
vocab = {'<PAD>': 0, '<UNK>': 1}
for word, count in word_counts.most_common(vocab_size - 2):
    vocab[word] = len(vocab)

print(f"✅ Vocabulary size: {len(vocab):,}")

# Save vocabulary
with open('vocab_3class.json', 'w', encoding='utf-8') as f:
    json.dump(vocab, f, ensure_ascii=False, indent=2)
print(f"✅ Saved vocabulary to vocab_3class.json")

# ===========================================================
# LOAD GLOVE EMBEDDINGS
# ===========================================================
print("\n" + "="*70)
print("LOADING GLOVE EMBEDDINGS")
print("="*70)

GLOVE_PATH = 'glove.6B.100d.txt'
embeddings_index = {}

if os.path.exists(GLOVE_PATH):
    print(f"Loading GloVe from {GLOVE_PATH}...")
    with open(GLOVE_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            coefs = np.asarray(values[1:], dtype='float32')
            embeddings_index[word] = coefs
    print(f"✅ Loaded {len(embeddings_index):,} GloVe vectors")
else:
    print(f"⚠️  GloVe not found at {GLOVE_PATH}")
    print("   Will use random embeddings")

# Create embedding matrix
embedding_dim = CONFIG['embedding_dim']
embedding_matrix = np.random.randn(len(vocab), embedding_dim) * 0.1

if embeddings_index:
    oov_count = 0
    for word, i in vocab.items():
        embedding_vector = embeddings_index.get(word)
        if embedding_vector is not None:
            embedding_matrix[i] = embedding_vector
        else:
            oov_count += 1
    
    print(f"✅ Embedding matrix: {embedding_matrix.shape}")
    print(f"   OOV words: {oov_count:,} ({oov_count/len(vocab)*100:.1f}%)")

# ===========================================================
# ENCODE TEXTS
# ===========================================================
print("\n" + "="*70)
print("ENCODING TEXTS")
print("="*70)

def text_to_sequence(text):
    return [vocab.get(token, 1) for token in text.split()]

sequences = [text_to_sequence(text) for text in df['cleaned_text']]
X = pad_sequences(sequences, maxlen=CONFIG['max_seq_len'], 
                  padding='post', truncating='post', value=0)
y = df['three_class_label'].values

print(f"✅ Encoded sequences: {X.shape}")
print(f"   Labels: {y.shape}")

# ===========================================================
# TRAIN-TEST SPLIT
# ===========================================================
print("\n" + "="*70)
print("TRAIN-TEST SPLIT")
print("="*70)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

print(f"Training set: {X_train.shape[0]:,} samples")
print(f"Test set:     {X_test.shape[0]:,} samples")

# Class weights
class_weights = compute_class_weight(
    'balanced', classes=np.array([0, 1, 2]), y=y_train
)
class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
print(f"\n⚖️  Class weights: {class_weight_dict}")

# ===========================================================
# BUILD MODEL
# ===========================================================
print("\n" + "="*70)
print("BUILDING MODEL")
print("="*70)

def build_model():
    model = keras.Sequential([
        layers.Embedding(
            input_dim=len(vocab),
            output_dim=embedding_dim,
            weights=[embedding_matrix],
            input_length=CONFIG['max_seq_len'],
            trainable=True,
            mask_zero=True
        ),
        layers.SpatialDropout1D(0.3),
        layers.Bidirectional(layers.LSTM(
            CONFIG['lstm_units'], 
            return_sequences=True,
            recurrent_dropout=CONFIG['recurrent_dropout']
        )),
        layers.Bidirectional(layers.LSTM(
            CONFIG['lstm_units'] // 2,
            return_sequences=False,
            recurrent_dropout=CONFIG['recurrent_dropout']
        )),
        layers.Dense(64, activation='relu'),
        layers.Dropout(CONFIG['dropout_rate']),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(CONFIG['num_classes'], activation='softmax')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=CONFIG['learning_rate']),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

model = build_model()
model.summary()

# ===========================================================
# CALLBACKS
# ===========================================================
callbacks = [
    ModelCheckpoint(
        'bilstm_3class_best.keras',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        mode='max',
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    ),
    CSVLogger('3class_training_log.csv')
]

# ===========================================================
# TRAIN MODEL
# ===========================================================
print("\n" + "="*70)
print("TRAINING MODEL (ON CPU)")
print("="*70)

history = model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=CONFIG['epochs'],
    batch_size=CONFIG['batch_size'],
    callbacks=callbacks,
    class_weight=class_weight_dict,
    verbose=1
)

# ===========================================================
# EVALUATE MODEL
# ===========================================================
print("\n" + "="*70)
print("EVALUATING MODEL")
print("="*70)

y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['NEUTRAL', 'OFFENSIVE', 'HATE']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['NEUTRAL', 'OFFENSIVE', 'HATE'],
            yticklabels=['NEUTRAL', 'OFFENSIVE', 'HATE'])
plt.title('Confusion Matrix - 3-Class Hate Speech Detection')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix_3class.png', dpi=150)
print("✅ Saved confusion_matrix_3class.png")

# Training curves
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Accuracy
axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
axes[0].set_title('Accuracy Over Epochs', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss
axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
axes[1].set_title('Loss Over Epochs', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves_3class.png', dpi=150)
print("✅ Saved training_curves_3class.png")

# ===========================================================
# SAVE MODEL AND CONFIG
# ===========================================================
print("\n" + "="*70)
print("SAVING MODEL AND CONFIG")
print("="*70)

# Save final model
model.save('bilstm_3class_hate_detection.keras')
print("✅ Saved bilstm_3class_hate_detection.keras")

# Save config
config_to_save = {
    **CONFIG,
    'vocab_size': len(vocab),
    'class_names': ['neutral', 'offensive', 'hate'],
    'label_map': {'0': 'neutral', '1': 'offensive', '2': 'hate'}
}

with open('config_3class.json', 'w') as f:
    json.dump(config_to_save, f, indent=2)
print("✅ Saved config_3class.json")

# ===========================================================
# FINAL SUMMARY
# ===========================================================
print("\n" + "="*70)
print("🎯 COMBINED HATE SPEECH DETECTION - FINAL SUMMARY")
print("="*70)

print(f"\nDATASETS:")
if len(df_davidson) > 0:
    print(f"  Davidson (English) : {len(df_davidson):,} samples")
print(f"  Combined (Hinglish): {len(df_combined):,} samples")
print(f"  TOTAL              : {len(df):,} samples")

print(f"\nCLASSES:")
print(f"  Classes         : 3 (NEUTRAL, OFFENSIVE, HATE)")
for label in [0, 1, 2]:
    count = len(df[df['three_class_label']==label])
    print(f"  {label_names[label]:12s}: {count:6,} ({count/len(df)*100:.1f}%)")

print(f"\nPERFORMANCE:")
test_acc = history.history['val_accuracy'][-1]
print(f"  Test Accuracy   : {test_acc*100:.2f}%")

# Per-class metrics
for i, class_name in enumerate(['NEUTRAL', 'OFFENSIVE', 'HATE']):
    class_mask = y_test == i
    if np.sum(class_mask) > 0:
        class_acc = np.mean(y_pred[class_mask] == y_test[class_mask])
        print(f"  {class_name:12s} Accuracy: {class_acc*100:.2f}%")

print(f"\n✅ MODEL TRAINED SUCCESSFULLY ON CPU!")
print("="*70)
print("\n📁 Files Created:")
print("  ✅ bilstm_3class_hate_detection.keras (trained model)")
print("  ✅ bilstm_3class_best.keras (best model)")
print("  ✅ vocab_3class.json (vocabulary)")
print("  ✅ config_3class.json (configuration)")
print("  ✅ confusion_matrix_3class.png (visualization)")
print("  ✅ training_curves_3class.png (learning curves)")
print("  ✅ 3class_training_log.csv (epoch metrics)")
print("="*70)
