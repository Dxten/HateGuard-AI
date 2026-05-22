"""
HINGLISH HATE SPEECH DETECTION - COMPLETE TRAINING PIPELINE
Trains BiLSTM model on combined Hindi-English dataset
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

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# ===========================================================
# CONFIGURATION
# ===========================================================
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

CONFIG = {
    'vocab_size': 30_000,      # Increased for Hinglish
    'max_seq_len': 60,         # Longer for Hindi verbosity
    'embedding_dim': 100,      # GloVe 100d
    'lstm_units': 128,
    'dropout_rate': 0.4,
    'recurrent_dropout': 0.2,
    'batch_size': 64,
    'epochs': 20,
    'learning_rate': 1e-3,
    'num_classes': 2,          # Binary: hate vs non-hate
    'use_glove': True,
}

print("="*70)
print("HINGLISH HATE SPEECH DETECTION - TRAINING PIPELINE")
print("="*70)
print(f"\n📋 Configuration:")
for k, v in CONFIG.items():
    print(f"   {k}: {v}")

# ===========================================================
# LOAD DATASET
# ===========================================================
print("\n" + "="*70)
print("LOADING DATASET")
print("="*70)

df = pd.read_csv('combined_hate_speech_dataset.csv')
print(f"✅ Loaded {len(df):,} samples")

# Check language distribution
if 'language' in df.columns:
    print(f"\n📊 Language Distribution:")
    lang_counts = df['language'].value_counts()
    for lang, count in lang_counts.items():
        bar = '█' * int(count / len(df) * 40)
        print(f"  {lang:12s}: {count:6,} ({count/len(df)*100:.1f}%)  {bar}")

# Label distribution
print(f"\n📊 Label Distribution:")
label_counts = df['hate_label'].value_counts().sort_index()
for label, count in label_counts.items():
    bar = '█' * int(count / len(df) * 40)
    label_name = "HATE" if label == 1 else "NON-HATE"
    print(f"  {label_name:12s}: {count:6,} ({count/len(df)*100:.1f}%)  {bar}")

# ===========================================================
# PREPROCESSING FOR HINGLISH
# ===========================================================
print("\n" + "="*70)
print("PREPROCESSING")
print("="*70)

try:
    import emoji as emoji_lib
except ImportError:
    os.system("pip install emoji -q")
    import emoji as emoji_lib

def detect_script(text):
    """Detect script type for Hinglish/Hindi"""
    if not isinstance(text, str):
        return 'unknown'
    
    devanagari_chars = sum(1 for c in text if '\u0900' <= c <= '\u097F')
    arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
    roman_chars = sum(1 for c in text if c.isascii() and c.isalpha())
    
    total_alpha = devanagari_chars + arabic_chars + roman_chars
    if total_alpha == 0:
        return 'unknown'
    
    devanagari_ratio = devanagari_chars / total_alpha
    arabic_ratio = arabic_chars / total_alpha
    
    if devanagari_ratio > 0.7:
        return 'hindi_devanagari'
    elif arabic_ratio > 0.7:
        return 'urdu'
    elif devanagari_ratio > 0.3 or arabic_ratio > 0.3:
        return 'hinglish_mixed'
    else:
        return 'english_roman'

def handle_emojis(text):
    """Convert emojis to text tokens"""
    return emoji_lib.demojize(text, delimiters=("__", "__"))

def normalize_elongation(text):
    """Cap repeated characters (hateeeee → hatee)"""
    return re.sub(r'(.)\1{2,}', r'\1\1', text)

def normalize_laughs(text):
    """Normalize laugh expressions"""
    text = re.sub(r'\b(ha){2,}\b', '__laugh__', text, flags=re.IGNORECASE)
    text = re.sub(r'\blm(f?)ao\b', '__laugh__', text, flags=re.IGNORECASE)
    text = re.sub(r'\bro(f?)l\b', '__laugh__', text, flags=re.IGNORECASE)
    # Add Hinglish laughs
    text = re.sub(r'\b(hahaha|hehehe)\b', '__laugh__', text, flags=re.IGNORECASE)
    return text

def clean_hinglish_text(text):
    """Enhanced preprocessing for Hinglish text"""
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ''
    
    script = detect_script(text)
    
    # For Devanagari Hindi, minimal processing
    if script == 'hindi_devanagari':
        text = handle_emojis(text)
        text = re.sub(r'@\w+', ' __mention__ ', text)
        text = re.sub(r'http\S+|www\S+', ' __url__ ', text)
        # Keep Hindi punctuation intact
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    # For Hinglish/English, use full pipeline
    text = handle_emojis(text)
    text = re.sub(r'@\w+', ' __mention__ ', text)
    text = re.sub(r'http\S+|www\S+', ' __url__ ', text)
    text = re.sub(r'#(\w+)', r' \1 ', text)
    text = normalize_laughs(text)
    text = normalize_elongation(text)
    text = text.lower()
    text = re.sub(r"[^\w\s!?]", ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Test preprocessing
test_comments = [
    "Tum bahut bura insaan ho yaar",
    "Teri maa ki chut bc",
    "I hate those people 🐒",
    "Aaj mood kharab hai",
    "नफरत है मुझे उससे",
]

print("\n🧪 Preprocessing Test:")
print("="*60)
for comment in test_comments:
    script = detect_script(comment)
    cleaned = clean_hinglish_text(comment)
    print(f"  Script: {script:15s} | Input: {comment[:40]}")
    print(f"  Output: {cleaned[:50]}")
    print()

# Apply preprocessing
print(f"⏳ Preprocessing {len(df):,} samples...")
df['text_clean'] = df['text'].apply(clean_hinglish_text)
df['script_type'] = df['text'].apply(detect_script)
df['token_count'] = df['text_clean'].apply(lambda x: len(x.split()))

# Remove empty rows
empty_mask = df['text_clean'].str.strip() == ''
print(f"  Removed {empty_mask.sum()} empty rows")
df = df[~empty_mask].reset_index(drop=True)

print(f"✅ Preprocessing complete. {len(df):,} samples remaining.")

# Script type distribution
if 'script_type' in df.columns:
    print(f"\n📊 Script Type Distribution:")
    script_counts = df['script_type'].value_counts()
    for script, count in script_counts.items():
        bar = '█' * int(count / len(df) * 40)
        print(f"  {script:18s}: {count:6,} ({count/len(df)*100:.1f}%)  {bar}")

# ===========================================================
# BUILD VOCABULARY
# ===========================================================
print("\n" + "="*70)
print("BUILDING VOCABULARY")
print("="*70)

PAD_TOKEN = '__pad__'
OOV_TOKEN = '__oov__'

all_tokens = []
for text in df['text_clean']:
    all_tokens.extend(text.split())

token_freq = Counter(all_tokens)
print(f"  Raw vocabulary size: {len(token_freq):,}")
print(f"  Total tokens: {len(all_tokens):,}")

MIN_FREQ = 2
vocab = {PAD_TOKEN: 0, OOV_TOKEN: 1}
for word, count in token_freq.most_common(CONFIG['vocab_size'] - 2):
    if count >= MIN_FREQ:
        vocab[word] = len(vocab)
    if len(vocab) >= CONFIG['vocab_size']:
        break

print(f"  Final vocabulary: {len(vocab):,} tokens")

# Coverage analysis
covered = sum(1 for t in all_tokens if t in vocab)
print(f"  Token coverage: {covered/len(all_tokens)*100:.2f}%")

# Save vocab
with open('vocab_hinglish.json', 'w', encoding='utf-8') as f:
    json.dump(vocab, f, ensure_ascii=False, indent=2)
print(f"\n✅ Vocabulary saved to vocab_hinglish.json")

# Show top Hinglish words
print(f"\n📊 Top 20 Hinglish/Hindi words in vocabulary:")
hindi_words = [w for w in vocab.keys() if any(c in w for c in ['ai', 'hi', 'tha', 'tum', 'mai', 'ko', 'se', 'mein'])]
for word in hindi_words[:20]:
    idx = vocab[word]
    freq = token_freq.get(word, 0)
    print(f"   {word:15s} (idx={idx:5d}, freq={freq:5d})")

# ===========================================================
# ENCODE TEXTS
# ===========================================================
def text_to_sequence(text, vocab, oov_idx=1):
    """Convert text to integer sequence"""
    return [vocab.get(token, oov_idx) for token in text.split()]

def encode_dataset(texts, vocab, max_len):
    """Encode and pad sequences"""
    sequences = [text_to_sequence(t, vocab) for t in texts]
    padded = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post', value=0)
    return padded

print("\n" + "="*70)
print("ENCODING TEXTS")
print("="*70)

X = encode_dataset(df['text_clean'], vocab, CONFIG['max_seq_len'])
y = df['hate_label'].values.astype(int)

print(f"✅ X shape: {X.shape} (samples × max_seq_len)")
print(f"   y shape: {y.shape}")
print(f"   Labels: {np.bincount(y)}")

# ===========================================================
# TRAIN/VAL/TEST SPLIT
# ===========================================================
print("\n" + "="*70)
print("SPLITTING DATASET")
print("="*70)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
)

print(f"✅ Split complete:")
print(f"   Train : {X_train.shape[0]:,} samples")
print(f"   Val   : {X_val.shape[0]:,} samples")
print(f"   Test  : {X_test.shape[0]:,} samples")

# Verify stratification
print(f"\n📊 Label distribution check:")
for split_name, y_split in [('Train', y_train), ('Val', y_val), ('Test', y_test)]:
    counts = Counter(y_split)
    total = len(y_split)
    dist = {
        "HATE": f"{counts[1]/total*100:.1f}%",
        "NON-HATE": f"{counts[0]/total*100:.1f}%"
    }
    print(f"   {split_name}: {dist}")

# ===========================================================
# CLASS WEIGHTS
# ===========================================================
print("\n" + "="*70)
print("COMPUTING CLASS WEIGHTS")
print("="*70)

class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = {i: w for i, w in enumerate(class_weights_array)}

print(f"✅ Class weights:")
for cls_idx, weight in class_weight_dict.items():
    label = "HATE" if cls_idx == 1 else "NON-HATE"
    count = Counter(y_train)[cls_idx]
    print(f"   Class {cls_idx} ({label:10s}): weight = {weight:.4f}  (n={count:,})")

# ===========================================================
# DOWNLOAD GLOVE
# ===========================================================
if CONFIG['use_glove']:
    print("\n" + "="*70)
    print("DOWNLOADING GLOVE EMBEDDINGS")
    print("="*70)
    
    import urllib.request
    
    GLOVE_PATH = 'glove.6B.100d.txt'
    
    if not os.path.exists(GLOVE_PATH):
        print("⏳ Downloading GloVe 6B 100d (~822MB)...")
        try:
            # Use PowerShell for Windows
            url = "http://nlp.stanford.edu/data/glove.6B.zip"
            os.system(f"powershell -Command \"Invoke-WebRequest -Uri '{url}' -OutFile 'glove.6B.zip'\"")
            os.system(f"powershell -Command \"Expand-Archive -Path 'glove.6B.zip' -DestinationPath '.' -Force\"")
            print("✅ GloVe downloaded")
        except Exception as e:
            print(f"❌ Download failed: {e}")
            print("Using random embeddings instead")
            CONFIG['use_glove'] = False
    else:
        print("✅ GloVe already exists")
    
    if CONFIG['use_glove'] and os.path.exists(GLOVE_PATH):
        print("⏳ Loading GloVe vectors...")
        embeddings_index = {}
        with open(GLOVE_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                values = line.split()
                word = values[0]
                if word in vocab:
                    vector = np.asarray(values[1:], dtype='float32')
                    embeddings_index[word] = vector
        
        embedding_matrix = np.zeros((len(vocab), CONFIG['embedding_dim']))
        found, missing = 0, 0
        for word, idx in vocab.items():
            if word in embeddings_index:
                embedding_matrix[idx] = embeddings_index[word]
                found += 1
            else:
                embedding_matrix[idx] = np.random.normal(0, 0.01, CONFIG['embedding_dim'])
                missing += 1
        
        print(f"   Found: {found:,} ({found/len(vocab)*100:.1f}%)")
        print(f"   Missing: {missing:,} ({missing/len(vocab)*100:.1f}%)")
        embedding_matrix = embedding_matrix.astype('float32')
    else:
        embedding_matrix = None

# ===========================================================
# BUILD MODEL
# ===========================================================
print("\n" + "="*70)
print("BUILDING BILSTM MODEL")
print("="*70)

def build_bilstm_model(vocab_size, embedding_dim, max_seq_len, lstm_units, 
                       num_classes, dropout_rate, recurrent_dropout, embedding_matrix=None):
    
    inputs = keras.Input(shape=(max_seq_len,), name='input_tokens')
    
    if embedding_matrix is not None:
        x = layers.Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            weights=[embedding_matrix],
            trainable=True,
            mask_zero=True,
            name='embedding'
        )(inputs)
    else:
        x = layers.Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            mask_zero=True,
            name='embedding'
        )(inputs)
    
    x = layers.SpatialDropout1D(dropout_rate * 0.5, name='spatial_dropout')(x)
    
    x = layers.Bidirectional(
        layers.LSTM(lstm_units,
                    dropout=dropout_rate,
                    recurrent_dropout=recurrent_dropout,
                    return_sequences=True),
        name='bilstm_1'
    )(x)
    
    x = layers.Bidirectional(
        layers.LSTM(lstm_units // 2,
                    dropout=dropout_rate,
                    recurrent_dropout=recurrent_dropout,
                    return_sequences=True),
        name='bilstm_2'
    )(x)
    
    x = layers.GlobalMaxPooling1D(name='global_max_pool')(x)
    
    x = layers.Dense(64, activation='relu', name='dense_1')(x)
    x = layers.Dropout(dropout_rate, name='dropout_final')(x)
    x = layers.BatchNormalization(name='batch_norm')(x)
    
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name='BiLSTM_Hinglish_HateDetect')
    return model

emb_matrix_arg = embedding_matrix if CONFIG['use_glove'] else None

model = build_bilstm_model(
    vocab_size=len(vocab),
    embedding_dim=CONFIG['embedding_dim'],
    max_seq_len=CONFIG['max_seq_len'],
    lstm_units=CONFIG['lstm_units'],
    num_classes=CONFIG['num_classes'],
    dropout_rate=CONFIG['dropout_rate'],
    recurrent_dropout=CONFIG['recurrent_dropout'],
    embedding_matrix=emb_matrix_arg
)

model.summary()
print(f"\n✅ Model built. Trainable parameters: {model.count_params():,}")

# ===========================================================
# COMPILE MODEL
# ===========================================================
print("\n" + "="*70)
print("COMPILING MODEL")
print("="*70)

optimizer = keras.optimizers.Adam(
    learning_rate=CONFIG['learning_rate'],
    clipnorm=1.0
)

model.compile(
    optimizer=optimizer,
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("✅ Model compiled:")
print(f"   Optimizer  : Adam (lr={CONFIG['learning_rate']}, clipnorm=1.0)")
print(f"   Loss       : Sparse Categorical Crossentropy")
print(f"   Metrics    : Accuracy")

# ===========================================================
# CALLBACKS
# ===========================================================
print("\n" + "="*70)
print("SETTING UP CALLBACKS")
print("="*70)

CHECKPOINT_DIR = '.'

callbacks = [
    ModelCheckpoint(
        filepath=f'{CHECKPOINT_DIR}/bilstm_hinglish_best.keras',
        monitor='val_accuracy',
        mode='max',
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        mode='max',
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),
    CSVLogger('hinglish_training_log.csv')
]

print("✅ Callbacks configured:")
print(f"   ModelCheckpoint → monitors val_accuracy")
print(f"   EarlyStopping   → patience=5 on val_accuracy")
print(f"   ReduceLROnPlateau → halves LR on val_loss plateau")

# ===========================================================
# TRAIN MODEL
# ===========================================================
print("\n" + "="*70)
print("TRAINING MODEL")
print("="*70)

print(f"🚀 Starting training for {CONFIG['epochs']} epochs...")
print("="*70)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=CONFIG['epochs'],
    batch_size=CONFIG['batch_size'],
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1
)

print("\n✅ Training complete!")

# ===========================================================
# EVALUATION
# ===========================================================
print("\n" + "="*70)
print("EVALUATION ON TEST SET")
print("="*70)

y_pred_proba = model.predict(X_test, batch_size=CONFIG['batch_size'], verbose=0)
y_pred = np.argmax(y_pred_proba, axis=1)

print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['NON-HATE', 'HATE'], digits=4))

# Per-class metrics
for class_idx, class_name in enumerate(['NON-HATE', 'HATE']):
    mask = y_test == class_idx
    class_recall = recall_score(y_test == class_idx, y_pred == class_idx, zero_division=0)
    class_precision = precision_score(y_test == class_idx, y_pred == class_idx, zero_division=0)
    print(f"   {class_name:10s} → Precision: {class_precision:.4f} | Recall: {class_recall:.4f} | Support: {mask.sum():,}")

# Overall metrics
macro_f1 = f1_score(y_test, y_pred, average='macro')
weighted_f1 = f1_score(y_test, y_pred, average='weighted')
hate_recall = recall_score(y_test == 1, y_pred == 1)
hate_precision = precision_score(y_test == 1, y_pred == 1)

print(f"\n   Macro F1:     {macro_f1:.4f}")
print(f"   Weighted F1:  {weighted_f1:.4f}")
print(f"   HATE Recall:  {hate_recall:.4f}  ← PRIMARY METRIC")
print(f"   HATE Precision: {hate_precision:.4f}")

# ===========================================================
# CONFUSION MATRIX
# ===========================================================
print("\n" + "="*70)
print("CONFUSION MATRIX")
print("="*70)

cm = confusion_matrix(y_test, y_pred)
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(8, 6))
sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Reds',
            xticklabels=['NON-HATE', 'HATE'], yticklabels=['NON-HATE', 'HATE'])
plt.title('Confusion Matrix - Hinglish Hate Detection')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

for i in range(2):
    for j in range(2):
        plt.text(j + 0.5, i + 0.7, f'(n={cm[i,j]})', ha='center', va='center', 
                fontsize=8, color='gray')

plt.tight_layout()
plt.savefig('confusion_matrix_hinglish.png', dpi=150, bbox_inches='tight')
print("✅ Confusion matrix saved as confusion_matrix_hinglish.png")
plt.show()

# ===========================================================
# TRAINING CURVES
# ===========================================================
print("\n" + "="*70)
print("PLOTTING TRAINING CURVES")
print("="*70)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('BiLSTM Training History - Hinglish Hate Detection', fontsize=13, fontweight='bold')

metrics = [('loss', 'Loss'), ('accuracy', 'Accuracy')]
for ax, (metric, title) in zip(axes, metrics):
    train_vals = history.history[metric]
    val_vals = history.history[f'val_{metric}']
    epochs_ran = range(1, len(train_vals) + 1)
    
    ax.plot(epochs_ran, train_vals, color='#e74c3c', linewidth=2, 
            label='Train', marker='o', markersize=3)
    ax.plot(epochs_ran, val_vals, color='#3498db', linewidth=2, 
            label='Val', linestyle='--', marker='s', markersize=3, alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves_hinglish.png', dpi=150, bbox_inches='tight')
print("✅ Training curves saved as training_curves_hinglish.png")
plt.show()

# ===========================================================
# SAVE MODELS AND ARTIFACTS
# ===========================================================
print("\n" + "="*70)
print("SAVING MODELS AND ARTIFACTS")
print("="*70)

model.save('bilstm_hinglish_hate_detection.keras')
print("✅ Model saved: bilstm_hinglish_hate_detection.keras")

with open('config_hinglish.json', 'w') as f:
    json.dump(CONFIG, f, indent=2)
print("✅ Config saved: config_hinglish.json")

label_map = {0: 'non-hate', 1: 'hate'}
with open('label_map_hinglish.json', 'w') as f:
    json.dump(label_map, f, indent=2)
print("✅ Label map saved: label_map_hinglish.json")

# ===========================================================
# FINAL SUMMARY
# ===========================================================
print(f"""
{'='*70}
🎯 HINGLISH HATE SPEECH DETECTION - FINAL SUMMARY
{'='*70}

DATASET:
  Total Samples   : {len(df):,}
  English         : {(df['language'] == 'english').sum() if 'language' in df.columns else 'N/A'}
  Hinglish        : {(df['language'] == 'hinglish').sum() if 'language' in df.columns else 'N/A'}
  Classes         : Binary (HATE vs NON-HATE)

PREPROCESSING:
  Vocab Size      : {len(vocab):,} tokens
  Seq Length      : {CONFIG['max_seq_len']} tokens
  Script Types    : English, Hinglish, Hindi (Devanagari)

MODEL:
  Architecture    : BiLSTM (2-layer stacked)
  Parameters      : {model.count_params():,}
  Embeddings      : {'GloVe 100d' if CONFIG['use_glove'] else 'Random Init'}

PERFORMANCE:
  Test Accuracy   : {(y_pred == y_test).mean()*100:.2f}%
  HATE Recall ⭐   : {hate_recall:.4f}
  HATE Precision  : {hate_precision:.4f}
  Macro F1        : {macro_f1:.4f}

{'='*70}
✅ HINGLISH HATE SPEECH DETECTION MODEL TRAINED SUCCESSFULLY!
{'='*70}
""")
