"""
HINGLISH TEXT PREPROCESSING PIPELINE
Handles English, Hinglish (Roman script), and Hindi (Devanagari)
"""

import re
import os
import json
from collections import Counter

try:
    import emoji as emoji_lib
except ImportError:
    emoji_lib = None


def detect_script(text):
    """
    Detect whether text is Hindi (Devanagari), Urdu, Hinglish (mixed), or English.
    
    Unicode ranges:
    - Devanagari (Hindi): U+0900–U+097F
    - Arabic (Urdu): U+0600–U+06FF
    """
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
    """Convert emojis to text tokens with double underscores."""
    if emoji_lib:
        return emoji_lib.demojize(text, delimiters=("__", "__"))
    return text


def normalize_elongation(text):
    """
    Cap repeated characters to 2.
    Examples:
    - "hateeeee" → "hatee"
    - "stooooopid" → "stoopid"
    - "हममम" → "हम्म" (Hindi elongation)
    """
    return re.sub(r'(.)\1{2,}', r'\1\1', text)


def normalize_laughs(text):
    """
    Normalize laugh expressions across languages.
    English: hahaha, lmao, rofl
    Hinglish: hahaha, hehehe
    """
    text = re.sub(r'\b(ha){2,}\b', '__laugh__', text, flags=re.IGNORECASE)
    text = re.sub(r'\blm(f?)ao\b', '__laugh__', text, flags=re.IGNORECASE)
    text = re.sub(r'\bro(f?)l\b', '__laugh__', text, flags=re.IGNORECASE)
    # Hinglish laughs
    text = re.sub(r'\b(hahaha|hehehe)\b', '__laugh__', text, flags=re.IGNORECASE)
    return text


def clean_hinglish_text(text):
    """
    Full preprocessing pipeline for Hinglish text.
    
    Handles:
    - English (Roman script)
    - Hinglish (Hindi in Roman script)
    - Hindi (Devanagari script) - minimal processing
    - Urdu (Arabic script) - minimal processing
    """
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ''
    
    script = detect_script(text)
    
    # For Devanagari Hindi/Urdu, use minimal processing
    # Don't lowercase (preserves Unicode semantics)
    if script in ['hindi_devanagari', 'urdu']:
        text = handle_emojis(text)
        text = re.sub(r'@\w+', ' __mention__ ', text)
        text = re.sub(r'http\S+|www\S+', ' __url__ ', text)
        # Keep native script punctuation intact
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    # For Hinglish/English, use full pipeline
    # Step 1: Emoji → text tokens (BEFORE lowercasing)
    text = handle_emojis(text)
    
    # Step 2: @mentions → special token
    text = re.sub(r'@\w+', ' __mention__ ', text)
    
    # Step 3: URLs → special token
    text = re.sub(r'http\S+|www\S+', ' __url__ ', text)
    
    # Step 4: Hashtags → keep text, remove # symbol
    text = re.sub(r'#(\w+)', r' \1 ', text)
    
    # Step 5: Laugh normalization (BEFORE elongation)
    text = normalize_laughs(text)
    
    # Step 6: Elongation normalization
    text = normalize_elongation(text)
    
    # Step 7: Lowercase (AFTER emoji handling)
    text = text.lower()
    
    # Step 8: Keep ! and ? (intensity markers), remove other punctuation
    text = re.sub(r"[^\w\s!?]", ' ', text)
    
    # Step 9: Collapse multiple whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def build_vocab_from_dataset(vocab_size=30000, min_freq=2):
    """
    Build vocabulary from combined Hinglish dataset.
    """
    import pandas as pd
    
    print("  Loading combined Hinglish dataset...")
    df = pd.read_csv('combined_hate_speech_dataset.csv')
    
    print(f"  Preprocessing {len(df):,} texts...")
    texts = df['text'].apply(clean_hinglish_text)
    
    all_tokens = []
    for text in texts:
        if text:
            all_tokens.extend(text.split())
    
    token_freq = Counter(all_tokens)
    print(f"  Raw vocabulary: {len(token_freq):,} unique tokens")
    
    vocab = {'__pad__': 0, '__oov__': 1}
    for word, count in token_freq.most_common(vocab_size - 2):
        if count >= min_freq:
            vocab[word] = len(vocab)
        if len(vocab) >= vocab_size:
            break
    
    print(f"  Final vocabulary: {len(vocab):,} tokens")
    return vocab


# Test the pipeline
if __name__ == '__main__':
    test_comments = [
        "Tum bahut bura insaan ho yaar",           # Hinglish
        "Teri maa ki chut bc",                      # Hinglish (abusive)
        "I hate those people 🐒",                   # English
        "Aaj mood kharab hai, feeling depressed",   # Hinglish mixed
        "नफरत है मुझे उससे",                        # Hindi Devanagari
        "میں اس سے نفرت کرتا ہوں",                 # Urdu
        "check this out http://spam.com @user1",    # English with URL/mention
        "dieeeeee you worthless piece of trash hahahaha",  # English elongated
    ]
    
    print("🧪 HINGLISH PREPROCESSING PIPELINE TEST")
    print("=" * 70)
    for comment in test_comments:
        script = detect_script(comment)
        cleaned = clean_hinglish_text(comment)
        print(f"  Script : {script:18s}")
        print(f"  Input  : {comment[:50]}")
        print(f"  Output : {cleaned[:60]}")
        print()
