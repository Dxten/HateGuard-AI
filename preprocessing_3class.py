"""
PREPROCESSING FOR 3-CLASS HATE SPEECH DETECTION
Classes: Neutral (0), Offensive (1), Hate (2)
"""

import re

try:
    import emoji
except ImportError:
    import sys
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "emoji"])
    import emoji

# ===========================================================
# HINGLISH HATE/OFFENSIVE WORD LISTS
# ===========================================================
STRONG_HATE_WORDS = {
    # Strong abuses (family-targeted, caste-based, religious)
    'maa', 'maa ki', 'behen', 'behen chod', 'baap', 'randi', 'chut', 
    'bc', 'mc', 'bhosdike', 'bhosdi', 'chutiya', 'cutiya', 'madarchod',
    'madar', 'maa chod', 'behen chod', 'gaand', 'gandu', 'chodne',
    # Religious/caste slurs
    'musalman', 'hindu', 'kaffir', 'kafir', 'terrorist', 'atanki',
    # Violent threats
    'maar', 'kill', 'murder', 'phansi', 'goli', 'bomb', 'dhamaka',
    'katal', 'qatal', 'maut', 'death', 'die', 'die die'
}

OFFENSIVE_WORDS = {
    # Medium severity abuses
    'idiot', 'stupid', 'fool', 'bewakoof', 'nalayak', 'kamina',
    'kaminey', 'harami', 'haramzade', 'badmaash', 'chhal', 'fraud',
    'jhoota', 'liar', 'fake', 'nakli', 'ghatiya', 'bura', 'bure',
    'ganda', 'gandi', 'galat', 'wrong', 'shit', 'damn', 'hell',
    'pagal', 'crazy', 'lunatic', 'deewana', 'sick', 'disgusting',
    'bakwas', 'bakwaas', 'nonsense', 'rubbish', 'chup', 'chup kar',
    'band kar', 'stop it', 'shut up', 'fuck', 'fucker', 'fucking',
    'asshole', 'bitch', 'bastard', 'dick', 'cock', 'pussy'
}

# ===========================================================
# SCRIPT DETECTION
# ===========================================================
def detect_script(text):
    """Detect script type: english, hinglish, hindi, urdu"""
    if not isinstance(text, str):
        return 'unknown'
    
    devanagari = len(re.findall(r'[\u0900-\u097F]', text))
    arabic = len(re.findall(r'[\u0600-\u06FF\u0750-\u077F]', text))
    latin = len(re.findall(r'[a-zA-Z]', text))
    
    total = devanagari + arabic + latin
    if total == 0:
        return 'unknown'
    
    devanagari_pct = devanagari / total
    arabic_pct = arabic / total
    latin_pct = latin / total
    
    if devanagari_pct > 0.5:
        return 'hindi'
    elif arabic_pct > 0.5:
        return 'urdu'
    elif latin_pct > 0.7:
        # Check if it has Hindi words in Roman script
        hindi_roman_words = ['hai', 'hai', 'mein', 'main', 'tum', 'tera', 'tera', 
                           'meri', 'mera', 'kya', 'kyun', 'nahi', 'hai', 'ko',
                           'se', 'pe', 'par', 'aur', 'bhi', 'to', 'hi', 'lekin']
        text_lower = text.lower()
        hindi_word_count = sum(1 for word in hindi_roman_words if word in text_lower)
        
        if hindi_word_count >= 2:
            return 'hinglish'
        else:
            return 'english'
    else:
        return 'hinglish'


# ===========================================================
# TEXT CLEANING
# ===========================================================
def clean_hinglish_text(text):
    """Clean text while preserving important words for 3-class detection"""
    if not isinstance(text, str):
        return ""
    
    text = text.strip()
    
    # Detect script
    script = detect_script(text)
    
    # For Hindi/Urdu, minimal processing
    if script in ['hindi', 'urdu']:
        # Remove URLs but keep Unicode text
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    # For English/Hinglish - full cleaning
    # Normalize elongation (e.g., "sooooo" -> "so")
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    
    # Normalize laughs
    text = re.sub(r'\b(haha|hehe|lol|lmao|rofl)\b', 'laugh', text, flags=re.IGNORECASE)
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove mentions and hashtags but keep the text
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    
    # Remove special chars but keep basic punctuation
    text = re.sub(r'[^\w\s.,!?\'"-]', ' ', text)
    
    # Convert to lowercase (important for matching)
    text = text.lower()
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


# ===========================================================
# 3-CLASS LABELING
# ===========================================================
def assign_three_class_label(text, hate_label, profanity_score=0):
    """
    Assign 3-class label: 0=Neutral, 1=Offensive, 2=Hate
    
    Logic:
    - Hate (2): Strong hate words, violent threats, high profanity (>=6)
    - Offensive (1): Offensive words, moderate profanity (3-5)
    - Neutral (0): Clean content, low/no profanity (0-2)
    """
    if not isinstance(text, str):
        return 0
    
    text_lower = text.lower()
    words = set(text_lower.split())
    
    # Check for strong hate words
    has_strong_hate = any(word in text_lower for word in STRONG_HATE_WORDS)
    has_offensive = any(word in text_lower for word in OFFENSIVE_WORDS)
    
    # Check for multi-word phrases
    has_strong_phrase = any(phrase in text_lower for phrase in [
        'maa ki', 'behen chod', 'madarchod', 'baap ka', 'teri maa',
        'mar dala', 'goli mar', 'bomb se', 'death to', 'kill all'
    ])
    
    # Rule-based classification using profanity score and word matching
    if has_strong_hate or has_strong_phrase or profanity_score >= 6:
        return 2  # HATE
    elif has_offensive or (3 <= profanity_score <= 5):
        return 1  # OFFENSIVE
    elif hate_label == 1 and profanity_score >= 1:
        # Original dataset says hate but check profanity level
        if profanity_score >= 6:
            return 2  # HATE
        elif profanity_score >= 3:
            return 1  # OFFENSIVE
        else:
            return 0  # NEUTRAL (might be false positive in original data)
    else:
        return 0  # NEUTRAL


# ===========================================================
# TESTING
# ===========================================================
if __name__ == '__main__':
    test_texts = [
        ("I love this content!", 0, 0),
        ("You're an idiot", 1, 2),
        ("meri maa ki chut bc", 1, 8),
        ("Teri maa ki chut bc", 1, 9),
        ("Tum bahut bura insaan ho", 1, 3),
        ("Aaj mood kharab hai", 0, 0),
        ("Yaar tu toh great hai!", 0, 0),
        ("नफरत है मुझे उससे", 1, 0),
        ("यह बहुत अच्छा है", 0, 0),
    ]
    
    print("3-CLASS LABELING TEST:")
    print("=" * 80)
    for text, hate_label, profanity in test_texts:
        cleaned = clean_hinglish_text(text)
        label = assign_three_class_label(text, hate_label, profanity)
        label_name = ['NEUTRAL', 'OFFENSIVE', 'HATE'][label]
        print(f"\nText: {text}")
        print(f"Cleaned: {cleaned}")
        print(f"Label: {label_name} ({label})")
        print("-" * 80)
