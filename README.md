# HateGuard AI

Real-time hate speech detection for English and Hinglish text using a Bidirectional LSTM model, Flask API, and browser-based demo UI.

This project classifies social media-style comments into:

- `neutral`: safe or normal text
- `offensive`: abusive or inappropriate language
- `hate`: severe abuse, threats, or hate speech

The goal of this project is to demonstrate an end-to-end NLP workflow: dataset preparation, text preprocessing, deep learning model training, evaluation, and deployment through a simple web interface.

## Demo

The project includes static HTML demo pages in `webapp/` and a Flask backend API in `webapp/backend/`.

Main demo files:

- `webapp/demo_3class.html`: 3-class detection demo
- `webapp/hinglish_demo.html`: Hinglish hate speech demo
- `webapp/demo_new.html`: alternate demo UI

## Features

- Detects hate speech in English and Hinglish/code-mixed text
- Supports 3-class classification: neutral, offensive, hate
- Flask REST API for real-time predictions
- Batch prediction endpoint for multiple comments
- Text preprocessing pipeline for social media-style text
- BiLSTM model trained with TensorFlow/Keras
- Training logs, confusion matrix, and training curve outputs
- Simple browser UI for testing predictions

## Tech Stack

- Python
- TensorFlow / Keras
- Flask
- NumPy
- Pandas
- Scikit-learn
- Matplotlib / Seaborn
- HTML, CSS, JavaScript

## Project Structure

```text
HateGuard-AI/
├── webapp/
│   ├── demo_3class.html
│   ├── hinglish_demo.html
│   ├── demo_new.html
│   └── backend/
│       ├── app_3class.py
│       ├── app_hinglish.py
│       └── preprocessing_hinglish.py
├── preprocessing_3class.py
├── train_3class_hate_detection.py
├── train_hinglish_hate_detection.py
├── train_combined_hate_detection.py
├── test_3class_model.py
├── quick_predict.py
├── config_3class.json
├── vocab_3class.json
├── vocab_hinglish.json
├── confusion_matrix_3class.png
├── confusion_matrix_hinglish.png
├── training_curves_3class.png
├── 3class_training_log.csv
└── combined_hate_speech_dataset.csv
```

## How It Works

1. User enters a comment in the web demo.
2. The frontend sends the text to the Flask API.
3. The backend cleans and tokenizes the text.
4. The trained BiLSTM model predicts class probabilities.
5. The API returns the predicted class, confidence score, and probability breakdown.
6. The UI displays whether the text is safe, offensive, or hate speech.

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/HateGuard-AI.git
cd HateGuard-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Run the 3-Class API

From the project root:

```bash
python webapp/backend/app_3class.py
```

The API will start at:

```text
http://localhost:5001
```

Open `webapp/demo_3class.html` in your browser and test comments through the UI.

## Run the Hinglish Binary API

```bash
python webapp/backend/app_hinglish.py
```

Then open:

```text
webapp/hinglish_demo.html
```

## API Endpoints

### Health Check

```http
GET /api/health
```

### Predict Single Comment

```http
POST /api/predict
Content-Type: application/json
```

Example request:

```json
{
  "text": "I love this content"
}
```

Example response:

```json
{
  "text": "I love this content",
  "cleaned": "i love this content",
  "prediction": "neutral",
  "confidence": 0.94,
  "flagged": false
}
```

### Batch Prediction

```http
POST /api/predict/batch
Content-Type: application/json
```

Example request:

```json
{
  "texts": [
    "I love this post",
    "You are an idiot"
  ]
}
```

## Training

To retrain the 3-class model:

```bash
python train_3class_hate_detection.py
```

The training script reads `combined_hate_speech_dataset.csv` and generates:

- `bilstm_3class_best.keras`
- `bilstm_3class_hate_detection.keras`
- `vocab_3class.json`
- `config_3class.json`
- `confusion_matrix_3class.png`
- `training_curves_3class.png`
- `3class_training_log.csv`

## Model Files

Trained `.keras` files are model artifacts. They are useful for running the demo without retraining, but they can be large. If GitHub rejects any model file because of size, upload it with Git LFS or provide a Google Drive/Hugging Face download link in this README.

The GloVe embedding files are intentionally ignored by Git because they are very large. Download them from Stanford GloVe if you want to retrain with pretrained embeddings:

```text
https://nlp.stanford.edu/projects/glove/
```

Expected file for the current training script:

```text
glove.6B.100d.txt
```

## Results

The repository includes saved result images:

- `confusion_matrix_3class.png`
- `confusion_matrix_hinglish.png`
- `training_curves_3class.png`

These files help reviewers quickly understand model behavior without running training again.

## Skills Demonstrated

- Natural Language Processing
- Text preprocessing for noisy social media text
- Deep learning with BiLSTM networks
- TensorFlow/Keras model training
- Flask API development
- Full-stack ML demo integration
- Model evaluation using confusion matrices and training curves

## Limitations

- The model should not be used as the only moderation decision-maker in production.
- Hate speech detection is context-sensitive and can produce false positives or false negatives.
- Performance depends heavily on dataset quality and language coverage.
- More robust production systems should include human review, bias testing, monitoring, and regular retraining.

## Future Improvements

- Add transformer-based models such as BERT, RoBERTa, or IndicBERT
- Add Docker support for easier deployment
- Add unit tests for preprocessing and API endpoints
- Add a hosted demo link
- Add model cards and dataset documentation
- Improve multilingual support for Hindi and other Indian languages

## Author

Built by Dinraj K Dinesh as an NLP and deep learning project for hate speech detection.

