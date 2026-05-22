# Model Card: HateGuard AI

## Model Summary

HateGuard AI is a text classification project for detecting unsafe social media comments. The main model is a TensorFlow/Keras Bidirectional LSTM trained for 3-class classification:

- `neutral`
- `offensive`
- `hate`

The project also contains a Hinglish-focused binary classifier variant.

## Intended Use

This model is intended for learning, portfolio demonstration, and prototype content moderation workflows. It can help show how NLP models can flag potentially harmful comments for review.

## Not Intended For

This model should not be used as the final authority for real moderation decisions. Hate speech detection is sensitive, context-dependent, and can affect real users. Production usage should include human review, bias testing, monitoring, appeal workflows, and regular retraining.

## Inputs

Short social media-style text such as comments, posts, or messages.

## Outputs

For the 3-class model, the API returns:

- predicted class
- confidence score
- per-class probabilities
- cleaned text
- flag status

## Training Data

The project uses `combined_hate_speech_dataset.csv`, a combined dataset for hate speech detection experiments. Reviewers should inspect the dataset source and labeling process before using this model beyond demonstration purposes.

## Evaluation Artifacts

Included artifacts:

- `confusion_matrix_3class.png`
- `confusion_matrix_hinglish.png`
- `training_curves_3class.png`
- `3class_training_log.csv`

## Limitations

- Short text can be ambiguous without conversation context.
- Code-mixed language is difficult and may require more representative data.
- Slang, sarcasm, reclaimed language, and new abusive terms may be misclassified.
- Model predictions may reflect biases in the training data.

## Recommended Improvements

- Add a stronger transformer baseline such as IndicBERT or XLM-RoBERTa.
- Add detailed dataset documentation.
- Add subgroup and bias evaluation.
- Add tests for preprocessing edge cases.
- Add confidence thresholds and human review flows for deployment.

