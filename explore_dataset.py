import pandas as pd

df = pd.read_csv('combined_hate_speech_dataset.csv')

print('='*70)
print('DATASET ANALYSIS')
print('='*70)
print(f'\nShape: {df.shape}')
print(f'\nColumns: {df.columns.tolist()}')
print(f'\nLabel distribution (hate_label):')
print(df['hate_label'].value_counts())
print(f'\nLanguage distribution:')
print(df['language'].value_counts())
print(f'\nProfanity score range: {df["profanity_score"].min()} - {df["profanity_score"].max()}')
print(f'\nSample texts:')
for i in range(5):
    label = df.iloc[i]['hate_label']
    text = df.iloc[i]['text']
    print(f'\n{i+1}. [Label: {label}] {text[:100]}...')
