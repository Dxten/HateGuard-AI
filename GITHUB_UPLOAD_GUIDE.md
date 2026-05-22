# GitHub Upload Guide

This guide is for uploading this project cleanly so a recruiter can understand it easily.

## Important

Git is currently not available in this system terminal. If you want to upload using commands, first install Git from:

```text
https://git-scm.com/downloads
```

After installing, restart your terminal or VS Code/Codex app so the `git` command is available.

## What to Upload

Upload the project root folder:

```text
HateGuard-AI/
```

Good files to include:

- `README.md`
- `MODEL_CARD.md`
- `requirements.txt`
- `.gitignore`
- Python source files
- `webapp/`
- `combined_hate_speech_dataset.csv`
- `vocab_3class.json`
- `vocab_hinglish.json`
- `config_3class.json`
- result images such as confusion matrices and training curves
- trained `.keras` model files if GitHub accepts them

## What Not to Upload

Do not upload these files/folders:

- `glove.6B.zip`
- `glove.6B.50d.txt`
- `glove.6B.100d.txt`
- `glove.6B.200d.txt`
- `glove.6B.300d.txt`
- `__pycache__/`
- `__model_inspect__/`
- `.qoder/`
- `out.txt`
- `HateGuard-AI-Real-time-Hate-speech-Detection-main/`
- any `venv/` or `.venv/` folder

The `.gitignore` file already tells Git to skip these.

## Option 1: Upload With GitHub Website

This is easiest if you are new.

1. Go to GitHub.
2. Click `New repository`.
3. Repository name: `HateGuard-AI`
4. Description: `Real-time hate speech detection for English and Hinglish text using BiLSTM, Flask, and a web demo.`
5. Keep it `Public` if you want recruiters to see it.
6. Do not add a new README on GitHub because this project already has one.
7. Click `Create repository`.
8. Click `uploading an existing file`.
9. Drag and drop only the clean project files.
10. Do not drag the large GloVe files or duplicate project folder.
11. Click `Commit changes`.

## Option 2: Upload With Git Commands

Run these commands from the project folder after installing Git:

```bash
git init
git add .
git status
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/your-username/HateGuard-AI.git
git push -u origin main
```

Replace `your-username` with your actual GitHub username.

## If GitHub Rejects Large Model Files

GitHub blocks individual files larger than 100 MB and warns about files larger than 50 MB.

Your `.keras` model files are around 37 MB, so they may upload, but they are still large. If upload is slow or GitHub complains, use one of these options:

- Upload models with Git LFS.
- Upload models to Google Drive or Hugging Face.
- Add the model download link to `README.md`.
- Keep only the best model file and remove duplicate model checkpoints from the upload.

## Recommended Recruiter Checklist

Before sharing the GitHub link, check that the repository shows:

- A clear `README.md`
- Setup instructions
- Run instructions
- API examples
- Project structure
- Model limitations
- Result images
- No virtual environment folder
- No GloVe embedding files
- No duplicate downloaded project folder

