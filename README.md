# Deepfake Image Detection System

Detects real vs fake facial images using Xception CNN (86% accuracy).

## Demo
Upload image → Get real/fake prediction + confidence score.

## Setup
```bash
pip install -r requirements.txt
python app.py

Visit http://localhost:5000

Model Performance
Accuracy: 87%

Precision: 85%, Recall: 86%, F1: 85%

Files
models/best_xception.h5 - Trained model

plots/ - Training curves, confusion matrix