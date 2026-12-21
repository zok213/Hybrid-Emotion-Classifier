# Hybrid-Emotion-Classifier

Multimodal emotion classification comparing classical computer-vision feature ensembles against a lightweight hybrid CNN/RNN fusion network on the **7-class FER2013** benchmark (`Angry`, `Disgust`, `Fear`, `Happy`, `Sad`, `Surprise`, `Neutral`).

## Architecture
```mermaid
graph TD
    Image[Facial Imagery] --> HOG[HOG / LBP / Gabor]
    Image --> CNN[Lightweight Spatial CNN]
    Audio[Audio Signal] --> Acoustic[MFCC / Prosodic Features]
    Audio --> RNN[Temporal RNN]
    HOG --> Fusion[Adaptive Attention Fusion]
    CNN --> Fusion
    Acoustic --> Fusion
    RNN --> Fusion
    Fusion --> Out[7-Class Emotion Prediction]
```

## Recorded Benchmarks
| Approach | Accuracy | Training Time | Model Size | Memory |
| :--- | :---: | :---: | :---: | :---: |
| Traditional ML (RF + SVM + XGBoost stacking) | `48.7%` | ~`15 min` | ~`50 MB` | `< 4 GB` |
| Hybrid CNN (with handcrafted + attention fusion) | `63.7%` | ~`20 min` | ~`15 MB` | `< 2 GB` |

## Repository Structure
| File | Description |
| :--- | :--- |
| `enhanced_emotion_classification.ipynb` | Classical feature engineering + stacking ensemble notebook |
| `kaggle_hybrid_emotion_classification.ipynb` | Hybrid multimodal CNN/RNN training notebook |
| `hybrid_emotion_classifier.py` | Hybrid model definition |
| `hybrid_training_framework.py` | Training and evaluation utilities |
| `web_app.py`, `cli_predictor.py` | Local web and CLI inference entrypoints |
| `DEPLOYMENT_GUIDE.md`, `OVERFITTING_FIX_SUMMARY.md` | Deployment and regularization notes |

## Quick Start
```bash
pip install -r requirements.txt
jupyter notebook enhanced_emotion_classification.ipynb
jupyter notebook kaggle_hybrid_emotion_classification.ipynb
```