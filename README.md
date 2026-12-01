# 🛡️ VaaniShield AI

**Deepfake Audio Detection for Vernacular Indian Languages**

> “Because Every Voice Deserves Verification”

**Team:** PENTASONIC  
**Hackathon:** Paradigm Shift Hackathon 2026  
**Problem Statement ID:** ZONE 010  
**Theme:** CYBERSEC / AI  

---

## ⭐ Key Features

- Detects **Real vs Synthetic / Deepfake** speech
- **Multi-model ensemble ready**:
  - Random Forest (best overall, highly robust)
  - K-Nearest Neighbours (k=7)
  - MLP Neural Network
- Rich **421-dimensional** engineered features
  - MFCC (mean + std + delta)
  - Mel-spectrogram statistics
  - Log-STFT band statistics
  - Spectral centroid / bandwidth / contrast / flatness
  - Chroma + Tonnetz
  - ZCR, RMS, onset & tempo features
- Clean Streamlit web interface with live recording support
- Confidence score + safety guidance
- Designed for **Bengali & Hindi** (expandable to other Indian languages)
- Lightweight — runs on CPU / laptop / Streamlit Cloud

---

## 🏗️ System Architecture

```
Audio → Load → Normalize → Feature Extraction (421-D)
                                      │
                    ┌─────────────────┼─────────────────┐
                    │                 │                 │
              Random Forest         KNN (k=7)         MLP
                    │                 │                 │
                    └─────────────────┼─────────────────┘
                                      ↓
                               Genuine / Synthetic
```

---

## 🚀 Quick Start

```bash
cd vaanishield_ai
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Train models (if needed)
python -m src.train_model

# Launch app
streamlit run app.py
# or
./run.sh
```

---

## ☁️ Deploy on Streamlit Cloud

1. Push the repository to GitHub
2. Go to https://share.streamlit.io
3. Connect the repo → Main file path: `app.py`
4. Deploy

---

## 📁 Project Structure

```
vaanishield_ai/
├── app.py                     # Streamlit multi-model UI
├── requirements.txt
├── README.md
├── run.sh
├── models/
│   ├── vaanishield_rf_model.joblib
│   ├── vaanishield_knn_model.joblib
│   ├── vaanishield_mlp_model.joblib
│   ├── vaanishield_scaler.joblib
│   └── model_meta.joblib
├── src/
│   ├── feature_extraction.py  # 421-D feature engine
│   └── train_model.py         # RF + KNN + MLP training
└── samples/                   # Test audio files
```

---

## 🧠 Models & Performance (Synthetic Validation)

| Model              | Accuracy | Strengths                          |
|--------------------|----------|------------------------------------|
| **Random Forest**  | Highest  | Best overall, robust to variance   |
| KNN (k=7)          | Very high| Simple & competitive               |
| MLP Neural Net     | High     | Learns non-linear patterns         |

> Note: Current models are trained on carefully designed synthetic feature distributions for reliable demo & deployment.  
> For production, retrain on real datasets (BanglaFake, IndicSynth, ASVspoof, etc.).

---

## 📈 Future Enhancements

- 2D CNN / spectrogram-based models
- wav2vec 2.0 / HuBERT / Whisper fine-tuning
- Real-time microphone streaming
- API endpoint for enterprise integration
- Explainable AI (feature importance / SHAP)
- Support for more Indian languages

---

## ⚠️ Disclaimer

This is a research / hackathon prototype.  
Detection results are probabilistic.  
**Do not treat model output as legal proof.**

---

**Built with ❤️ for Vernacular India**  
Team PENTASONIC · IEEE Student Branch, Jalpaiguri Government Engineering College
