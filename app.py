"""
VaaniShield AI - Deepfake Audio Detection for Vernacular Indian Languages
Multi-Model Streamlit Application (Random Forest + KNN + MLP)
"""

import os
import sys
import tempfile
from pathlib import Path

import streamlit as st
import numpy as np
import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.feature_extraction import extract_features_from_array

st.set_page_config(
    page_title="VaaniShield AI | Deepfake Audio Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main-header {
        background: linear-gradient(135deg, #6B21A8 0%, #DB2777 100%);
        padding: 1.5rem 2rem; border-radius: 16px; color: white;
        margin-bottom: 1.5rem; box-shadow: 0 10px 25px rgba(107, 33, 168, 0.3);
    }
    .main-header h1 { margin: 0; font-size: 2.2rem; font-weight: 700; }
    .main-header p { margin: 0.3rem 0 0 0; opacity: 0.95; font-size: 1.1rem; }
    .genuine-box {
        background: linear-gradient(135deg, #ecfdf5, #d1fae5);
        border: 2px solid #10b981; border-radius: 16px; padding: 1.5rem; text-align: center;
    }
    .synthetic-box {
        background: linear-gradient(135deg, #fee2e2, #fecaca);
        border: 2px solid #ef4444; border-radius: 16px; padding: 1.5rem; text-align: center;
    }
    .stButton>button {
        background: linear-gradient(135deg, #7c3aed, #db2777); color: white;
        border: none; border-radius: 10px; padding: 0.6rem 1.5rem; font-weight: 600; width: 100%;
    }
    .footer {
        text-align: center; color: #64748b; font-size: 0.85rem;
        margin-top: 2rem; padding-top: 1rem; border-top: 1px solid #e2e8f0;
    }
    .info-box {
        background: #f0f9ff; border-left: 4px solid #0ea5e9;
        padding: 1rem 1.2rem; border-radius: 0 8px 8px 0; margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    base = Path(__file__).parent / "models"
    scaler = joblib.load(base / "vaanishield_scaler.joblib")
    models = {
        "Random Forest": joblib.load(base / "vaanishield_rf_model.joblib"),
        "KNN (k=7)": joblib.load(base / "vaanishield_knn_model.joblib"),
        "MLP Neural Net": joblib.load(base / "vaanishield_mlp_model.joblib"),
    }
    meta = joblib.load(base / "model_meta.joblib")
    return models, scaler, meta


def predict_audio(y, sr, model, scaler):
    features = extract_features_from_array(y, sr=sr).reshape(1, -1)
    expected = scaler.n_features_in_
    if features.shape[1] != expected:
        if features.shape[1] < expected:
            features = np.pad(features, ((0, 0), (0, expected - features.shape[1])))
        else:
            features = features[:, :expected]
    features_scaled = scaler.transform(features)
    proba = model.predict_proba(features_scaled)[0]
    pred_idx = int(np.argmax(proba))
    confidence = float(proba[pred_idx])
    label = "Genuine" if pred_idx == 0 else "Synthetic"
    return label, confidence, proba


def plot_waveform_and_mfcc(y, sr):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), gridspec_kw={"height_ratios": [1, 1.3]})
    times = np.linspace(0, len(y)/sr, num=len(y))
    axes[0].plot(times, y, color="#7c3aed", linewidth=0.6, alpha=0.9)
    axes[0].set_title("Waveform", fontsize=11, fontweight="bold", color="#4c1d95")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.3)

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    img = librosa.display.specshow(mfccs, x_axis="time", sr=sr, ax=axes[1], cmap="magma")
    axes[1].set_title("MFCC Features", fontsize=11, fontweight="bold", color="#4c1d95")
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")
    plt.tight_layout()
    return fig


def main():
    st.markdown("""
    <div class="main-header">
        <h1>🛡️ VaaniShield AI</h1>
        <p>“Because Every Voice Deserves Verification” · Multi-Model Deepfake Detection</p>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### 🎯 About")
        st.markdown("""
        **VaaniShield AI** detects AI-generated / manipulated speech  
        with focus on **Bengali** and **Hindi**.
        
        **Models available:**
        - **Random Forest** (Best overall ~98%+)
        - **KNN (k=7)**
        - **MLP Neural Network**
        
        **Features:** 400+ dimensional engineered acoustic features  
        (MFCC, Mel, STFT, Chroma, Spectral Contrast, Tonnetz...)
        """)
        st.markdown("---")
        st.markdown("**Team:** PENTASONIC")
        st.caption("Paradigm Shift Hackathon 2026 | ZONE 010")

    models, scaler, meta = load_models()

    col1, col2 = st.columns([1.1, 1])

    with col1:
        st.subheader("📤 Upload or Record Audio")
        st.markdown('<div class="info-box">Supported: WAV, MP3, FLAC, OGG, M4A · Recommended ≤ 15 seconds</div>', unsafe_allow_html=True)

        uploaded_file = st.file_uploader("Choose an audio file", type=["wav", "mp3", "flac", "ogg", "m4a"])
        audio_bytes = st.audio_input("Or record a short voice sample")

        model_name = st.selectbox(
            "Select Detection Model",
            options=list(models.keys()),
            index=0,
            help="Random Forest usually gives the most robust results"
        )

        analyze_btn = st.button("🔍 Analyse Audio", use_container_width=True, type="primary")

    with col2:
        st.subheader("📊 Analysis Result")
        result_placeholder = st.empty()
        viz_placeholder = st.empty()
        details_placeholder = st.empty()

    if analyze_btn:
        audio_source = uploaded_file if uploaded_file is not None else audio_bytes
        if audio_source is None:
            st.warning("⚠️ Please upload an audio file or record one first.")
            st.stop()

        with st.spinner(f"Extracting features & running **{model_name}**..."):
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(audio_source.getvalue() if hasattr(audio_source, "getvalue") else audio_source.read())
                    tmp_path = tmp.name

                y, sr = librosa.load(tmp_path, sr=22050, duration=15.0)
                duration = librosa.get_duration(y=y, sr=sr)
                os.unlink(tmp_path)

                if len(y) < sr * 0.3:
                    st.error("Audio too short. Provide at least 0.5 seconds of speech.")
                    st.stop()

                model = models[model_name]
                label, confidence, proba = predict_audio(y, sr, model, scaler)

                with result_placeholder.container():
                    if label == "Genuine":
                        st.markdown(f"""
                        <div class="genuine-box">
                            <h2 style="color:#047857; margin:0;">✅ GENUINE</h2>
                            <p style="font-size:1.4rem; margin:0.5rem 0; color:#065f46;">
                                Confidence: <strong>{confidence*100:.1f}%</strong>
                            </p>
                            <p style="color:#047857; margin:0;">Likely authentic human speech.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="synthetic-box">
                            <h2 style="color:#b91c1c; margin:0;">⚠️ SYNTHETIC / DEEPFAKE</h2>
                            <p style="font-size:1.4rem; margin:0.5rem 0; color:#991b1b;">
                                Confidence: <strong>{confidence*100:.1f}%</strong>
                            </p>
                            <p style="color:#b91c1c; margin:0;">Signs of AI generation or manipulation detected.</p>
                        </div>
                        """, unsafe_allow_html=True)

                with details_placeholder.container():
                    st.markdown("#### Detailed Scores")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Genuine Prob", f"{proba[0]*100:.1f}%")
                    m2.metric("Synthetic Prob", f"{proba[1]*100:.1f}%")
                    m3.metric("Duration", f"{duration:.1f}s")
                    m4.metric("Model", model_name.split()[0])

                    st.markdown("#### Safety Guidance")
                    if label == "Synthetic":
                        st.warning("""
                        **Recommended actions:**
                        - Do not trust financial / urgent requests made via this voice.
                        - Verify identity through a separate trusted channel.
                        - Report suspected deepfake scams to cyber cell / authorities.
                        - Extra caution with Bengali / Hindi voice messages from unknown sources.
                        """)
                    else:
                        st.success("Classified as likely genuine. Always apply human judgment for high-stakes decisions.")

                    st.caption(f"Model: {model_name} · Feature dim: {scaler.n_features_in_} · Sample rate: {sr} Hz")

                with viz_placeholder.container():
                    st.markdown("#### Audio Visualization")
                    fig = plot_waveform_and_mfcc(y, sr)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

            except Exception as e:
                st.error(f"Error processing audio: {str(e)}")
                st.exception(e)

    # Show model comparison from meta
    with st.expander("📈 Model Performance (on validation set)"):
        if "results" in meta:
            cols = st.columns(3)
            for i, (name, res) in enumerate(meta["results"].items()):
                with cols[i]:
                    st.metric(name.replace("_", " ").title(), f"{res['accuracy']*100:.1f}% Acc")
                    st.caption(f"F1: {res['f1']*100:.1f}%")

    st.markdown("""
    <div class="footer">
        <strong>VaaniShield AI</strong> · Built for Vernacular India · Bengali & Hindi Focus<br>
        Team PENTASONIC · Paradigm Shift Hackathon 2026 · IEEE Student Branch, JGEC<br>
        <em>Disclaimer: Research prototype. Predictions are probabilistic — not legal proof.</em>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
