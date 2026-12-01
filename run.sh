#!/bin/bash
# VaaniShield AI - Quick Launch Script

echo "🛡️ Starting VaaniShield AI..."

# Ensure models exist
if [ ! -f "models/vaanishield_rf_model.joblib" ]; then
    echo "Training model for the first time..."
    python3 -m src.train_model
fi

# Launch Streamlit
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
