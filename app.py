import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from ser.data import (
    EMOTION_LABELS,
    FeatureExtractor,
    load_audio,
)
from ser.model import SERModel


# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide",
)


# -----------------------------
# Styling
# -----------------------------

st.markdown(
    """
<style>
    .main {
        background-color: #101827;
    }

    .block-container {
        padding-top: 2rem;
    }

    .hero {
        padding: 25px;
        border-radius: 15px;
        background: linear-gradient(120deg, #243b55, #141e30);
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        margin-bottom: 8px;
    }

    .hero p {
        color: #cbd5e1;
        font-size: 16px;
    }

    .result {
        padding: 25px;
        border-radius: 15px;
        background-color: #1e293b;
        text-align: center;
    }

    .result h2 {
        color: #38bdf8;
        font-size: 32px;
    }

    .result p {
        color: #cbd5e1;
    }
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------
# Load model
# -----------------------------

@st.cache_resource
def load_model():
    checkpoint_path = Path("checkpoints/best_model.pt")

    if not checkpoint_path.exists():
        return None, None, None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    config = checkpoint["config"]
    labels = checkpoint.get("labels", EMOTION_LABELS)

    model = SERModel(
        in_channels=4,
        num_classes=len(labels),
        dropout=float(config.get("dropout", 0.4)),
    ).to(device)

    state_dict = checkpoint.get("model_state_dict", checkpoint.get("model_state"))
    model.load_state_dict(state_dict)
    model.eval()

    extractor = FeatureExtractor(config)
    if checkpoint.get("feature_mean") is not None and checkpoint.get("feature_std") is not None:
        extractor.feature_mean = checkpoint["feature_mean"].to(device)
        extractor.feature_std = checkpoint["feature_std"].to(device)

    return model, extractor, (device, config, labels)


# -----------------------------
# Predict audio
# -----------------------------

def predict_audio(audio_path, model, extractor, device, config):
    duration = float(config.get("duration", config.get("duration_seconds", 3.5)))

    waveform = load_audio(
        audio_path,
        sample_rate=int(config["sample_rate"]),
        duration=duration,
    )

    features = extractor(waveform.to(device)).unsqueeze(0)

    with torch.no_grad():
        logits = model(features)
        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_index = int(probabilities.argmax())
    return predicted_index, probabilities.cpu().numpy()


# -----------------------------
# Header
# -----------------------------

st.markdown(
    """
<div class="hero">
    <h1>🎙️ Speech Emotion Recognition</h1>
    <p>
        An AI-powered application that recognizes human emotions
        from speech audio using CNN, BiLSTM and Attention.
    </p>
</div>
""",
    unsafe_allow_html=True,
)


# -----------------------------
# Sidebar
# -----------------------------

with st.sidebar:
    st.title("About the project")
    st.write(
        "This application analyzes speech audio "
        "and predicts one of eight emotional states."
    )
    st.divider()
    st.subheader("Model architecture")
    st.write("1. Log-Mel Spectrogram")
    st.write("2. Delta Log-Mel & MFCC")
    st.write("3. Residual 2D CNN")
    st.write("4. BiLSTM")
    st.write("5. Attention + Mean Pooling")
    st.write("6. Emotion classifier")
    st.divider()
    st.caption("Dataset: RAVDESS Speech Audio")
    st.caption("Input: WAV audio")
    st.caption("Classes: 8 emotions")


# -----------------------------
# Model availability
# -----------------------------

model, extractor, model_info = load_model()

if model is None:
    st.warning(
        "No trained model was found. "
        "Please run train.py before using the application."
    )
    st.code(
        'python train.py --data "path/to/RAVDESS.zip"',
        language="powershell",
    )
    st.stop()

device, config, labels = model_info


# -----------------------------
# Main interface
# -----------------------------

left, right = st.columns([1, 1])

with left:
    st.subheader("Upload speech audio")
    uploaded_file = st.file_uploader(
        "Choose a WAV file",
        type=["wav"],
    )

    if uploaded_file is not None:
        st.audio(
            uploaded_file.getvalue(),
            format="audio/wav",
        )
        st.success("Audio uploaded successfully.")

        if st.button(
            "Analyze emotion",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("Analyzing speech..."):
                suffix = Path(uploaded_file.name).suffix or ".wav"

                with tempfile.NamedTemporaryFile(
                    suffix=suffix,
                    delete=False,
                ) as temp_file:
                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                try:
                    predicted_index, probabilities = predict_audio(
                        temp_path,
                        model,
                        extractor,
                        device,
                        config,
                    )

                    st.session_state["prediction"] = {
                        "emotion": labels[predicted_index],
                        "probabilities": probabilities,
                        "filename": uploaded_file.name,
                    }

                except Exception as error:
                    st.error(f"Could not analyze audio: {error}")

                finally:
                    Path(temp_path).unlink(missing_ok=True)


# -----------------------------
# Results
# -----------------------------

with right:
    st.subheader("Recognition results")

    if "prediction" not in st.session_state:
        st.info(
            "Upload a WAV audio file and click "
            "'Analyze emotion' to see the prediction."
        )
    else:
        result = st.session_state["prediction"]
        emotion = result["emotion"]
        probabilities = result["probabilities"]
        confidence = float(probabilities.max()) * 100

        st.markdown(
            f"""
            <div class="result">
                <p>Predicted emotion</p>
                <h2>{emotion.upper()}</h2>
                <p>Confidence: {confidence:.2f}%</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        st.write("**Audio file:**", result["filename"])
        st.write("**Emotion probabilities**")

        dataframe = pd.DataFrame({
            "Emotion": labels,
            "Probability": probabilities,
        })

        dataframe = dataframe.sort_values(
            "Probability",
            ascending=False,
        )

        st.bar_chart(
            dataframe.set_index("Emotion"),
            horizontal=True,
        )

        st.dataframe(
            dataframe.style.format({
                "Probability": "{:.2%}",
            }),
            use_container_width=True,
            hide_index=True,
        )


# -----------------------------
# Footer
# -----------------------------

st.divider()
st.caption(
    "Speech Emotion Recognition | "
    "Residual 2D-CNN + BiLSTM + Attention | RAVDESS"
)