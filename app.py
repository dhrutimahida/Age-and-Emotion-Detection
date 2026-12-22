
import streamlit as st
import librosa
import numpy as np
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Voice Age and Emotion Detection",
    page_icon="🎙️",
    layout="centered"
)

# Load trained models
gender_model = joblib.load("models/gender_model.pkl")
age_model = joblib.load("models/age_model.pkl")
emotion_model = joblib.load("models/emotion_model.pkl")
emotion_encoder = joblib.load("models/emotion_encoder.pkl")

st.title("🎙️ Voice Age and Emotion Detection")
st.write("Upload a voice recording to analyze voice characteristics.")

uploaded_file = st.file_uploader(
    "Upload Voice File",
    type=["wav"]
)

def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=22050)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    mean = np.mean(mfcc, axis=1)
    std = np.std(mfcc, axis=1)

    features = {}

    for i in range(40):
        features[f"mfcc_mean_{i}"] = mean[i]
        features[f"mfcc_std_{i}"] = std[i]

    return pd.DataFrame([features])

if uploaded_file is not None:

    st.audio(uploaded_file)

    if st.button("Analyze Voice"):

        temp_file = "temp_voice.wav"

        try:
            with open(temp_file, "wb") as f:
                f.write(uploaded_file.getbuffer())

            with st.spinner("Analyzing voice..."):

                features = extract_features(temp_file)

                # Gender prediction
                gender = gender_model.predict(features)[0]

                if str(gender).strip().lower() in [
                    "female", "f", "1"
                ]:

                    st.error("Upload male voice.")

                else:

                    st.success("Male voice prediction")

                    # Age prediction
                    predicted_age = float(
                        age_model.predict(features)[0]
                    )

                    predicted_age = max(0, predicted_age)

                    st.subheader("Age Prediction")
                    st.write(
                        f"Estimated Age: {predicted_age:.1f} years"
                    )

                    # Senior citizen condition
                    if predicted_age > 60:

                        st.warning("Senior Citizen (Estimated)")

                        emotion_prediction = (
                            emotion_model.predict(features)
                        )

                        emotion = emotion_encoder.inverse_transform(
                            emotion_prediction
                        )[0]

                        st.subheader("Emotion Detection")
                        st.write(f"Detected Emotion: {emotion}")

                    else:

                        st.info(
                            "Age is estimated at 60 years or below. "
                            "Emotion detection is not required."
                        )

        except Exception as e:
            st.error(f"Error processing audio: {e}")

        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)

st.divider()
st.caption(
    "Educational ML demonstration. Age, gender and emotion "
    "predictions are estimates and may be inaccurate."
)
