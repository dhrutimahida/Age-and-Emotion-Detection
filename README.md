# Voice Age and Emotion Detection

## 1. Project Overview

Voice Age and Emotion Detection is a Machine Learning project that analyzes voice recordings to estimate age, predict gender and identify emotions for predicted senior-citizen voices.

The application is developed using Python and Streamlit.

## 2. Project Objectives

- Estimate age from voice recordings.
- Predict gender from voice features.
- Display a message when a female voice is predicted.
- Identify senior-citizen predictions (estimated age above 60).
- Detect emotion for predicted senior-citizen voices.
- Provide a simple graphical user interface.

## 3. Technologies Used

- Python 3.13
- Streamlit
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Joblib
- CREMA-D Dataset

## 4. Dataset

The project uses 300 selected audio recordings from the CREMA-D dataset.

Audio features are extracted using Mel-Frequency Cepstral Coefficients (MFCC).

The extracted features are stored in `voice_features.csv`.

## 5. Machine Learning Models

Three machine learning models were developed:

1. Gender Classification Model
2. Age Prediction Model
3. Emotion Classification Model

The trained models are saved in the `models` folder.

## 6. Model Evaluation

| Model | Evaluation |
|---|---:|
| Gender Accuracy | 95.18% |
| Age Mean Absolute Error | 13.84 years |
| Emotion Accuracy | 26.51% |

These results are based on the selected dataset and one speaker-wise train-test split.

## 7. Application Features

- Upload WAV audio recordings.
- Predict voice gender.
- Display "Upload male voice." when female is predicted.
- Estimate age for predicted male voices.
- Display senior-citizen status when estimated age is above 60.
- Predict emotion for senior-citizen predictions.

## 8. How to Run the Project

Install the required libraries:

```bash
pip install streamlit librosa numpy pandas scikit-learn joblib soundfile
```

Run the application:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## 9. Limitations

- Predictions are estimates and may not always be accurate.
- The dataset contains a limited number of recordings.
- Senior-citizen recordings are limited and come from one speaker.
- Emotion classification performance needs further improvement.
- The application is intended for educational purposes and not for actual age or identity verification.

## 10. Conclusion

This project demonstrates the use of machine learning and audio feature extraction for voice-based age estimation, gender classification and emotion detection through a Streamlit graphical user interface.

## Demo Video

Watch the project demonstration here:

[Click here to watch Age and Emotion Detection Demo](https://drive.google.com/file/d/1odcAMJVJxWyrW4BCJA3xcQ_d_KyuOyU-/view?usp=sharing)
