
import os
import numpy as np
import pandas as pd
import librosa

df = pd.read_csv("dataset_labels.csv")

audio_folder = "CREMA_Small_Dataset/AudioWAV"

features = []

print("Starting MFCC Feature Extraction...")

for index, row in df.iterrows():

    path = os.path.join(audio_folder, row["filename"])

    try:
        audio, sr = librosa.load(path, sr=22050)

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=40
        )

        mean = np.mean(mfcc, axis=1)
        std = np.std(mfcc, axis=1)

        feature_row = {}

        for i in range(40):
            feature_row[f"mfcc_mean_{i}"] = mean[i]
            feature_row[f"mfcc_std_{i}"] = std[i]

        feature_row["age"] = row["age"]
        feature_row["gender"] = row["gender"]
        feature_row["emotion"] = row["emotion"]
        feature_row["actor_id"] = row["actor_id"]

        features.append(feature_row)

        print("Processed:", index + 1, "/", len(df))

    except Exception as e:
        print("Error:", row["filename"], e)

result = pd.DataFrame(features)

result.to_csv("voice_features.csv", index=False)

print("\nFeature extraction completed!")
print("Total processed:", len(result))
print("Saved as voice_features.csv")
