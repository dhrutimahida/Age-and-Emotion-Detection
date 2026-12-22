import os
import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error

# Load extracted features
df = pd.read_csv("voice_features.csv")

feature_columns = [
    col for col in df.columns if col.startswith("mfcc_")
]

X = df[feature_columns]
groups = df["actor_id"]

# Create model folder
os.makedirs("models", exist_ok=True)

# Speaker-wise split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

print("Training samples:", len(train_idx))
print("Testing samples:", len(test_idx))

# 1. Gender Model
gender_model = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(n_estimators=100, random_state=42)
)

gender_model.fit(
    X_train,
    df["gender"].iloc[train_idx]
)

gender_pred = gender_model.predict(X_test)

print("\nGender Accuracy:",
      accuracy_score(df["gender"].iloc[test_idx], gender_pred) * 100)

joblib.dump(gender_model, "models/gender_model.pkl")

# 2. Age Model
age_model = make_pipeline(
    StandardScaler(),
    RandomForestRegressor(n_estimators=100, random_state=42)
)

age_model.fit(
    X_train,
    df["age"].iloc[train_idx]
)

age_pred = age_model.predict(X_test)

print("\nAge Mean Absolute Error:",
      mean_absolute_error(df["age"].iloc[test_idx], age_pred),
      "years")

joblib.dump(age_model, "models/age_model.pkl")

# 3. Emotion Model
emotion_encoder = LabelEncoder()
emotion_labels = emotion_encoder.fit_transform(df["emotion"])

emotion_model = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(n_estimators=100, random_state=42)
)

emotion_model.fit(
    X_train,
    emotion_labels[train_idx]
)

emotion_pred = emotion_model.predict(X_test)

print("\nEmotion Accuracy:",
      accuracy_score(emotion_labels[test_idx], emotion_pred) * 100)

joblib.dump(emotion_model, "models/emotion_model.pkl")
joblib.dump(emotion_encoder, "models/emotion_encoder.pkl")

print("\nAll models trained and saved successfully!")
