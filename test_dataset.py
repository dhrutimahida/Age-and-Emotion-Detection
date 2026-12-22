
from huggingface_hub import HfApi, hf_hub_download
import os

REPO_ID = "razahtet/crema-d-audio"
SAVE_FOLDER = "CREMA_Small_Dataset"

os.makedirs(SAVE_FOLDER, exist_ok=True)

print("Getting audio file list...")

api = HfApi()
files = api.list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset"
)

audio_files = [
    f for f in files
    if f.lower().endswith(".wav")
]

print("Total audio files:", len(audio_files))

# Select 1000 files spread across the dataset
step = max(1, len(audio_files) // 1000)
selected_files = audio_files[::step][:300]

print("Selected files:", len(selected_files))
print("Starting download...")

for i, file in enumerate(selected_files, 1):
    try:
        hf_hub_download(
            repo_id=REPO_ID,
            filename=file,
            repo_type="dataset",
            local_dir=SAVE_FOLDER
        )
        print("Downloaded:", i, "/", len(selected_files))

    except Exception as e:
        print("Failed:", file, e)

print("Download process completed!")
