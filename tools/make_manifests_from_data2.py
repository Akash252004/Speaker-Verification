import os
import csv
import random
from pathlib import Path

DATA2_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "data2")
MANIFEST_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "manifests")

# Create manifests directory if it doesn't exist
os.makedirs(MANIFEST_DIR, exist_ok=True)

def collect_wavs():
    """Collect all WAV files from data2 directory."""
    wavs = []
    for speaker in os.listdir(DATA2_PATH):
        speaker_dir = os.path.join(DATA2_PATH, speaker)
        if os.path.isdir(speaker_dir):
            for wav in os.listdir(speaker_dir):
                if wav.endswith(".wav"):
                    wav_path = os.path.join(speaker_dir, wav)
                    wavs.append((wav_path, speaker))
    return wavs

def write_manifest(rows, path):
    """Write manifest file."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "speaker_id"])
        writer.writeheader()
        for wav_path, speaker in rows:
            writer.writerow({
                "path": wav_path,
                "speaker_id": speaker
            })

def main():
    # Collect all WAV files
    wavs = collect_wavs()
    random.shuffle(wavs)
    
    # Split into train (80%), validation (10%), and test (10%)
    n = len(wavs)
    train_split = int(0.8 * n)
    val_split = int(0.9 * n)
    
    train_rows = wavs[:train_split]
    val_rows = wavs[train_split:val_split]
    test_rows = wavs[val_split:]
    
    # Write manifest files
    write_manifest(train_rows, os.path.join(MANIFEST_DIR, "train_data2_manifest.csv"))
    write_manifest(val_rows, os.path.join(MANIFEST_DIR, "val_data2_manifest.csv"))
    write_manifest(test_rows, os.path.join(MANIFEST_DIR, "test_data2_manifest.csv"))
    
    print(f"Created manifests with {len(train_rows)} training samples, "
          f"{len(val_rows)} validation samples, and {len(test_rows)} test samples.")

if __name__ == "__main__":
    main()