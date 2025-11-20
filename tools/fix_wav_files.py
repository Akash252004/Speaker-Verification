import os
import soundfile as sf
import numpy as np
from pathlib import Path
import librosa

def process_audio_file(input_path, output_path, target_sr=16000):
    """Process an audio file to ensure it's in the correct format."""
    try:
        # Load audio file with librosa (which is more forgiving with formats)
        audio, sr = librosa.load(input_path, sr=target_sr, mono=True)
        
        # Write as WAV with correct format
        sf.write(output_path, audio, target_sr, subtype='PCM_16')
        return True
    except Exception as e:
        print(f"Error processing {input_path}: {str(e)}")
        return False

def process_directory(data_dir):
    """Process all WAV files in a directory and its subdirectories."""
    data_dir = Path(data_dir)
    success_count = 0
    error_count = 0
    
    for speaker_dir in data_dir.iterdir():
        if not speaker_dir.is_dir():
            continue
            
        print(f"Processing speaker: {speaker_dir.name}")
        speaker_dir = Path(speaker_dir)
        
        # Create temporary directory for processed files
        temp_dir = speaker_dir / "temp"
        temp_dir.mkdir(exist_ok=True)
        
        # Process each WAV file
        for wav_file in speaker_dir.glob("*.wav"):
            output_path = temp_dir / wav_file.name
            if process_audio_file(wav_file, output_path):
                success_count += 1
            else:
                error_count += 1
                
        # Replace original files with processed ones
        for wav_file in temp_dir.glob("*.wav"):
            final_path = speaker_dir / wav_file.name
            os.replace(wav_file, final_path)
            
        # Remove temporary directory
        temp_dir.rmdir()
    
    print(f"\nProcessing complete:")
    print(f"Successfully processed: {success_count} files")
    print(f"Errors encountered: {error_count} files")

if __name__ == "__main__":
    DATA2_DIR = "data2"
    print(f"Processing audio files in {DATA2_DIR}")
    process_directory(DATA2_DIR)