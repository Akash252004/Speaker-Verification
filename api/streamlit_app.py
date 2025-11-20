import io
import os
import requests
import base64
import wave
import struct
import numpy as np
import streamlit as st
from streamlit_mic_recorder import mic_recorder

# Optional: high-quality resampling using librosa (if available)
try:
    import soundfile as sf
    import librosa
except Exception:
    sf = None
    librosa = None


API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="SV Auth", layout="centered")

if "view" not in st.session_state:
    st.session_state.view = "register"  # or "login"
if "clips" not in st.session_state:
    st.session_state.clips = []  # list of (name, bytes)
if "user" not in st.session_state:
    st.session_state.user = None
if "login_step" not in st.session_state:
    st.session_state.login_step = "enter_id"  # enter_id, record
if "current_user_id" not in st.session_state:
    st.session_state.current_user_id = None

st.title("Speaker Verification Auth")

col1, col2 = st.columns(2)
with col1:
    if st.button("Register view"):
        st.session_state.view = "register"
with col2:
    if st.button("Login view"):
        st.session_state.view = "login"


def convert_to_wav(audio_bytes):
    import io
    import wave
    import struct
    
    # Create an in-memory wave file
    wav_io = io.BytesIO()
    with wave.open(wav_io, 'wb') as wav_file:
        wav_file.setnchannels(1)  # mono
        wav_file.setsampwidth(2)  # 2 bytes per sample
        wav_file.setframerate(16000)  # 16kHz
        
        # Convert raw bytes to samples
        samples = []
        for i in range(0, len(audio_bytes), 2):
            sample = struct.unpack('<h', audio_bytes[i:i+2])[0]
            samples.append(sample)
        
        # Write samples to wav
        wav_file.writeframes(struct.pack('<' + 'h'*len(samples), *samples))
    
    return wav_io.getvalue()


def resample_to_16k(wav_bytes: bytes) -> bytes:
    """Return WAV bytes that are mono 16kHz PCM16. If librosa/soundfile are available
    they will be used to resample. Otherwise, return the original bytes.
    """
    if sf is None or librosa is None:
        # dependencies missing, return as-is; backend will validate sample rate
        return bytes(wav_bytes)

    try:
        # Read any wav-like bytes
        data, sr = sf.read(io.BytesIO(wav_bytes), dtype='float32')
    except Exception:
        # Not a wav file, attempt to decode as base64 or raw and wrap
        try:
            decoded = base64.b64decode(wav_bytes)
            data, sr = sf.read(io.BytesIO(decoded), dtype='float32')
        except Exception:
            # Give up and return original bytes
            return bytes(wav_bytes)

    # Convert to mono if needed
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    if sr != 16000:
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
        sr = 16000

    # Write PCM16 WAV to bytes
    out = io.BytesIO()
    sf.write(out, data, sr, subtype='PCM_16', format='WAV')
    return out.getvalue()


def normalize_audio_bytes(raw):
    """Return proper WAV bytes for downstream processing.

    Handles several possible return formats from the mic component:
    - bytes already containing a RIFF/WAV file -> returned as-is
    - base64-encoded string (optionally data URI) -> decoded
    - bytes that are actually ASCII base64 -> decoded
    - otherwise assume raw PCM 16-bit LE samples and wrap in a WAV
    """
    import base64
    # If it's a str, decode possible data-uri / base64
    if isinstance(raw, str):
        try:
            if raw.startswith("data:"):
                raw = raw.split(",", 1)[1]
            return base64.b64decode(raw)
        except Exception:
            # fallthrough to error
            pass

    # If it's bytes and already a WAV (RIFF) header, return
    if isinstance(raw, (bytes, bytearray)):
        if raw[:4] == b"RIFF":
            return bytes(raw)
        # If it looks like ascii base64, try decode
        try:
            txt = raw.decode("utf-8")
            # likely base64 in bytes
            if all(c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=\n\r" for c in txt[:100]):
                try:
                    decoded = base64.b64decode(txt)
                    if decoded[:4] == b"RIFF":
                        return decoded
                except Exception:
                    pass
        except Exception:
            pass

    # As a last resort, assume raw PCM16 LE and wrap into WAV
    try:
        return convert_to_wav(bytes(raw))
    except Exception:
        # give up and return raw bytes as-is
        return bytes(raw)


def trigger_rerun():
    """Compatibility wrapper for rerunning the Streamlit script."""
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()

def submit_register(user_id: str):
    # Require 2-4 clips for enrollment
    if not user_id:
        st.error("Enter a user id")
        return
    num_clips = len(st.session_state.clips)
    if not (2 <= num_clips <= 4):
        st.error(f"Please record 2-4 clips for registration. Recorded: {num_clips}")
        return

    multipart = [("user_id", (None, user_id))]
    for idx, (name, data) in enumerate(st.session_state.clips):
        # Normalize and resample to 16k before upload for best UX
        try:
            raw = normalize_audio_bytes(data)
            wav_data = resample_to_16k(raw)
        except Exception:
            wav_data = normalize_audio_bytes(data)

        multipart.append(("files", (name or f"clip{idx+1}.wav", wav_data, "audio/wav")))
    resp = requests.post(f"{API_BASE}/register", files=multipart, timeout=120)
    if resp.ok:
        j = resp.json()
        st.success(f"Registered {j.get('user_id')} — status ok ({num_clips} clips)")
        st.session_state.clips = []
    else:
        st.error(f"Error {resp.status_code}: {resp.text}")


def check_user_exists(user_id: str):
    resp = requests.get(f"{API_BASE}/user/{user_id}", timeout=10)
    if resp.ok:
        return True
    elif resp.status_code == 404:
        st.error("User not found. Please register first.")
        return False
    else:
        st.error(f"Error checking user: {resp.status_code}")
        return False


def submit_login(user_id: str, wav_bytes: bytes):
    if not user_id or not wav_bytes:
        st.error("User ID and voice recording required")
        return
    try:
        raw = normalize_audio_bytes(wav_bytes)
        wav_data = resample_to_16k(raw)
    except Exception:
        wav_data = normalize_audio_bytes(wav_bytes)

    multipart = [
        ("user_id", (None, user_id)),
        ("file", ("login.wav", wav_data, "audio/wav")),
    ]
    resp = requests.post(f"{API_BASE}/login", files=multipart, timeout=60)
    if resp.ok:
        try:
            j = resp.json()
        except Exception:
            st.error("Unexpected response from server")
            return

        distance = j.get("euclidean_distance")
        if distance is None:
            distance = j.get("distance")
        cosine = j.get("cosine_similarity")
        accepted = j.get("accepted")
        best_user = j.get("user_id") or "unknown"

        dist_display = f"{distance:.3f}" if isinstance(distance, (int, float)) else "N/A"
        cos_display = f"{cosine:.3f}" if isinstance(cosine, (int, float)) else "N/A"

        if accepted:
            st.success(f"Login accepted for {best_user} — distance: {dist_display}, cosine: {cos_display}")
            # persist the logged-in user in session state and show welcome view
            st.session_state.user = best_user
            st.session_state.login_step = "enter_id"  # Reset for next use
            st.session_state.current_user_id = None
            trigger_rerun()
        else:
            # Borderline handling — we don't know close/open here; server used distance threshold
            st.error(f"Login denied for {best_user} — distance: {dist_display}, cosine: {cos_display}")
            # If borderline, server could include a 'borderline' flag; for now suggest retry
            if isinstance(distance, (int, float)) and 0.4 <= float(distance) < 0.6:
                st.warning("Borderline match — please retry or provide a new phrase")
            st.session_state.login_step = "record"  # Stay in record for retry
            trigger_rerun()
    else:
            st.error(f"Error during login: {resp.status_code} - {resp.text}")
            st.session_state.login_step = "record"


if st.session_state.view == "register":
    st.header("Register (record 2-4 clips)")
    st.write("Note: recordings longer than 5 seconds will be automatically trimmed to 5s on the server.")
    user_id = st.text_input("User ID", key="reg_user")
    st.write(f"Recorded: {len(st.session_state.clips)} (max 4)")

    # Show recorder only while we have fewer than 4 clips
    if len(st.session_state.clips) < 4:
        st.caption("Use the recorder below to capture up to 4 short clips (about 5 seconds each).")
        mic_key = f"reg_mic_{len(st.session_state.clips)}"
        audio = mic_recorder(
            start_prompt="Start recording",
            stop_prompt="Stop",
            key=mic_key,
        )
        if audio and isinstance(audio, dict) and audio.get("bytes"):
            # Prevent duplicate append (check if last clip is recent)
            if not st.session_state.clips or st.session_state.clips[-1][1] != audio["bytes"]:
                st.success(f"Recording {len(st.session_state.clips)+1} saved")
                st.session_state.clips.append((f"clip{len(st.session_state.clips)+1}.wav", audio["bytes"]))
                trigger_rerun()
    else:
        st.info("Maximum recordings reached (4). Press Submit to register or Remove last to re-record.")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Remove last clip"):
            if st.session_state.clips:
                st.session_state.clips.pop()
                trigger_rerun()
    with col_b:
        if st.button("Clear all clips"):
            st.session_state.clips = []
            trigger_rerun()

    if st.button("Submit registration"):
        submit_register(user_id)

else:
    # If already logged in via voice, show a short welcome pane
    if st.session_state.user:
        st.header(f"Welcome, {st.session_state.user}! 🎤")
        st.write("You are logged in via voice verification.")
        if st.button("Log out"):
            st.session_state.user = None
            st.session_state.login_step = "enter_id"
            st.session_state.current_user_id = None
            trigger_rerun()
        st.stop()  # Stop here to avoid showing login form

    # Login flow
    st.header("Login")
    st.write("Note: recordings longer than 5 seconds will be automatically trimmed to 5s on the server.")

    if st.session_state.login_step == "enter_id":
        input_col, button_col = st.columns([4, 1])
        with input_col:
            user_id_input = st.text_input("User ID", key="login_user", placeholder="Enter your user ID")
        user_id = user_id_input
        with button_col:
            st.write("")
            if st.button("Verify", key="verify_btn", disabled=not user_id.strip(), use_container_width=True):
                if check_user_exists(user_id):
                    st.session_state.current_user_id = user_id
                    st.session_state.login_step = "record"
                    st.success(f"User {user_id} verified. Now record your voice.")
                    trigger_rerun()
                else:
                    st.session_state.login_step = "enter_id"  # Stay
        if not user_id.strip():
            st.info("Enter your user ID and click Verify to proceed.")

    elif st.session_state.login_step == "record":
        user_id = st.session_state.current_user_id
        st.write(f"Verifying voice for user: {user_id}")
        st.caption("Record a fresh sample using the recorder below.")
        audio = mic_recorder(start_prompt="Start", stop_prompt="Stop & Verify", key="login_mic")
        if audio and isinstance(audio, dict) and audio.get("bytes"):
            st.info("Processing voice…")
            submit_login(user_id, audio["bytes"])
            st.session_state.login_step = "enter_id"  # Reset after attempt
            st.stop()

        # Back button
        if st.button("Back to ID entry"):
            st.session_state.login_step = "enter_id"
            st.session_state.current_user_id = None
            trigger_rerun()


