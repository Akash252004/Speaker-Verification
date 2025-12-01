import os
from typing import List, Optional
import numpy as np
import soundfile as sf
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from tensorflow import keras
import json
from pathlib import Path

from sv.model import build_inference_model
from sv.layers.attention import TemporalAttention
from sv.layers.arcface import ArcFace
from api.db import ensure_tables, upsert_user, get_user_embedding, get_all_users, log_login


app = FastAPI(title="Speaker Verification API - Production Security")
_model = None
_thresholds = None


# --------------------------
# PRODUCTION THRESHOLDS
# --------------------------
def load_production_thresholds():
    """Load production thresholds from tuning script output."""
    global _thresholds
    
    threshold_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), 
        "checkpoints", 
        "production_thresholds.json"
    )
    
    if os.path.exists(threshold_path):
        with open(threshold_path, 'r') as f:
            _thresholds = json.load(f)
        print(f"✅ Loaded production thresholds: cosine={_thresholds['cosine_threshold']:.4f}, "
              f"euclidean={_thresholds['euclidean_threshold']:.4f}, EER={_thresholds['eer_cosine']*100:.2f}%")
    else:
        # Fallback to conservative defaults if threshold tuning not run yet
        _thresholds = {
            "cosine_threshold": 0.70,  # Conservative default
            "euclidean_threshold": 0.55,
            "eer_cosine": 0.10,
            "eer_euclidean": 0.10
        }
        print(f"⚠️  WARNING: Production thresholds not found at {threshold_path}")
        print(f"⚠️  Using conservative defaults: cosine=0.70, euclidean=0.55")
        print(f"⚠️  Run 'python tools/tune_verification_threshold.py' to calculate optimal thresholds")


def get_thresholds():
    """Get current verification thresholds."""
    global _thresholds
    if _thresholds is None:
        load_production_thresholds()
    return _thresholds


# --------------------------
# MODEL LOADING
# --------------------------
def get_model():
    global _model
    if _model is None:
        _model = build_inference_model(input_dim=80, embedding_dim=256, lstm_units=256)
        ckpt = os.path.join(os.path.dirname(os.path.dirname(__file__)), "checkpoints", "sv_data2_best.h5")
        if not os.path.exists(ckpt):
            raise RuntimeError(f"Model checkpoint not found: {ckpt}")

        try:
            full = keras.models.load_model(
                ckpt,
                custom_objects={"TemporalAttention": TemporalAttention, "ArcFace": ArcFace}
            )
            backbone = None
            if isinstance(full, keras.Model) and getattr(full, "name", None) == "sv_backbone":
                backbone = full
            else:
                for layer in full.layers:
                    if isinstance(layer, keras.Model) and getattr(layer, "name", None) == "sv_backbone":
                        backbone = layer
                        break
            if backbone is not None:
                _model.set_weights(backbone.get_weights())
            else:
                if isinstance(full, keras.Model) and full.output_shape[-1] == 256:
                    _model = full
                else:
                    _model.load_weights(ckpt)
        except Exception:
            _model.load_weights(ckpt)
    return _model


# --------------------------
# FEATURE EXTRACTION
# --------------------------
def compute_logmel(wav_bytes: bytes):
    import io
    wave, sr = sf.read(io.BytesIO(wav_bytes))
    if wave.ndim > 1:
        wave = np.mean(wave, axis=1)
    max_len = 16000 * 5
    if wave.shape[0] > max_len:
        wave = wave[:max_len]

    if sr != 16000:
        import resampy
        wave = resampy.resample(wave, sr, 16000)
        sr = 16000

    audio = tf.convert_to_tensor(wave, dtype=tf.float32)[None, :]
    frame_length = int(16000 * 0.025)
    frame_step = int(16000 * 0.010)
    stft = tf.signal.stft(audio, frame_length=frame_length, frame_step=frame_step,
                          fft_length=512, window_fn=tf.signal.hann_window)
    mag = tf.abs(stft)
    mel_w = tf.signal.linear_to_mel_weight_matrix(80, mag.shape[-1], 16000, 80.0, 7600.0)
    mel = tf.tensordot(mag, mel_w, axes=1)
    logm = tf.math.log(tf.maximum(mel, 1e-6))
    mean = tf.reduce_mean(logm, axis=1, keepdims=True)
    std = tf.math.reduce_std(logm, axis=1, keepdims=True) + 1e-5
    norm = (logm - mean) / std
    return tf.squeeze(norm, axis=0)


# --------------------------
# EMBEDDING WITH L2 NORMALIZATION
# --------------------------
def embed_from_wav_bytes(wav_bytes: bytes) -> np.ndarray:
    """
    Extract L2-normalized embedding from WAV bytes.
    CRITICAL: Always returns L2-normalized embedding.
    """
    import io
    wave, sr = sf.read(io.BytesIO(wav_bytes))
    if wave.ndim > 1:
        wave = np.mean(wave, axis=1)
    duration = len(wave) / sr

    # 1️⃣ Reject too short audio
    if duration < 1.0:
        raise HTTPException(status_code=400, detail="Audio too short (<1s). Please record longer speech.")

    # 2️⃣ Reject silence or low-quality input
    rms = np.sqrt(np.mean(wave ** 2))
    zcr = np.mean(np.abs(np.diff(np.sign(wave))))  # Zero Crossing Rate

    if rms < 0.02:
        raise HTTPException(status_code=400, detail="Audio is too silent or empty.")
    if zcr < 0.01:
        raise HTTPException(status_code=400, detail="No speech detected. Please speak clearly.")

    # 3️⃣ Extract embeddings
    feats = compute_logmel(wav_bytes)
    feats = tf.expand_dims(feats, 0)
    model = get_model()
    emb, _ = model.predict(feats, verbose=0)
    emb = emb[0]  # Extract first (and only) embedding
    
    # 4️⃣ CRITICAL: L2 normalize
    emb = emb / (np.linalg.norm(emb) + 1e-8)
    
    return emb.astype(np.float32)


def normalize_embedding(emb: np.ndarray) -> np.ndarray:
    """
    Ensure embedding is L2-normalized.
    Defense-in-depth: normalize even if already normalized.
    """
    emb = np.array(emb, dtype=np.float32)
    norm = np.linalg.norm(emb)
    if norm < 1e-8:
        raise ValueError("Zero-norm embedding detected")
    return emb / norm


# --------------------------
# STARTUP
# --------------------------
@app.on_event("startup")
def _init():
    ensure_tables()
    load_production_thresholds()


# --------------------------
# REGISTER USER (ENROLLMENT)
# --------------------------
@app.post("/register")
async def register(user_id: str = Form(...), files: List[UploadFile] = File(...)):
    """
    Register a new user with voice samples.
    
    CRITICAL: All embeddings are L2-normalized before averaging and storage.
    """
    if not (2 <= len(files) <= 4):
        raise HTTPException(status_code=400, detail="Provide 2–4 WAV files for enrollment")
    
    embs = []
    for f in files:
        if not f.filename.lower().endswith(".wav"):
            raise HTTPException(status_code=400, detail="Only .wav supported")
        wav_bytes = await f.read()
        
        # Extract L2-normalized embedding
        emb = embed_from_wav_bytes(wav_bytes)
        embs.append(emb)
    
    # Stack and average
    embs = np.stack(embs, axis=0)
    template = embs.mean(axis=0)
    
    # CRITICAL: L2 normalize the averaged template
    template = normalize_embedding(template)
    
    # Store normalized template
    upsert_user(
        user_id, 
        template.tolist(), 
        len(files),
        "logmel80_25ms_10ms_cmvn_v2",
        "sv_tempcnn_bilstm_attn_arcface_d256_v2_normalized"
    )
    
    return JSONResponse({
        "status": "registered", 
        "user_id": user_id,
        "samples": len(files),
        "embedding_norm": float(np.linalg.norm(template))  # Should be ~1.0
    })


# --------------------------
# LOGIN / VERIFY USER (1:1 VERIFICATION ONLY)
# --------------------------
@app.post("/login")
async def login(user_id: str = Form(...), file: UploadFile = File(...)):
    """
    STRICT 1:1 VERIFICATION ONLY.
    
    User MUST claim an identity (user_id is required).
    System verifies probe against ONLY that claimed user's template.
    No 1:N searching. No fallback identification.
    
    This is the ONLY correct authentication flow.
    """
    if not user_id:
        raise HTTPException(
            status_code=400, 
            detail="user_id is required for verification. Use /identify endpoint for 1:N identification."
        )
    
    # Extract probe embedding (L2-normalized)
    wav_bytes = await file.read()
    probe_emb = embed_from_wav_bytes(wav_bytes)
    
    # Fetch ONLY the claimed user's template
    template_list = get_user_embedding(user_id)
    if template_list is None:
        raise HTTPException(status_code=404, detail=f"User '{user_id}' not found. Please register first.")
    
    # Load and normalize template (defense-in-depth)
    template = normalize_embedding(template_list)
    
    # Get production thresholds
    thresholds = get_thresholds()
    cosine_threshold = thresholds["cosine_threshold"]
    euclidean_threshold = thresholds["euclidean_threshold"]
    
    # Compute similarity metrics
    cosine = float(np.dot(probe_emb, template))
    euclidean = float(np.linalg.norm(probe_emb - template))
    
    # STRICT verification decision
    # Both conditions must be satisfied for acceptance
    accepted = (cosine >= cosine_threshold) and (euclidean <= euclidean_threshold)
    
    # Log the attempt
    try:
        log_login(user_id, cosine, accepted)
    except Exception as e:
        print(f"Warning: Failed to log login attempt: {e}")
    
    return JSONResponse({
        "user_id": user_id,
        "cosine_similarity": round(cosine, 4),
        "euclidean_distance": round(euclidean, 4),
        "accepted": accepted,
        "thresholds": {
            "cosine": cosine_threshold, 
            "euclidean": euclidean_threshold
        },
        "eer": f"{thresholds['eer_cosine']*100:.2f}%"
    })


# --------------------------
# IDENTIFY USER (1:N IDENTIFICATION - SEPARATE FROM AUTH)
# --------------------------
@app.post("/identify")
async def identify(file: UploadFile = File(...)):
    """
    Open-set speaker identification (1:N).
    
    This is NOT for authentication! Use /login for verification.
    This endpoint finds the best matching enrolled user.
    """
    # Extract probe embedding
    wav_bytes = await file.read()
    probe_emb = embed_from_wav_bytes(wav_bytes)
    
    # Get all enrolled users
    users = get_all_users()
    if not users:
        raise HTTPException(status_code=404, detail="No enrolled users found")
    
    # Get thresholds
    thresholds = get_thresholds()
    # For identification, use stricter threshold
    identification_threshold = min(0.95, thresholds["cosine_threshold"] + 0.10)
    
    best_user = None
    best_cosine = -1.0
    best_euclidean = float('inf')
    
    for uid, tmpl_list in users:
        tmpl = normalize_embedding(tmpl_list)
        cos = float(np.dot(probe_emb, tmpl))
        dist = float(np.linalg.norm(probe_emb - tmpl))
        
        if cos > best_cosine:
            best_cosine = cos
            best_euclidean = dist
            best_user = uid
    
    # For identification, require very high confidence
    accepted = (best_cosine >= identification_threshold) and (best_euclidean <= 0.5)
    
    try:
        if best_user:
            log_login(best_user, best_cosine, accepted)
    except Exception as e:
        print(f"Warning: Failed to log identification attempt: {e}")
    
    return JSONResponse({
        "identified_user": best_user,
        "cosine_similarity": round(best_cosine, 4),
        "euclidean_distance": round(best_euclidean, 4),
        "accepted": accepted,
        "threshold": identification_threshold,
        "note": "This is identification, not verification. For authentication, use /login with claimed user_id."
    })


# --------------------------
# USER EXISTENCE CHECK
# --------------------------
@app.get("/user/{user_id}")
async def get_user(user_id: str):
    """Check if a user template exists in the database."""
    tmpl = get_user_embedding(user_id)
    if tmpl is None:
        raise HTTPException(status_code=404, detail="User not found")
    return JSONResponse({
        "user_id": user_id, 
        "has_template": True, 
        "dimension": len(tmpl)
    })


# --------------------------
# HEALTH CHECK
# --------------------------
@app.get("/health")
async def health():
    """Health check endpoint."""
    return JSONResponse({
        "status": "healthy",
        "model_loaded": _model is not None,
        "thresholds_loaded": _thresholds is not None,
        "thresholds": get_thresholds() if _thresholds else None
    })