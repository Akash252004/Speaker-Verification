import os
from typing import List
import numpy as np
import soundfile as sf
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from tensorflow import keras

from sv.model import build_inference_model
from sv.layers.attention import TemporalAttention
from sv.layers.arcface import ArcFace
from api.db import ensure_tables, upsert_user, get_user_embedding, get_all_users, log_login


app = FastAPI(title="Speaker Verification API")
_model = None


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
# EMBEDDING WITH VALIDATION
# --------------------------
def embed_from_wav_bytes(wav_bytes: bytes):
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
    return emb[0]


# --------------------------
# STARTUP
# --------------------------
@app.on_event("startup")
def _init():
    ensure_tables()


# --------------------------
# REGISTER USER
# --------------------------
@app.post("/register")
async def register(user_id: str = Form(...), files: List[UploadFile] = File(...)):
    if not (2 <= len(files) <= 4):
        raise HTTPException(status_code=400, detail="Provide 2–4 WAV files for enrollment")
    embs = []
    for f in files:
        if not f.filename.lower().endswith(".wav"):
            raise HTTPException(status_code=400, detail="Only .wav supported")
        wav_bytes = await f.read()
        embs.append(embed_from_wav_bytes(wav_bytes))
    embs = np.stack(embs, axis=0)
    owner = embs.mean(axis=0)
    owner = owner / (np.linalg.norm(owner) + 1e-8)
    upsert_user(user_id, owner.tolist(), len(files),
                "logmel80_25ms_10ms_cmvn_v1",
                "sv_tempcnn_bilstm_attn_arcface_d256_v1")
    return JSONResponse({"status": "registered", "user_id": user_id})


# --------------------------
# LOGIN / VERIFY USER
# --------------------------
@app.post("/login")
async def login(user_id: str = Form(None), file: UploadFile = File(...)):
    wav_bytes = await file.read()
    emb = embed_from_wav_bytes(wav_bytes)

    # Tuned safe thresholds
    open_t = 0.90
    close_t = 0.85

    # USER VERIFICATION
    if user_id:
        tmpl = get_user_embedding(user_id)
        if tmpl is None:
            raise HTTPException(status_code=404, detail="User not found")
        tmpl = np.array(tmpl, dtype=np.float32)

        cosine = float(np.dot(emb, tmpl) / (np.linalg.norm(emb) * np.linalg.norm(tmpl) + 1e-8))
        euclidean = float(np.linalg.norm(emb - tmpl))

        # Combine both checks
        accepted = (cosine >= open_t) and (euclidean <= 0.5)

        try:
            log_login(user_id, cosine, accepted)
        except Exception:
            pass

        return JSONResponse({
            "user_id": user_id,
            "cosine_similarity": round(cosine, 4),
            "euclidean_distance": round(euclidean, 4),
            "accepted": accepted,
            "thresholds": {"cosine": open_t, "distance": 0.5}
        })

    # USER IDENTIFICATION (open-set)
    users = get_all_users()
    if not users:
        raise HTTPException(status_code=404, detail="No enrolled users found")

    best_user = None
    best_cosine = -1.0
    best_distance = float('inf')

    for uid, tmpl_list in users:
        tmpl = np.array(tmpl_list, dtype=np.float32)
        cos = float(np.dot(emb, tmpl) / (np.linalg.norm(emb) * np.linalg.norm(tmpl) + 1e-8))
        dist = float(np.linalg.norm(emb - tmpl))
        if cos > best_cosine and dist < best_distance:
            best_cosine = cos
            best_distance = dist
            best_user = uid

    accepted = (best_cosine >= open_t) and (best_distance <= 0.5)
    try:
        log_login(best_user, best_cosine, accepted)
    except Exception:
        pass

    return JSONResponse({
        "user_id": best_user,
        "cosine_similarity": round(best_cosine, 4),
        "euclidean_distance": round(best_distance, 4),
        "accepted": accepted,
        "thresholds": {"cosine": open_t, "distance": 0.5}
    })


@app.get("/user/{user_id}")
async def get_user(user_id: str):
    tmpl = get_user_embedding(user_id)
    if tmpl is None:
        raise HTTPException(status_code=404, detail="User not found")
    return JSONResponse({"user_id": user_id, "has_template": True, "dimension": len(tmpl)})