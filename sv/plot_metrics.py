import argparse
import csv
import json
import os
from pathlib import Path
from typing import List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import confusion_matrix, roc_curve

from sv.model import build_inference_model
from sv.layers.attention import TemporalAttention
from sv.layers.arcface import ArcFace

DEFAULT_SAMPLE_RATE = 16000


def read_manifest(path: str) -> List[Tuple[str, str]]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append((r["path"], r["speaker_id"]))
    return rows


def load_wav_16k(path: str) -> tf.Tensor:
    audio = tf.io.read_file(path)
    wave, sr = tf.audio.decode_wav(audio, desired_channels=1)
    wave = tf.squeeze(wave, axis=-1)
    if sr != DEFAULT_SAMPLE_RATE:
        wave = tfio_audio_resample(wave, sr)
    return wave


def tfio_audio_resample(wave: tf.Tensor, sr: tf.Tensor) -> tf.Tensor:
    sr = tf.cast(sr, tf.float32)
    ratio = sr / DEFAULT_SAMPLE_RATE
    length = tf.cast(tf.math.round(tf.shape(wave)[0] / ratio), tf.int32)
    wave = tf.signal.resample(wave, length)
    return wave


def logmel_features(wave: tf.Tensor) -> tf.Tensor:
    frame_length = int(DEFAULT_SAMPLE_RATE * 0.025)
    frame_step = int(DEFAULT_SAMPLE_RATE * 0.010)
    stft = tf.signal.stft(
        wave,
        frame_length=frame_length,
        frame_step=frame_step,
        fft_length=512,
        window_fn=tf.signal.hann_window,
    )
    mag = tf.abs(stft)
    mel_w = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=80,
        num_spectrogram_bins=mag.shape[-1],
        sample_rate=DEFAULT_SAMPLE_RATE,
        lower_edge_hertz=80.0,
        upper_edge_hertz=7600.0,
    )
    mel = tf.tensordot(mag, mel_w, axes=1)
    mel = tf.math.log(tf.maximum(mel, 1e-6))
    mean = tf.reduce_mean(mel, axis=0, keepdims=True)
    std = tf.math.reduce_std(mel, axis=0, keepdims=True) + 1e-5
    return (mel - mean) / std


def pad_batch(features: List[np.ndarray]) -> np.ndarray:
    max_len = max(feat.shape[0] for feat in features)
    return np.stack(
        [
            np.pad(feat, ((0, max_len - feat.shape[0]), (0, 0)), mode="constant")
            for feat in features
        ],
        axis=0,
    )


def load_backbone_from_checkpoint(model_path: str, input_dim: int = 80, embedding_dim: int = 256, lstm_units: int = 256):
    backbone = build_inference_model(input_dim=input_dim, embedding_dim=embedding_dim, lstm_units=lstm_units)
    try:
        full = keras.models.load_model(
            model_path,
            custom_objects={"TemporalAttention": TemporalAttention, "ArcFace": ArcFace},
        )
        target = None
        if isinstance(full, keras.Model) and full.name == "sv_backbone":
            target = full
        else:
            for layer in full.layers:
                if isinstance(layer, keras.Model) and layer.name == "sv_backbone":
                    target = layer
                    break
        if target is not None:
            backbone.set_weights(target.get_weights())
        else:
            if isinstance(full, keras.Model) and full.output_shape[-1] == embedding_dim:
                backbone = full
            else:
                backbone.load_weights(model_path)
    except Exception:
        backbone.load_weights(model_path)
    return backbone


def load_embeddings(manifest: str, model_path: str, batch: int = 16):
    rows = read_manifest(manifest)
    speakers = sorted({sid for _, sid in rows})
    sid2idx = {sid: i for i, sid in enumerate(speakers)}

    backbone = load_backbone_from_checkpoint(model_path)

    feats = []
    labels = []
    embeddings = []

    for wav_path, sid in rows:
        if not os.path.exists(wav_path):
            print(f"[warn] Missing file: {wav_path}")
            continue
        wave = load_wav_16k(wav_path)
        feat = logmel_features(wave).numpy()
        feats.append(feat)
        labels.append(sid2idx[sid])
        if len(feats) >= batch:
            inputs = pad_batch(feats)
            emb, _ = backbone.predict(inputs, verbose=0)
            embeddings.append(emb)
            feats = []

    if feats:
        inputs = pad_batch(feats)
        emb, _ = backbone.predict(inputs, verbose=0)
        embeddings.append(emb)

    if not embeddings:
        raise RuntimeError("No audio files found for embeddings. Check manifest paths.")

    embeddings = np.vstack(embeddings)
    labels = np.array(labels[: len(embeddings)])
    return embeddings, labels, speakers


def plot_history(history_path: Optional[str], out_dir: Path):
    if not history_path:
        print("[history] Skipping accuracy/loss plots (no history file provided).")
        return

    if not os.path.exists(history_path):
        print(f"[history] File not found: {history_path}")
        return

    try:
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)
    except json.JSONDecodeError:
        history = np.load(history_path, allow_pickle=True).item()

    acc = history.get("accuracy") or history.get("acc")
    val_acc = history.get("val_accuracy") or history.get("val_acc")
    loss = history.get("loss")
    val_loss = history.get("val_loss")

    epochs = range(1, len(acc) + 1) if acc is not None else None

    if acc is not None and val_acc is not None:
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, acc, label="Train Accuracy")
        plt.plot(epochs, val_acc, label="Val Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Training vs Validation Accuracy")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "accuracy_curve.png")
        plt.close()

    if loss is not None and val_loss is not None:
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, loss, label="Train Loss")
        plt.plot(epochs, val_loss, label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training vs Validation Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "loss_curve.png")
        plt.close()


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def plot_roc_det(embeddings: np.ndarray, labels: np.ndarray, out_dir: Path):
    scores = []
    targets = []
    n = len(embeddings)
    for i in range(n):
        for j in range(i + 1, n):
            score = cosine_similarity(embeddings[i], embeddings[j])
            scores.append(score)
            targets.append(1 if labels[i] == labels[j] else 0)

    scores = np.array(scores)
    targets = np.array(targets)

    fpr, tpr, thresholds = roc_curve(targets, scores)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2.0

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"ROC (AUC={np.trapz(tpr, fpr):.3f})")
    plt.scatter(fpr[eer_idx], tpr[eer_idx], color="red", label=f"EER={eer*100:.2f}%")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve with EER")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "roc_eer_curve.png")
    plt.close()

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, fnr, label="DET Curve")
    plt.scatter(fpr[eer_idx], fnr[eer_idx], color="red", label=f"EER={eer*100:.2f}%")
    plt.xlabel("False Positive Rate")
    plt.ylabel("False Negative Rate")
    plt.title("DET Curve")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "det_curve.png")
    plt.close()

    with open(out_dir / "eer.txt", "w", encoding="utf-8") as f:
        f.write(f"EER: {eer*100:.2f}%\nThreshold: {thresholds[eer_idx]:.4f}\n")


def plot_confusion(embeddings: np.ndarray, labels: np.ndarray, speaker_names: List[str], out_dir: Path):
    centroids = []
    for sid in np.unique(labels):
        centroids.append(embeddings[labels == sid].mean(axis=0))
    centroids = np.stack(centroids)

    preds = []
    for emb in embeddings:
        sims = centroids @ emb / (np.linalg.norm(centroids, axis=1) * np.linalg.norm(emb) + 1e-8)
        preds.append(np.argmax(sims))
    preds = np.array(preds)

    cm = confusion_matrix(labels, preds, normalize="true")
    plt.figure(figsize=(10, 9))
    im = plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(speaker_names))
    plt.xticks(tick_marks, speaker_names, rotation=90)
    plt.yticks(tick_marks, speaker_names)
    plt.xlabel("Predicted Speaker")
    plt.ylabel("Actual Speaker")
    plt.title("Confusion Matrix (Nearest-Centroid Identification)")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Generate evaluation plots for speaker verification.")
    parser.add_argument("--checkpoint", default="checkpoints/sv_data2_best.h5")
    parser.add_argument("--manifest", default="manifests/val_manifest.csv")
    parser.add_argument("--history", default=None, help="Path to history JSON/NPZ (optional).")
    parser.add_argument("--output", default="reports/plots")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_history(args.history, out_dir)
    embeddings, labels, speakers = load_embeddings(args.manifest, args.checkpoint, batch=args.batch_size)
    plot_roc_det(embeddings, labels, out_dir)
    plot_confusion(embeddings, labels, speakers, out_dir)
    print(f"Saved plots to {out_dir}")


if __name__ == "__main__":
    main()

