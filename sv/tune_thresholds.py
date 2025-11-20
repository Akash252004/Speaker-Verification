import argparse
import csv
import numpy as np
import tensorflow as tf
from tensorflow import keras
from .model import build_backbone

# ----------------------------
# Helper functions
# ----------------------------
def read_manifest(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append((r["path"], r["speaker_id"]))
    return rows


def decode_wav_16k(path):
    audio = tf.io.read_file(path)
    audio, sr = tf.audio.decode_wav(audio, desired_channels=1)
    audio = tf.squeeze(audio, axis=-1)
    return audio, sr


def random_crop(audio, sr, seconds=3.0):
    L = int(16000 * seconds)
    total = tf.shape(audio)[0]
    start_max = tf.maximum(total - L, 0)
    start = tf.cond(start_max > 0,
                    lambda: tf.random.uniform([], 0, start_max + 1, dtype=tf.int32),
                    lambda: tf.constant(0, tf.int32))
    seg = audio[start: start + L]
    seg = tf.pad(seg, [[0, tf.maximum(0, L - tf.shape(seg)[0])]])
    return seg


def logmel(features, sample_rate=16000, n_mels=80, win_ms=25, hop_ms=10):
    frame_length = int(sample_rate * win_ms / 1000)
    frame_step = int(sample_rate * hop_ms / 1000)
    stft = tf.signal.stft(features, frame_length=frame_length, frame_step=frame_step,
                          fft_length=512, window_fn=tf.signal.hann_window)
    mag = tf.abs(stft)
    mel_w = tf.signal.linear_to_mel_weight_matrix(num_mel_bins=n_mels,
                                                  num_spectrogram_bins=mag.shape[-1],
                                                  sample_rate=sample_rate,
                                                  lower_edge_hertz=80.0,
                                                  upper_edge_hertz=7600.0)
    mel = tf.tensordot(mag, mel_w, axes=1)
    logm = tf.math.log(tf.maximum(mel, 1e-6))
    mean = tf.reduce_mean(logm, axis=0, keepdims=True)
    std = tf.math.reduce_std(logm, axis=0, keepdims=True) + 1e-5
    norm = (logm - mean) / std
    return norm


# ----------------------------
# Scoring metrics
# ----------------------------
def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def euclidean(a, b):
    return float(np.linalg.norm(a - b))


def build_pairs(embs, labels, max_pairs=5000):
    n = len(embs)
    cos_scores, dist_scores, targets = [], [], []
    cnt = 0
    for i in range(n):
        for j in range(i + 1, n):
            cos_val = cosine(embs[i], embs[j])
            dist_val = euclidean(embs[i], embs[j])
            cos_scores.append(cos_val)
            dist_scores.append(dist_val)
            targets.append(1 if labels[i] == labels[j] else 0)
            cnt += 1
            if cnt >= max_pairs:
                break
    return np.array(cos_scores), np.array(dist_scores), np.array(targets)


# ----------------------------
# Threshold tuning
# ----------------------------
def compute_thresholds(cos_scores, dist_scores, targets):
    # Separate genuine and impostor scores
    genuine_cos = cos_scores[targets == 1]
    impostor_cos = cos_scores[targets == 0]
    genuine_dist = dist_scores[targets == 1]
    impostor_dist = dist_scores[targets == 0]

    # Safe bounds
    open_t = np.clip(np.mean(genuine_cos) - 0.5 * np.std(impostor_cos), 0.7, 0.95)
    close_t = np.clip(open_t - 0.05, 0.5, 0.9)

    dist_t = np.clip(np.mean(genuine_dist) + 0.5 * np.std(impostor_dist), 0.4, 0.7)

    eer = np.mean(impostor_cos > open_t)  # Approximate EER

    return open_t, close_t, dist_t, eer


# ----------------------------
# Main execution
# ----------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--embedding_dim", type=int, default=256)
    p.add_argument("--out", type=str, default="tuning_results.txt")
    args = p.parse_args()

    rows = read_manifest(args.manifest)
    backbone = build_backbone(input_dim=80, embedding_dim=args.embedding_dim)
    embs, labels = [], []

    for path, sid in rows:
        audio, sr = decode_wav_16k(path)
        seg = random_crop(audio, sr, seconds=3.0)
        feat = logmel(seg)
        feat = tf.expand_dims(feat, 0)
        emb, _ = backbone.predict(feat, verbose=0)
        embs.append(emb[0])
        labels.append(sid)

    embs = np.array(embs)
    cos_scores, dist_scores, targets = build_pairs(embs, labels)
    open_t, close_t, dist_t, eer = compute_thresholds(cos_scores, dist_scores, targets)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(f"EER: {eer:.4f}\n")
        f.write(f"Suggested OPEN_THRESH: {open_t:.2f}\n")
        f.write(f"Suggested CLOSE_THRESH: {close_t:.2f}\n")
        f.write(f"Suggested DISTANCE_THRESH: {dist_t:.2f}\n")

    print(f"EER: {eer:.4f}")
    print(f"OPEN_THRESH: {open_t:.2f}, CLOSE_THRESH: {close_t:.2f}, DIST_THRESH: {dist_t:.2f}")


if __name__ == "__main__":
    main()
