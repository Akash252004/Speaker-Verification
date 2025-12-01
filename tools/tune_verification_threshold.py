"""
Threshold Tuning for Speaker Verification

This script calculates optimal verification thresholds using validation data
to minimize Equal Error Rate (EER). It generates:
- Production threshold values (cosine similarity, Euclidean distance)
- ROC curve
- DET curve
- Score distribution histograms

Usage:
    python tools/tune_verification_threshold.py \
        --val_manifest manifests/val_manifest.csv \
        --checkpoint checkpoints/sv_data2_best.h5 \
        --output checkpoints/production_thresholds.json
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tqdm import tqdm

# Import model components
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from sv.model import build_inference_model
from sv.layers.attention import TemporalAttention
from sv.layers.arcface import ArcFace


def read_manifest(path: str) -> List[Tuple[str, str]]:
    """Read manifest CSV and return list of (wav_path, speaker_id) tuples."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append((r["path"], r["speaker_id"]))
    return rows


def decode_wav_16k(path):
    """Load and decode WAV file to 16kHz mono."""
    audio = tf.io.read_file(path)
    audio, sr = tf.audio.decode_wav(audio, desired_channels=1)
    audio = tf.squeeze(audio, axis=-1)
    return audio, sr


def compute_logmel(audio, sample_rate=16000, n_mels=80, win_ms=25, hop_ms=10):
    """Compute log-mel spectrogram features."""
    frame_length = int(sample_rate * win_ms / 1000)
    frame_step = int(sample_rate * hop_ms / 1000)
    
    stft = tf.signal.stft(
        audio, 
        frame_length=frame_length, 
        frame_step=frame_step, 
        fft_length=512, 
        window_fn=tf.signal.hann_window
    )
    mag = tf.abs(stft)
    
    mel_w = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=n_mels,
        num_spectrogram_bins=mag.shape[-1],
        sample_rate=sample_rate,
        lower_edge_hertz=80.0,
        upper_edge_hertz=7600.0
    )
    
    mel = tf.tensordot(mag, mel_w, axes=1)
    logm = tf.math.log(tf.maximum(mel, 1e-6))
    
    # CMVN normalization
    mean = tf.reduce_mean(logm, axis=0, keepdims=True)
    std = tf.math.reduce_std(logm, axis=0, keepdims=True) + 1e-5
    norm = (logm - mean) / std
    
    return norm


def extract_embeddings(model, wav_paths: List[str], batch_size: int = 32):
    """Extract L2-normalized embeddings for a list of WAV files."""
    embeddings = []
    
    for i in tqdm(range(0, len(wav_paths), batch_size), desc="Extracting embeddings"):
        batch_paths = wav_paths[i:i+batch_size]
        feats = []
        
        for path in batch_paths:
            try:
                audio, sr = decode_wav_16k(path)
                # Use first 4 seconds for consistency
                max_len = 16000 * 4
                if audio.shape[0] > max_len:
                    audio = audio[:max_len]
                    
                feat = compute_logmel(audio)
                feats.append(feat.numpy())
            except Exception as e:
                print(f"Warning: Failed to process {path}: {e}")
                feats.append(np.zeros((100, 80), dtype=np.float32))
        
        # Pad to same length
        max_t = max(f.shape[0] for f in feats)
        batch = np.stack([np.pad(f, ((0, max_t - f.shape[0]), (0, 0))) for f in feats], axis=0)
        
        # Extract embeddings
        emb, _ = model.predict(batch, verbose=0)
        
        # L2 normalize
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        
        embeddings.append(emb)
    
    return np.vstack(embeddings)


def compute_similarity_scores(embeddings: np.ndarray, labels: np.ndarray, max_pairs: int = 50000):
    """
    Compute cosine similarity and Euclidean distance for genuine and impostor pairs.
    
    Returns:
        genuine_cosine, genuine_euclidean, impostor_cosine, impostor_euclidean
    """
    n = len(embeddings)
    
    # Generate all possible pairs
    genuine_cosine = []
    genuine_euclidean = []
    impostor_cosine = []
    impostor_euclidean = []
    
    # Sample pairs to avoid memory issues
    indices = list(range(n))
    random.shuffle(indices)
    
    pair_count = 0
    for i in tqdm(range(len(indices)), desc="Computing similarity scores"):
        if pair_count >= max_pairs:
            break
            
        for j in range(i + 1, len(indices)):
            if pair_count >= max_pairs:
                break
                
            idx_i = indices[i]
            idx_j = indices[j]
            
            emb_i = embeddings[idx_i]
            emb_j = embeddings[idx_j]
            
            # Cosine similarity
            cosine = float(np.dot(emb_i, emb_j))
            
            # Euclidean distance
            euclidean = float(np.linalg.norm(emb_i - emb_j))
            
            if labels[idx_i] == labels[idx_j]:
                # Genuine pair (same speaker)
                genuine_cosine.append(cosine)
                genuine_euclidean.append(euclidean)
            else:
                # Impostor pair (different speakers)
                impostor_cosine.append(cosine)
                impostor_euclidean.append(euclidean)
            
            pair_count += 1
    
    return (
        np.array(genuine_cosine),
        np.array(genuine_euclidean),
        np.array(impostor_cosine),
        np.array(impostor_euclidean)
    )


def compute_eer_and_threshold(genuine_scores, impostor_scores, mode='cosine'):
    """
    Compute Equal Error Rate and optimal threshold.
    
    Args:
        genuine_scores: Scores for genuine pairs
        impostor_scores: Scores for impostor pairs
        mode: 'cosine' (higher is better) or 'distance' (lower is better)
    
    Returns:
        eer, threshold, far_curve, frr_curve, thresholds
    """
    all_scores = np.concatenate([genuine_scores, impostor_scores])
    all_labels = np.concatenate([
        np.ones(len(genuine_scores)),
        np.zeros(len(impostor_scores))
    ])
    
    # Sort by score
    sorted_indices = np.argsort(all_scores)
    sorted_scores = all_scores[sorted_indices]
    sorted_labels = all_labels[sorted_indices]
    
    # Sweep thresholds
    thresholds = np.linspace(all_scores.min(), all_scores.max(), 1000)
    fars = []
    frrs = []
    
    for threshold in thresholds:
        if mode == 'cosine':
            # Higher score = more similar = accept
            predictions = (all_scores >= threshold).astype(int)
        else:  # distance
            # Lower distance = more similar = accept
            predictions = (all_scores <= threshold).astype(int)
        
        # False Accept Rate: impostor accepted
        fa = np.sum((predictions == 1) & (all_labels == 0)) / np.sum(all_labels == 0)
        # False Reject Rate: genuine rejected
        fr = np.sum((predictions == 0) & (all_labels == 1)) / np.sum(all_labels == 1)
        
        fars.append(fa)
        frrs.append(fr)
    
    fars = np.array(fars)
    frrs = np.array(frrs)
    
    # Find EER point (where FAR = FRR)
    eer_idx = np.argmin(np.abs(fars - frrs))
    eer = (fars[eer_idx] + frrs[eer_idx]) / 2.0
    threshold = thresholds[eer_idx]
    
    return eer, threshold, fars, frrs, thresholds


def plot_roc_curve(fars, frrs, eer, output_path):
    """Plot ROC curve (FAR vs FRR)."""
    plt.figure(figsize=(10, 8))
    plt.plot(fars * 100, (1 - frrs) * 100, 'b-', linewidth=2, label='ROC Curve')
    plt.plot([0, 100], [0, 100], 'r--', linewidth=1, label='Random')
    plt.scatter([eer * 100], [(1 - eer) * 100], c='red', s=100, zorder=5, 
                label=f'EER = {eer*100:.2f}%')
    
    plt.xlabel('False Accept Rate (%)', fontsize=12)
    plt.ylabel('True Accept Rate (%)', fontsize=12)
    plt.title('ROC Curve - Speaker Verification', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 100])
    plt.ylim([0, 100])
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved ROC curve to {output_path}")


def plot_det_curve(fars, frrs, eer, output_path):
    """Plot DET curve (FAR vs FRR in logit scale)."""
    from scipy.special import logit
    
    # Avoid log(0) by clipping
    fars_clip = np.clip(fars, 1e-4, 1 - 1e-4)
    frrs_clip = np.clip(frrs, 1e-4, 1 - 1e-4)
    
    plt.figure(figsize=(10, 8))
    plt.plot(logit(fars_clip), logit(frrs_clip), 'b-', linewidth=2, label='DET Curve')
    plt.scatter([logit(eer)], [logit(eer)], c='red', s=100, zorder=5,
                label=f'EER = {eer*100:.2f}%')
    
    plt.xlabel('False Accept Rate (logit scale)', fontsize=12)
    plt.ylabel('False Reject Rate (logit scale)', fontsize=12)
    plt.title('DET Curve - Speaker Verification', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved DET curve to {output_path}")


def plot_score_distributions(genuine_scores, impostor_scores, threshold, mode, output_path):
    """Plot score distributions for genuine and impostor pairs."""
    plt.figure(figsize=(12, 6))
    
    plt.hist(impostor_scores, bins=50, alpha=0.5, label='Impostor Pairs', color='red', density=True)
    plt.hist(genuine_scores, bins=50, alpha=0.5, label='Genuine Pairs', color='green', density=True)
    plt.axvline(threshold, color='blue', linestyle='--', linewidth=2, 
                label=f'Threshold = {threshold:.4f}')
    
    metric_name = 'Cosine Similarity' if mode == 'cosine' else 'Euclidean Distance'
    plt.xlabel(metric_name, fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.title(f'Score Distribution - {metric_name}', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved score distribution to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Tune verification thresholds using EER optimization')
    parser.add_argument('--val_manifest', type=str, required=True, 
                        help='Path to validation manifest CSV')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--output', type=str, default='checkpoints/production_thresholds.json',
                        help='Output path for threshold JSON')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for embedding extraction')
    parser.add_argument('--max_samples', type=int, default=2000,
                        help='Maximum number of validation samples to use')
    parser.add_argument('--max_pairs', type=int, default=50000,
                        help='Maximum number of pairs to compute')
    args = parser.parse_args()
    
    # Create output directories
    os.makedirs('reports', exist_ok=True)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    print("="*80)
    print("SPEAKER VERIFICATION THRESHOLD TUNING")
    print("="*80)
    
    # Load model
    print(f"\n[1/6] Loading model from {args.checkpoint}...")
    model = build_inference_model(input_dim=80, embedding_dim=256, lstm_units=256)
    
    try:
        full = keras.models.load_model(
            args.checkpoint,
            custom_objects={"TemporalAttention": TemporalAttention, "ArcFace": ArcFace}
        )
        # Extract backbone
        if getattr(full, "name", None) == "sv_backbone":
            model = full
        else:
            for layer in full.layers:
                if isinstance(layer, keras.Model) and getattr(layer, "name", None) == "sv_backbone":
                    model.set_weights(layer.get_weights())
                    break
    except:
        model.load_weights(args.checkpoint)
    
    print("Model loaded successfully!")
    
    # Read validation manifest
    print(f"\n[2/6] Reading validation manifest from {args.val_manifest}...")
    val_rows = read_manifest(args.val_manifest)
    print(f"Found {len(val_rows)} validation samples")
    
    # Sample if too many
    if len(val_rows) > args.max_samples:
        random.shuffle(val_rows)
        val_rows = val_rows[:args.max_samples]
        print(f"Sampled {args.max_samples} samples for efficiency")
    
    # Extract embeddings
    print(f"\n[3/6] Extracting embeddings...")
    wav_paths = [r[0] for r in val_rows]
    speaker_ids = [r[1] for r in val_rows]
    
    embeddings = extract_embeddings(model, wav_paths, args.batch_size)
    print(f"Extracted {len(embeddings)} embeddings with shape {embeddings.shape}")
    
    # Compute similarity scores
    print(f"\n[4/6] Computing similarity scores for genuine and impostor pairs...")
    genuine_cosine, genuine_euclidean, impostor_cosine, impostor_euclidean = \
        compute_similarity_scores(embeddings, speaker_ids, args.max_pairs)
    
    print(f"  Genuine pairs: {len(genuine_cosine)}")
    print(f"  Impostor pairs: {len(impostor_cosine)}")
    
    # Compute EER and thresholds for cosine similarity
    print(f"\n[5/6] Computing EER and optimal thresholds...")
    print("\nCosine Similarity:")
    eer_cosine, threshold_cosine, fars_cosine, frrs_cosine, thresholds_cosine = \
        compute_eer_and_threshold(genuine_cosine, impostor_cosine, mode='cosine')
    print(f"  EER: {eer_cosine*100:.4f}%")
    print(f"  Optimal Threshold: {threshold_cosine:.4f}")
    
    # Compute EER and thresholds for Euclidean distance
    print("\nEuclidean Distance:")
    eer_euclidean, threshold_euclidean, fars_euclidean, frrs_euclidean, thresholds_euclidean = \
        compute_eer_and_threshold(genuine_euclidean, impostor_euclidean, mode='distance')
    print(f"  EER: {eer_euclidean*100:.4f}%")
    print(f"  Optimal Threshold: {threshold_euclidean:.4f}")
    
    # Generate plots
    print(f"\n[6/6] Generating visualization plots...")
    plot_roc_curve(fars_cosine, frrs_cosine, eer_cosine, 'reports/threshold_tuning_roc.png')
    plot_det_curve(fars_cosine, frrs_cosine, eer_cosine, 'reports/threshold_tuning_det.png')
    plot_score_distributions(genuine_cosine, impostor_cosine, threshold_cosine, 'cosine',
                             'reports/threshold_tuning_cosine_scores.png')
    plot_score_distributions(genuine_euclidean, impostor_euclidean, threshold_euclidean, 'distance',
                             'reports/threshold_tuning_distance_scores.png')
    
    # Save thresholds to JSON
    output_data = {
        "cosine_threshold": float(threshold_cosine),
        "euclidean_threshold": float(threshold_euclidean),
        "eer_cosine": float(eer_cosine),
        "eer_euclidean": float(eer_euclidean),
        "stats": {
            "genuine_pairs": int(len(genuine_cosine)),
            "impostor_pairs": int(len(impostor_cosine)),
            "genuine_cosine_mean": float(np.mean(genuine_cosine)),
            "genuine_cosine_std": float(np.std(genuine_cosine)),
            "impostor_cosine_mean": float(np.mean(impostor_cosine)),
            "impostor_cosine_std": float(np.std(impostor_cosine)),
            "genuine_euclidean_mean": float(np.mean(genuine_euclidean)),
            "genuine_euclidean_std": float(np.std(genuine_euclidean)),
            "impostor_euclidean_mean": float(np.mean(impostor_euclidean)),
            "impostor_euclidean_std": float(np.std(impostor_euclidean))
        }
    }
    
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n{'='*80}")
    print("RESULTS SUMMARY")
    print(f"{'='*80}")
    print(f"\n✅ Production thresholds saved to: {args.output}")
    print(f"✅ Cosine Similarity Threshold: {threshold_cosine:.4f} (EER: {eer_cosine*100:.4f}%)")
    print(f"✅ Euclidean Distance Threshold: {threshold_euclidean:.4f} (EER: {eer_euclidean*100:.4f}%)")
    print(f"\n📊 Plots saved to reports/ directory")
    print(f"\n{'='*80}")
    print("Next steps:")
    print("1. Review the plots in reports/ directory")
    print("2. Update api/main.py to load these thresholds")
    print("3. Run security tests to validate impostor rejection")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
