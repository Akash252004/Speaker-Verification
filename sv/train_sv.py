import argparse
import csv
import os
import random
from typing import List, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .model_with_dropout import build_training_model, build_backbone


def read_manifest(path: str) -> List[Tuple[str, str]]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append((r["path"], r["speaker_id"]))
    return rows


def make_label_map(rows: List[Tuple[str, str]]):
    speakers = sorted({sid for _, sid in rows})
    sid2idx = {sid: i for i, sid in enumerate(speakers)}
    return sid2idx


def decode_wav_16k(path):
    audio = tf.io.read_file(path)
    audio, sr = tf.audio.decode_wav(audio, desired_channels=1)
    audio = tf.squeeze(audio, axis=-1)  # [T]
    return audio, sr


def random_crop(audio, sr, min_len_s=2.0, max_len_s=4.0):
    # Assume sr == 16000 throughout; otherwise best to resample offline
    min_len = tf.cast(min_len_s * 16000, tf.int32)
    max_len = tf.cast(max_len_s * 16000, tf.int32)
    total = tf.shape(audio)[0]
    seg_len = tf.minimum(max_len, total)
    seg_len = tf.maximum(seg_len, min_len)
    start_max = tf.maximum(total - seg_len, 0)
    start = tf.cond(start_max > 0, lambda: tf.random.uniform([], 0, start_max + 1, dtype=tf.int32), lambda: tf.constant(0, tf.int32))
    seg = audio[start : start + seg_len]
    return seg


def logmel(features, sample_rate=16000, n_mels=80, win_ms=25, hop_ms=10):
    frame_length = int(sample_rate * win_ms / 1000)
    frame_step = int(sample_rate * hop_ms / 1000)
    stft = tf.signal.stft(features, frame_length=frame_length, frame_step=frame_step, fft_length=512, window_fn=tf.signal.hann_window)
    mag = tf.abs(stft)
    mel_w = tf.signal.linear_to_mel_weight_matrix(num_mel_bins=n_mels, num_spectrogram_bins=mag.shape[-1], sample_rate=sample_rate, lower_edge_hertz=80.0, upper_edge_hertz=7600.0)
    mel = tf.tensordot(mag, mel_w, axes=1)
    mel.set_shape(mag.shape[:-1].concatenate(mel_w.shape[-1:]))
    logm = tf.math.log(tf.maximum(mel, 1e-6))
    # CMVN per utterance
    mean = tf.reduce_mean(logm, axis=0, keepdims=True)
    std = tf.math.reduce_std(logm, axis=0, keepdims=True) + 1e-5
    norm = (logm - mean) / std
    return norm


def ds_from_manifest(rows: List[Tuple[str, str]], sid2idx: dict, batch_size: int, shuffle: bool):
    paths = [r[0] for r in rows]
    labels = [sid2idx[r[1]] for r in rows]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def _map(path, label):
        audio, sr = decode_wav_16k(path)
        seg = random_crop(audio, sr)
        feat = logmel(seg)
        # The training model expects two inputs: the logmel features and the labels
        # passed as an input to the ArcFace layer. Keras' Model here consumes
        # both as model inputs, so we return ((features, labels), labels) where
        # the outer label is used as the target for loss as well.
        return (feat, label), label

    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths))
    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    # Now each element is (([T,80], []), []) -> ((feat, label), label)
    ds = ds.padded_batch(
        batch_size,
        padded_shapes=((tf.TensorShape([None, 80]), tf.TensorShape([])), tf.TensorShape([])),
    )
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def compute_eer(embeddings: np.ndarray, labels: np.ndarray) -> float:
    # Build all pairs subsampled for speed
    n = len(embeddings)
    idx = list(range(n))
    random.shuffle(idx)
    idx = idx[: min(n, 2000)]
    scores = []
    targets = []
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            ei, ej = embeddings[idx[i]], embeddings[idx[j]]
            s = cosine_similarity(ei, ej)
            scores.append(s)
            targets.append(1 if labels[idx[i]] == labels[idx[j]] else 0)
    scores = np.array(scores)
    targets = np.array(targets)
    # Sweep threshold
    if len(scores) == 0:
        return 1.0
    ths = np.linspace(-1, 1, 400)
    fars = []
    frrs = []
    for t in ths:
        preds = (scores >= t).astype(np.int32)
        fa = np.mean((preds == 1) & (targets == 0))
        fr = np.mean((preds == 0) & (targets == 1))
        fars.append(fa)
        frrs.append(fr)
    fars = np.array(fars)
    frrs = np.array(frrs)
    idx_eer = np.argmin(np.abs(fars - frrs))
    return float((fars[idx_eer] + frrs[idx_eer]) / 2.0)


class DevEERCallback(keras.callbacks.Callback):
    def __init__(self, val_rows, sid2idx, batch_size, embedding_dim=256):
        super().__init__()
        self.val_rows = val_rows
        self.sid2idx = sid2idx
        self.batch_size = batch_size
        self.backbone = build_backbone(input_dim=80, embedding_dim=embedding_dim)

    def on_epoch_end(self, epoch, logs=None):
        # Copy backbone weights from training model
        train_backbone = None
        for l in self.model.layers:
            if isinstance(l, keras.Model) and l.name == "sv_backbone":
                train_backbone = l
                break
        if train_backbone is None:
            # Locate via sublayers
            for l in self.model.layers:
                if hasattr(l, "layers"):
                    for sl in l.layers:
                        if isinstance(sl, keras.Model) and sl.name == "sv_backbone":
                            train_backbone = sl
                            break
        if train_backbone is None:
            print("[warn] backbone not found for EER eval")
            return
        self.backbone.set_weights(train_backbone.get_weights())

        # Build a small val set of features
        feats = []
        labels = []
        for p, sid in self.val_rows:
            audio, sr = decode_wav_16k(p)
            seg = random_crop(audio, sr)
            feat = logmel(seg)
            feats.append(feat.numpy())
            labels.append(self.sid2idx[sid])
            if len(feats) >= 256:
                break
        # Pad and run backbone
        max_t = max(f.shape[0] for f in feats)
        batch = np.stack([np.pad(f, ((0, max_t - f.shape[0]), (0, 0))) for f in feats], axis=0)
        emb, _att = self.backbone.predict(batch, verbose=0)
        emb = np.array(emb)
        eer = compute_eer(emb, np.array(labels))
        logs = logs or {}
        logs["val_eer"] = eer
        print(f"\n[dev] EER: {eer:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_manifest", type=str, required=True)
    parser.add_argument("--val_manifest", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)  # Reduced batch size for better stability
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--margin", type=float, default=0.25)
    parser.add_argument("--scale", type=float, default=32.0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--dropout_rate", type=float, default=0.1)
    parser.add_argument("--out", type=str, default="checkpoints/sv_best.h5")
    args = parser.parse_args()

    train_rows = read_manifest(args.train_manifest)
    val_rows = read_manifest(args.val_manifest)

    sid2idx = make_label_map(train_rows)
    num_classes = len(sid2idx)

    train_ds = ds_from_manifest(train_rows, sid2idx, args.batch_size, shuffle=True)
    val_ds = ds_from_manifest(val_rows, sid2idx, args.batch_size, shuffle=False)

    model = build_training_model(
        num_classes=num_classes,
        input_dim=80,
        embedding_dim=args.embedding_dim,
        lstm_units=256,
        margin=args.margin,
        scale=args.scale,
        dropout_rate=args.dropout_rate,
    )

    # Use Adam with warmup and cosine decay learning rate
    initial_learning_rate = args.lr
    warmup_epochs = 5
    warmup_steps = len(train_rows) // args.batch_size * warmup_epochs
    decay_steps = len(train_rows) // args.batch_size * (args.epochs - warmup_epochs)
    
    lr_schedule = keras.optimizers.schedules.CosineDecayRestarts(
        initial_learning_rate,
        first_decay_steps=warmup_steps,
        t_mul=2.0,
        m_mul=0.9,
        alpha=0.1
    )
    
    optimizer = keras.optimizers.Adam(
        learning_rate=lr_schedule,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-7,
        clipnorm=1.0  # Add gradient clipping
    )
    
    loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="acc"),
            keras.metrics.SparseCategoricalCrossentropy(name="cross_entropy", from_logits=True)
        ]
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True) if os.path.dirname(args.out) else None
    # Callbacks
    ckpt = keras.callbacks.ModelCheckpoint(
        args.out, 
        monitor="val_eer", 
        mode="min", 
        save_best_only=True, 
        save_weights_only=False, 
        verbose=1
    )
    dev_eer = DevEERCallback(
        val_rows, 
        sid2idx, 
        args.batch_size, 
        embedding_dim=args.embedding_dim
    )
    early = keras.callbacks.EarlyStopping(
        monitor="val_eer",
        mode="min",
        patience=10,  # Increased patience
        restore_best_weights=True,
        verbose=1
    )
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_eer',
        factor=0.7,  # Less aggressive reduction
        patience=3,   # Reduced patience
        min_lr=1e-6,
        verbose=1,
        mode='min'
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=[dev_eer, ckpt, early, reduce_lr],
    )


if __name__ == "__main__":
    main()


