import argparse
import os
import tensorflow as tf
from tensorflow import keras
import soundfile as sf
import numpy as np

from sv.model import build_inference_model


def compute_logmel(wav_path: str, sample_rate: int = 16000, n_mels: int = 80, win_length_ms: int = 25, hop_length_ms: int = 10):
	wave, sr = sf.read(wav_path)
	if wave.ndim > 1:
		wave = np.mean(wave, axis=1)
	if sr != sample_rate:
		raise ValueError(f"Expected {sample_rate} Hz audio, got {sr} Hz. Please resample the input WAV.")
	
	audio = tf.convert_to_tensor(wave, dtype=tf.float32)
	audio = tf.expand_dims(audio, 0)  # [1, T]

	win_len = int(sample_rate * win_length_ms / 1000)
	hop_len = int(sample_rate * hop_length_ms / 1000)
	stfts = tf.signal.stft(audio, frame_length=win_len, frame_step=hop_len, fft_length=512, window_fn=tf.signal.hann_window)
	magnitude_spectrograms = tf.abs(stfts)

	linear_to_mel_weight_matrix = tf.signal.linear_to_mel_weight_matrix(
		n_mels, magnitude_spectrograms.shape[-1], sample_rate, 80.0, 7600.0
	)
	mel_spectrograms = tf.tensordot(magnitude_spectrograms, linear_to_mel_weight_matrix, 1)
	mel_spectrograms.set_shape(magnitude_spectrograms.shape[:-1].concatenate(linear_to_mel_weight_matrix.shape[-1:]))

	log_mel = tf.math.log(tf.maximum(mel_spectrograms, 1e-6))
	# CMVN per utterance
	mean = tf.reduce_mean(log_mel, axis=1, keepdims=True)
	std = tf.math.reduce_std(log_mel, axis=1, keepdims=True) + 1e-5
	norm = (log_mel - mean) / std
	return tf.squeeze(norm, axis=0)  # [T, 80]


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("wav", type=str, help="Path to input WAV at arbitrary sample rate")
	parser.add_argument("--save", type=str, default=None, help="Optional path to save embedding .npy")
	args = parser.parse_args()

	features = compute_logmel(args.wav)
	features = tf.expand_dims(features, 0)  # [1, T, 80]

	model = build_inference_model(input_dim=80, embedding_dim=256, lstm_units=256)
	emb = model.predict(features, verbose=0)[0]
	print("Embedding shape:", emb.shape)
	print(emb[:8], "...")

	if args.save:
		os.makedirs(os.path.dirname(args.save), exist_ok=True) if os.path.dirname(args.save) else None
		np.save(args.save, emb)
		print("Saved:", args.save)


if __name__ == "__main__":
	main()
