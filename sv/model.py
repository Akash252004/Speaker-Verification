import tensorflow as tf
from tensorflow import keras
from .layers.arcface import ArcFace
from .layers.attention import TemporalAttention


def conv_block(filters: int, kernel: int, strides: int = 1):
    return keras.Sequential([
        keras.layers.Conv1D(filters, kernel, strides=strides, padding="same", use_bias=False),
        keras.layers.BatchNormalization(),
        keras.layers.ReLU(),
    ])


def build_backbone(input_dim: int = 80, embedding_dim: int = 256, lstm_units: int = 256):
    inp = keras.Input(shape=(None, input_dim), name="logmel")  # [B, T, 80]

    x = conv_block(128, 5)(inp)
    x = conv_block(128, 5)(x)
    x = keras.layers.MaxPool1D(pool_size=2, strides=2, padding="same")(x)

    x = conv_block(256, 3)(x)
    x = conv_block(256, 3)(x)
    x = keras.layers.MaxPool1D(pool_size=2, strides=2, padding="same")(x)

    x = conv_block(256, 3)(x)

    x = keras.layers.Bidirectional(keras.layers.LSTM(lstm_units, return_sequences=True))(x)

    context, attn = TemporalAttention(hidden_dim=128)(x)

    embed = keras.layers.Dense(embedding_dim, activation=None, name="embedding_pre_norm")(context)
    norm_embed = keras.layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=-1), name="embedding")(embed)

    return keras.Model(inp, [norm_embed, attn], name="sv_backbone")


def build_training_model(num_classes: int, input_dim: int = 80, embedding_dim: int = 256, lstm_units: int = 256, margin: float = 0.25, scale: float = 32.0):
    backbone = build_backbone(input_dim=input_dim, embedding_dim=embedding_dim, lstm_units=lstm_units)
    inp = backbone.input
    labels_inp = keras.Input(shape=(), dtype=tf.int32, name="labels")
    norm_embed, _ = backbone(inp)
    logits = ArcFace(num_classes=num_classes, margin=margin, scale=scale)([norm_embed, labels_inp])
    return keras.Model([inp, labels_inp], logits, name="sv_training")


def build_inference_model(input_dim: int = 80, embedding_dim: int = 256, lstm_units: int = 256):
    backbone = build_backbone(input_dim=input_dim, embedding_dim=embedding_dim, lstm_units=lstm_units)
    return backbone


