import tensorflow as tf
from tensorflow import keras
from .layers.arcface import ArcFace
from .layers.attention import TemporalAttention


def conv_block(filters: int, kernel: int, strides: int = 1, dropout_rate: float = 0.2):
    return keras.Sequential([
        keras.layers.Conv1D(filters, kernel, strides=strides, padding="same", use_bias=False),
        keras.layers.BatchNormalization(),
        keras.layers.ReLU(),
        keras.layers.Dropout(dropout_rate),
    ])


def build_backbone(input_dim: int = 80, embedding_dim: int = 256, lstm_units: int = 256, dropout_rate: float = 0.2):
    inp = keras.Input(shape=(None, input_dim), name="logmel")  # [B, T, 80]

    x = conv_block(128, 5, dropout_rate=dropout_rate)(inp)
    x = conv_block(128, 5, dropout_rate=dropout_rate)(x)
    x = keras.layers.MaxPool1D(pool_size=2, strides=2, padding="same")(x)

    x = conv_block(256, 3, dropout_rate=dropout_rate)(x)
    x = conv_block(256, 3, dropout_rate=dropout_rate)(x)
    x = keras.layers.MaxPool1D(pool_size=2, strides=2, padding="same")(x)

    x = conv_block(256, 3, dropout_rate=dropout_rate)(x)

    # Add dropout before LSTM
    x = keras.layers.Dropout(dropout_rate)(x)
    x = keras.layers.Bidirectional(keras.layers.LSTM(lstm_units, return_sequences=True, dropout=dropout_rate, recurrent_dropout=dropout_rate/2))(x)

    context, attn = TemporalAttention(hidden_dim=128)(x)

    # Add dropout before final dense layer
    context = keras.layers.Dropout(dropout_rate)(context)
    embed = keras.layers.Dense(embedding_dim, activation=None, name="embedding_pre_norm")(context)
    norm_embed = keras.layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=-1), name="embedding")(embed)

    return keras.Model(inp, [norm_embed, attn], name="sv_backbone")


def build_training_model(num_classes: int, input_dim: int = 80, embedding_dim: int = 256, lstm_units: int = 256, margin: float = 0.25, scale: float = 32.0, dropout_rate: float = 0.2):
    backbone = build_backbone(input_dim=input_dim, embedding_dim=embedding_dim, lstm_units=lstm_units, dropout_rate=dropout_rate)
    inp = backbone.input
    labels_inp = keras.Input(shape=(), dtype=tf.int32, name="labels")
    norm_embed, _ = backbone(inp)
    logits = ArcFace(num_classes=num_classes, margin=margin, scale=scale)([norm_embed, labels_inp])
    return keras.Model([inp, labels_inp], logits, name="sv_training")


def build_inference_model(input_dim: int = 80, embedding_dim: int = 256, lstm_units: int = 256):
    backbone = build_backbone(input_dim=input_dim, embedding_dim=embedding_dim, lstm_units=lstm_units, dropout_rate=0.0)  # No dropout during inference
    return backbone