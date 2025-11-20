import tensorflow as tf
from tensorflow import keras


class TemporalAttention(keras.layers.Layer):
    def __init__(self, hidden_dim: int = 128, **kwargs):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.dense = keras.layers.Dense(hidden_dim, activation="tanh")
        self.score = keras.layers.Dense(1)

    def call(self, inputs):
        # inputs: [B, T, D]
        h = self.dense(inputs)  # [B, T, H]
        e = self.score(h)  # [B, T, 1]
        a = tf.nn.softmax(e, axis=1)  # [B, T, 1]
        context = tf.reduce_sum(inputs * a, axis=1)  # [B, D]
        return context, tf.squeeze(a, axis=-1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"hidden_dim": self.hidden_dim})
        return cfg


