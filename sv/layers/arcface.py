import tensorflow as tf
from tensorflow import keras


class ArcFace(keras.layers.Layer):
    def __init__(self, num_classes: int, margin: float = 0.25, scale: float = 32.0, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.margin = margin
        self.scale = scale

    def build(self, input_shape):
        embedding_dim = int(input_shape[0][-1])
        self.class_weights = self.add_weight(
            name="class_weights",
            shape=(embedding_dim, self.num_classes),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs, training=False):
        embeddings, labels = inputs  # embeddings: [B, D], labels: [B]
        embeddings = tf.math.l2_normalize(embeddings, axis=-1)
        W = tf.math.l2_normalize(self.class_weights, axis=0)

        logits = tf.matmul(embeddings, W)  # [B, C]

        if training:
            one_hot = tf.one_hot(labels, depth=self.num_classes)
            theta = tf.acos(tf.clip_by_value(logits, -1.0 + 1e-7, 1.0 - 1e-7))
            target_logits = tf.cos(theta + self.margin)
            logits = logits * (1.0 - one_hot) + target_logits * one_hot

        logits = logits * self.scale
        return logits

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "num_classes": self.num_classes,
            "margin": self.margin,
            "scale": self.scale,
        })
        return cfg


