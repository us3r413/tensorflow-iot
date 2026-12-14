
from networkx import config
import tensorflow as tf
import numpy as np
#modified from https://www.geeksforgeeks.org/deep-learning/transformer-model-from-scratch-using-tensorflow/
#by GPT-6

def positional_encoding(position, d_model):
    angle_rads = np.arange(position)[:, np.newaxis] / np.power(
        10000,
        (2 * (np.arange(d_model)[np.newaxis, :] // 2)) /
        np.float32(d_model)
    )

    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

    return tf.constant(angle_rads[np.newaxis, ...], dtype=tf.float32)

@tf.keras.utils.register_keras_serializable(package="Custom")
class TransformerBlock(tf.keras.layers.Layer):

    def __init__(self, d_model, num_heads, dff, dropout_rate=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff
        self.dropout_rate = dropout_rate
        assert d_model % num_heads == 0

        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout_rate
        )

        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(dff, activation='relu'),
            tf.keras.layers.Dense(d_model)
        ])

        self.layernorm1 = tf.keras.layers.LayerNormalization(
            epsilon=1e-6
        )

        self.layernorm2 = tf.keras.layers.LayerNormalization(
            epsilon=1e-6
        )

        self.dropout1 = tf.keras.layers.Dropout(dropout_rate)
        self.dropout2 = tf.keras.layers.Dropout(dropout_rate)

    def call(self, x, training=False):

        # Multi-Head Self-Attention
        attn_output = self.attention(
            query=x,
            key=x,
            value=x,
            training=training
        )

        attn_output = self.dropout1(
            attn_output,
            training=training
        )

        out1 = self.layernorm1(x + attn_output)

        # Feed Forward Network
        ffn_output = self.ffn(out1)

        ffn_output = self.dropout2(
            ffn_output,
            training=training
        )

        out2 = self.layernorm2(out1 + ffn_output)

        return out2
    def get_config(self):
        config = super().get_config()
        config.update({
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "dff": self.dff,
            "dropout_rate": self.dropout_rate
        })
        return config



@tf.keras.utils.register_keras_serializable(package="Custom")
class TimeSeriesTransformer(tf.keras.Model):

    def __init__(
        self,
        time_step,
        num_features=6,
        num_classes=3,
        num_layers=2,
        d_model=48,
        num_heads=6,
        dff=64,
        dropout_rate=0.1,
        **kwargs
    ):
        super().__init__(**kwargs)

        # Store configuration for serialization
        self.time_step = time_step
        self.num_features = num_features
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff
        self.dropout_rate = dropout_rate

        self.input_projection = tf.keras.layers.Dense(d_model)

        self.pos_encoding = positional_encoding(
            time_step,
            d_model
        )

        self.dropout = tf.keras.layers.Dropout(dropout_rate)

        self.enc_layers = [
            TransformerBlock(
                d_model,
                num_heads,
                dff,
                dropout_rate
            )
            for _ in range(num_layers)
        ]

        self.global_pool = tf.keras.layers.GlobalAveragePooling1D()

        self.classifier = tf.keras.Sequential([
            tf.keras.layers.Dense(8, activation='relu'),
            tf.keras.layers.Dense(num_classes, activation='softmax')
        ])

    def call(self, x, training=False):

        seq_len = tf.shape(x)[1]

        x = self.input_projection(x)

        x = x + self.pos_encoding[:, :seq_len, :]

        x = self.dropout(x, training=training)

        for encoder_layer in self.enc_layers:
            x = encoder_layer(x, training=training)

        x = self.global_pool(x)

        return self.classifier(x)

    def get_config(self):

        config = super().get_config()

        config.update({
            "time_step": self.time_step,
            "num_features": self.num_features,
            "num_classes": self.num_classes,
            "num_layers": self.num_layers,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "dff": self.dff,
            "dropout_rate": self.dropout_rate
        })

        return config
