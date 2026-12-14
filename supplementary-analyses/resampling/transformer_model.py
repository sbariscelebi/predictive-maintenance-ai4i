"""Define the Transformer, training callbacks, and hyperparameter grid.

The model uses sinusoidal positional encoding, two attention heads, dropout,
layer normalization, temporal average pooling, and a softmax classifier.
Training uses Adam and class-weighted categorical cross-entropy. The grid is
ranked by validation macro-F1. GlobalAveragePooling1D expresses temporal averaging
as a Keras layer, and steps_per_execution controls how many batches run per graph call."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score

layers = tf.keras.layers
NUM_CLASSES = 6
NUM_EPOCHS = 50
STEPS_PER_EXECUTION = 16
PARAM_GRID = {
    "units": [32, 64, 128],
    "dropout_rate": [0.2, 0.3, 0.4],
    "learning_rate": [1e-3, 5e-4],
    "batch_size": [32, 64],
}


def configure_runtime(threads=1):
    """Configure TensorFlow threading and determinism before running any operations."""
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()


def set_seed(seed):
    """Set the Python, NumPy, and TensorFlow random seeds."""
    tf.keras.utils.set_random_seed(int(seed))


class PositionalEncoding(layers.Layer):
    """Apply fixed sinusoidal positional encoding with one dimension per input feature."""

    def __init__(self, window_size, d_model, **kwargs):
        super().__init__(**kwargs)
        self.window_size = window_size
        self.d_model = d_model
        self.pos_encoding = self.positional_encoding(window_size, d_model)

    @staticmethod
    def positional_encoding(window_size, d_model):
        position = np.arange(window_size)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
        pe = np.zeros((window_size, d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        return pe.astype("float32")

    def call(self, x):
        return x + tf.constant(self.pos_encoding)[:tf.shape(x)[1], :]

    def get_config(self):
        config = super().get_config()
        config.update({"window_size": self.window_size, "d_model": self.d_model})
        return config


def weighted_cce(alpha):
    """Weight each categorical cross-entropy term by the true class's alpha."""
    alpha_tensor = tf.constant(alpha, dtype=tf.float32)

    def loss(y_true, y_pred):
        weights = tf.gather(alpha_tensor, tf.argmax(y_true, axis=-1))
        return tf.reduce_mean(tf.keras.losses.categorical_crossentropy(y_true, y_pred) * weights)

    return loss


def create_transformer_model(window_size, n_features, num_classes, alpha, units=32, dropout_rate=0.3,
                             learning_rate=0.001, num_heads=2):
    """Build the notebook model with explicitly supplied class weights."""
    inputs = layers.Input(shape=(window_size, n_features))
    x = PositionalEncoding(window_size, n_features)(inputs)
    x = layers.MultiHeadAttention(num_heads=num_heads, key_dim=units // num_heads)(x, x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(units=num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss=weighted_cce(alpha),
                  metrics=["accuracy"], jit_compile=False, steps_per_execution=STEPS_PER_EXECUTION)
    return model


def make_callbacks():
    """Return the notebook's early-stopping and learning-rate callbacks."""
    early = tf.keras.callbacks.EarlyStopping(monitor="val_loss", min_delta=0.001, patience=10, mode="min",
                                             restore_best_weights=True, verbose=0)
    reduce = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=0.00001,
                                                  verbose=0)
    return [early, reduce]


def build_model(data, params):
    """Build the model from the input shape and parameters."""
    return create_transformer_model(data["X_train"].shape[1], data["X_train"].shape[2], NUM_CLASSES, data["alpha"],
                                    units=params["units"], dropout_rate=params["dropout_rate"],
                                    learning_rate=params["learning_rate"], num_heads=2)


def train_one(data, params, seed):
    """Train one configuration and return the model and training metadata."""
    tf.keras.backend.clear_session()
    set_seed(seed)
    model = build_model(data, params)
    y_train = tf.keras.utils.to_categorical(data["y_train"], num_classes=NUM_CLASSES)
    y_val = tf.keras.utils.to_categorical(data["y_val"], num_classes=NUM_CLASSES)
    start = time.perf_counter()
    history = model.fit(data["X_train"], y_train, epochs=NUM_EPOCHS, batch_size=params["batch_size"],
                        validation_data=(data["X_val"], y_val), callbacks=make_callbacks(), verbose=0)
    train_seconds = time.perf_counter() - start
    val_pred = np.argmax(model.predict(data["X_val"], verbose=0), axis=1)
    info = {"epochs_run": len(history.history["val_loss"]),
            "val_macro_f1": float(f1_score(data["y_val"], val_pred, average="macro")),
            "train_seconds": float(train_seconds), "parameters": int(model.count_params())}
    return model, info


def grid_search(data, seed, grid=None):
    """Search the grid and return the best model, its parameters, and every evaluation."""
    grid = grid or PARAM_GRID
    best_score, best_params, best_model, results = 0.0, None, None, []
    for units in grid["units"]:
        for dropout_rate in grid["dropout_rate"]:
            for learning_rate in grid["learning_rate"]:
                for batch_size in grid["batch_size"]:
                    params = {"units": units, "dropout_rate": dropout_rate, "learning_rate": learning_rate,
                              "batch_size": batch_size}
                    model, info = train_one(data, params, seed)
                    results.append({**params, **info})
                    if info["val_macro_f1"] > best_score:
                        best_score, best_params, best_model = info["val_macro_f1"], params, model
    return best_model, best_params, results


def predict_test(model, X_test):
    """Return test probabilities from model.predict and the elapsed time."""
    start = time.perf_counter()
    proba = model.predict(X_test, verbose=0)
    return proba, time.perf_counter() - start
