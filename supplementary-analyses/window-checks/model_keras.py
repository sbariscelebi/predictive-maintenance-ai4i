"""Makale not defterinin Keras modeli ve eğitim düzeni.

Model: create_transformer_model (not defteri). Tek MultiHeadAttention katmanı, 2 kafa, key_dim = units // 2.
  Giriş (5, 10) -> sinüs konum kodlaması (d_model = 10) -> MHA -> Dropout -> LayerNorm -> zaman ortalaması -> Dense(6, softmax).
Eğitim: Adam, ağırlıklı kategorik çapraz entropi (alfa), en çok 50 epoch,
  EarlyStopping(val_loss, min_delta=0.001, patience=10, restore_best_weights), ReduceLROnPlateau(0.5, patience=5, min_lr=1e-5).

Not defterinden tek teknik fark: tf.reduce_mean(x, axis=1) yerine GlobalAveragePooling1D kullanılır.
İkisi aynı işlemdir (zaman ekseninde ortalama). Keras 3'te ham tf işlemi simgesel tensöre uygulanamadığı için değiştirildi.
MacroF1Callback eğitimi etkilemiyordu (yalnız günlüğe yazıyordu), hız için çıkarıldı.

Ek mimari ("two_layer"): makalenin Tablo 1 metnine göre iki katmanlı encoder (Dense(units) giriş projeksiyonu, sinüs kodlama,
2 x [MHA(2 kafa, key_dim=32) + artık bağlantı + LayerNorm + FFN(2 x units) + artık bağlantı + LayerNorm], zaman ortalaması, Dense(6)).
Tablo 1 FFN genişliğini ve artık bağlantıları belirtmez. Bu seçimler tahmindir. Parametre sayısı units=32 için 26.022'dir.
Makaledeki "yaklaşık 0,45 milyon" değeri Tablo 1'deki boyutlardan elde edilemez. Bu mimari yalnız duyarlılık analizi içindir.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score

layers = tf.keras.layers
NUM_CLASSES = 6
MAX_EPOCHS = 50
PAPER_PARAMS = {"units": 32, "dropout_rate": 0.4, "learning_rate": 0.001, "batch_size": 32}
PAPER_GRID = {
    "units": [32, 64, 128],
    "dropout_rate": [0.2, 0.3, 0.4],
    "learning_rate": [1e-3, 5e-4],
    "batch_size": [32, 64],
}


def configure_runtime(threads=1, deterministic=True):
    """İş parçacığı sayısını ve belirleyiciliği ayarlar. TensorFlow işlemi çalışmadan önce çağrılmalıdır."""
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    if deterministic:
        tf.config.experimental.enable_op_determinism()


def set_seed(seed):
    """Python, NumPy ve TensorFlow tohumlarını birlikte ayarlar."""
    tf.keras.utils.set_random_seed(int(seed))


class PositionalEncoding(layers.Layer):
    """Sabit sinüs konum kodlaması. Not defterindeki sınıfla aynıdır (d_model = özellik sayısı)."""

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
    """Ağırlıklı kategorik çapraz entropi. Ağırlık, gerçek sınıfın alfa değeridir."""
    alpha_tensor = tf.constant(alpha, dtype=tf.float32)

    def loss(y_true, y_pred):
        weights = tf.gather(alpha_tensor, tf.argmax(y_true, axis=-1))
        ce = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
        return tf.reduce_mean(ce * weights)

    return loss


def create_transformer_model(window_size, n_features, num_classes, alpha, units=32, dropout_rate=0.3,
                             learning_rate=0.001, num_heads=2):
    """Not defterindeki create_transformer_model."""
    inputs = layers.Input(shape=(window_size, n_features))
    x = PositionalEncoding(window_size, n_features)(inputs)
    x = layers.MultiHeadAttention(num_heads=num_heads, key_dim=units // num_heads)(x, x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(units=num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=weighted_cce(alpha), metrics=["accuracy"], jit_compile=False)
    return model


def create_two_layer_model(window_size, n_features, num_classes, alpha, units=32, dropout_rate=0.3,
                           learning_rate=0.001, num_heads=2, key_dim=32, num_layers=2):
    """Makale Tablo 1 metnine göre iki katmanlı encoder (duyarlılık analizi, not defterinde yoktur)."""
    inputs = layers.Input(shape=(window_size, n_features))
    x = layers.Dense(units)(inputs)
    x = PositionalEncoding(window_size, units)(x)
    for _ in range(num_layers):
        attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)(x, x)
        x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(dropout_rate)(attention))
        hidden = layers.Dense(2 * units, activation="relu")(x)
        hidden = layers.Dense(units)(hidden)
        x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(dropout_rate)(hidden))
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(units=num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=weighted_cce(alpha), metrics=["accuracy"], jit_compile=False)
    return model


ARCHITECTURES = {"notebook": create_transformer_model, "two_layer": create_two_layer_model}


def make_callbacks():
    """Not defterindeki erken durdurma ve öğrenme oranı azaltma ayarları."""
    early = tf.keras.callbacks.EarlyStopping(monitor="val_loss", min_delta=0.001, patience=10, mode="min",
                                             restore_best_weights=True, verbose=0)
    reduce = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=0.00001,
                                                  verbose=0)
    return [early, reduce]


def restored_epoch(val_loss, min_delta=0.001):
    """EarlyStopping(min_delta) kuralına göre en iyi sayılan epoch (restore_best_weights bu epoch'u yükler)."""
    best, best_epoch = np.inf, 1
    for epoch, value in enumerate(val_loss, start=1):
        if value < best - min_delta:
            best, best_epoch = value, epoch
    return best_epoch


def train_model(data, params, seed, arch="notebook"):
    """Tek koşul için model eğitir. Döndürür: model, bilgi sözlüğü."""
    tf.keras.backend.clear_session()
    set_seed(seed)
    model = ARCHITECTURES[arch](data["X_train"].shape[1], data["X_train"].shape[2], NUM_CLASSES, data["alpha"],
                                units=params["units"], dropout_rate=params["dropout_rate"],
                                learning_rate=params["learning_rate"], num_heads=2)
    y_train = tf.keras.utils.to_categorical(data["y_train"], num_classes=NUM_CLASSES)
    y_val = tf.keras.utils.to_categorical(data["y_val"], num_classes=NUM_CLASSES)
    start = time.time()
    history = model.fit(data["X_train"], y_train, epochs=MAX_EPOCHS, batch_size=params["batch_size"],
                        validation_data=(data["X_val"], y_val), callbacks=make_callbacks(), verbose=0)
    seconds = time.time() - start
    val_pred = np.argmax(model.predict(data["X_val"], batch_size=1024, verbose=0), axis=1)
    val_loss = history.history["val_loss"]
    info = {
        "epochs_run": len(val_loss),
        "restored_epoch": int(restored_epoch(val_loss)),
        "last_val_loss": float(val_loss[-1]),
        "best_val_loss": float(np.min(val_loss)),
        "val_macro_f1": float(f1_score(data["y_val"], val_pred, average="macro")),
        "train_seconds": float(seconds),
        "parameters": int(model.count_params()),
    }
    return model, info


def predict_proba(model, X, batch_size=1024):
    """Test olasılıkları ve tahmin süresi."""
    start = time.time()
    proba = model.predict(X, batch_size=batch_size, verbose=0)
    return proba, time.time() - start


def grid_search(data, seed, grid=None, arch="notebook"):
    """Makalenin 36 yapılandırmalı ızgara araması. Seçim ölçütü: doğrulama macro-F1 (not defterindeki gibi).

    Not defterindeki gibi, kesin olarak daha iyi olan ilk yapılandırma tutulur. Eşitlikte ilk bulunan kalır.
    Döndürür: en iyi model, en iyi parametreler, tüm sonuçlar.
    """
    grid = grid or PAPER_GRID
    best_score, best_params, best_model, results = 0.0, None, None, []
    for units in grid["units"]:
        for dropout in grid["dropout_rate"]:
            for lr in grid["learning_rate"]:
                for batch in grid["batch_size"]:
                    params = {"units": units, "dropout_rate": dropout, "learning_rate": lr, "batch_size": batch}
                    model, info = train_model(data, params, seed, arch=arch)
                    results.append({**params, **info})
                    if info["val_macro_f1"] > best_score:
                        best_score, best_params, best_model = info["val_macro_f1"], params, model
    return best_model, best_params, results
