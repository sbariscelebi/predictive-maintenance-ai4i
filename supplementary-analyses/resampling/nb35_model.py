"""muazzez-project35.ipynb not defterinin modeli, eğitim kuralları ve ızgara araması.

Model (not defterindeki create_transformer_model):
  Giriş (5, 10) -> sinüs konum kodlaması (d_model = 10) -> MultiHeadAttention(2 kafa, key_dim = units // 2)
  -> Dropout -> LayerNormalization -> zaman ortalaması -> Dense(6, softmax). units = 32 için 1.472 parametre.
Eğitim: Adam, ağırlıklı kategorik çapraz entropi (alfa), en çok 50 epoch,
  EarlyStopping(val_loss, min_delta=0.001, patience=10, restore_best_weights=True),
  ReduceLROnPlateau(val_loss, factor=0.5, patience=5, min_lr=1e-5).
Izgara: units {32, 64, 128} x dropout {0.2, 0.3, 0.4} x lr {1e-3, 5e-4} x batch {32, 64} = 36.
  Her yapılandırmadan önce tohum yeniden ayarlanır. Seçim ölçütü doğrulama macro-F1. Kesin olarak daha iyi olan tutulur.

Not defterinden iki teknik fark:
  1. tf.reduce_mean(x, axis=1) yerine GlobalAveragePooling1D. İkisi de zaman ekseninde ortalamadır.
     Keras 3, ham TensorFlow işlemini simgesel tensöre uygulamaya izin vermez.
  2. MacroF1Callback çıkarıldı. Eğitimi etkilemez, yalnız günlüğe yazar. Eğitim süresini uzatır.
Hız için bir ayar: compile(steps_per_execution=16). 16 batch tek grafik çağrısında işlenir. Batch sırası,
  güncelleme sayısı, epoch sonu geri çağırmaları ve model aynıdır. Yalnız dropout'un rastgele sayı akışı değişir.
  Bu, farklı bir tohum kullanmaya eşdeğerdir. CPU'da eğitim yaklaşık 1,7 kat hızlanır.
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
EPOCH_SAYISI = 50
STEPS_PER_EXECUTION = 16
PARAM_GRID = {
    "units": [32, 64, 128],
    "dropout_rate": [0.2, 0.3, 0.4],
    "learning_rate": [1e-3, 5e-4],
    "batch_size": [32, 64],
}


def configure_runtime(threads=1):
    """Tek iş parçacığı ve belirleyici işlemler. TensorFlow işlemi çalışmadan önce çağrılır."""
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()


def set_seed(seed):
    """Python, NumPy ve TensorFlow tohumları (not defterindeki np.random.seed ve tf.random.set_seed)."""
    tf.keras.utils.set_random_seed(int(seed))


class PositionalEncoding(layers.Layer):
    """Not defterindeki sabit sinüs konum kodlaması (d_model = özellik sayısı)."""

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
    """Not defterindeki weighted_cce: gerçek sınıfın alfa ağırlığı ile çarpılan çapraz entropi."""
    alpha_tensor = tf.constant(alpha, dtype=tf.float32)

    def loss(y_true, y_pred):
        weights = tf.gather(alpha_tensor, tf.argmax(y_true, axis=-1))
        return tf.reduce_mean(tf.keras.losses.categorical_crossentropy(y_true, y_pred) * weights)

    return loss


def create_transformer_model(window_size, n_features, num_classes, alpha, units=32, dropout_rate=0.3,
                             learning_rate=0.001, num_heads=2):
    """Not defterindeki create_transformer_model (alfa açık parametre olarak verilir)."""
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
    """Not defterindeki EarlyStopping ve ReduceLROnPlateau."""
    early = tf.keras.callbacks.EarlyStopping(monitor="val_loss", min_delta=0.001, patience=10, mode="min",
                                             restore_best_weights=True, verbose=0)
    reduce = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=0.00001,
                                                  verbose=0)
    return [early, reduce]


def build_model(data, params):
    """Veri boyutlarına ve parametrelere göre modeli kurar."""
    return create_transformer_model(data["X_train"].shape[1], data["X_train"].shape[2], NUM_CLASSES, data["alpha"],
                                    units=params["units"], dropout_rate=params["dropout_rate"],
                                    learning_rate=params["learning_rate"], num_heads=2)


def train_one(data, params, seed):
    """Tek yapılandırmayı eğitir. Döndürür: model ve bilgi sözlüğü."""
    tf.keras.backend.clear_session()
    set_seed(seed)
    model = build_model(data, params)
    y_train = tf.keras.utils.to_categorical(data["y_train"], num_classes=NUM_CLASSES)
    y_val = tf.keras.utils.to_categorical(data["y_val"], num_classes=NUM_CLASSES)
    start = time.perf_counter()
    history = model.fit(data["X_train"], y_train, epochs=EPOCH_SAYISI, batch_size=params["batch_size"],
                        validation_data=(data["X_val"], y_val), callbacks=make_callbacks(), verbose=0)
    train_seconds = time.perf_counter() - start
    val_pred = np.argmax(model.predict(data["X_val"], verbose=0), axis=1)
    info = {"epochs_run": len(history.history["val_loss"]),
            "val_macro_f1": float(f1_score(data["y_val"], val_pred, average="macro")),
            "train_seconds": float(train_seconds), "parameters": int(model.count_params())}
    return model, info


def grid_search(data, seed, grid=None):
    """Not defterindeki grid_search_transformer. Döndürür: en iyi model, en iyi parametreler, tüm sonuçlar."""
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
    """Not defterindeki gibi test olasılıkları: model.predict(X_test), varsayılan batch (32). Süre de döner."""
    start = time.perf_counter()
    proba = model.predict(X_test, verbose=0)
    return proba, time.perf_counter() - start
