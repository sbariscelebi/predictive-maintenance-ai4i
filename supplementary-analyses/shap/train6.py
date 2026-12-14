import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
import os
import time
import shap
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, f1_score, accuracy_score
from sklearn.preprocessing import label_binarize
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import ADASYN
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, MultiHeadAttention, LayerNormalization, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from collections import Counter
import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
tf.keras.utils.set_random_seed(0)
def feature_selection_rf(X, y, n_features=10):
    """
    Random Forest kullanarak en önemli n özelliği seçer.
    """
    rf = RandomForestClassifier(random_state=0)
    param_grid_rf = {
        'n_estimators': [100],
        'max_depth': [20]
    }
    grid_rf = GridSearchCV(rf, param_grid_rf, cv=2, scoring='f1_weighted', n_jobs=1)
    grid_rf.fit(X, y)
    feature_importance = pd.Series(grid_rf.best_estimator_.feature_importances_, index=X.columns).sort_values(ascending=False)
    selected = feature_importance.head(n_features).index.tolist()
    print(f"Seçilen özellikler ({len(selected)}): {selected}")
    return selected

class PositionalEncoding(tf.keras.layers.Layer):
    def __init__(self, window_size, d_model):
        super(PositionalEncoding, self).__init__()
        self.pos_encoding = self.positional_encoding(window_size, d_model)

    def positional_encoding(self, window_size, d_model):
        position = np.arange(window_size)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
        pe = np.zeros((window_size, d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        return tf.cast(pe, dtype=tf.float32)

    def call(self, x):
        return x + self.pos_encoding[:tf.shape(x)[1], :]

from tensorflow.keras.callbacks import Callback
def create_time_windows(X, y, window_size=5, min_samples=5):
    """
    Zaman serisi verisi için kayan pencereler oluşturur.
    Azınlık sınıfları için sentetik pencereler üretir ve sınıf dağılımını raporlar.
    """
    X_windows = []
    y_windows = []
    unique_classes = np.unique(y)
    
    for cls in unique_classes:
        idx = np.where(y == cls)[0]
        n_samples = len(idx)
        print(f"Sınıf {cls} için örnek sayısı: {n_samples}")
        if n_samples < min_samples:
            print(f"Sınıf {cls} için sentetik pencereler oluşturuluyor.")
            for i in idx:
                window = np.repeat(X[i:i+1], window_size, axis=0)
                X_windows.append(window)
                y_windows.append(y[i])
        else:
            for i in range(len(idx) - window_size + 1):
                X_windows.append(X[idx[i:i+window_size]])
                y_windows.append(y[idx[i+window_size-1]])
    
    X_windows = np.array(X_windows)
    y_windows = np.array(y_windows)
    print("Zaman pencereleri sonrası sınıf dağılımı:", Counter(y_windows))
    return X_windows, y_windows
def create_transformer_model(window_size, n_features, num_classes, units=32, dropout_rate=0.3, learning_rate=0.001, num_heads=2):
    """
    Transformer modeli oluşturur.
    """
    inputs = Input(shape=(window_size, n_features))
    x = PositionalEncoding(window_size, n_features)(inputs)
    x = MultiHeadAttention(num_heads=num_heads, key_dim=units // num_heads)(x, x)
    x = Dropout(dropout_rate)(x)
    x = LayerNormalization(epsilon=1e-6)(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    outputs = Dense(units=num_classes, activation='softmax')(x)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=['accuracy']
    )
    return model

df=pd.read_csv("ai4i2020.csv")
df.drop(['UDI', 'Product ID'], axis=1, inplace=True)
if df.isnull().any().any():
    raise ValueError("Veri setinde eksik değerler var!")
conditions = [
    (df['TWF'] == 1),
    (df['HDF'] == 1),
    (df['PWF'] == 1),
    (df['OSF'] == 1),
    (df['RNF'] == 1)
]
values = [1, 2, 3, 4, 5]
df['Machine failure'] = np.select(conditions, values, default=0)
df.drop(['TWF', 'HDF', 'PWF', 'OSF', 'RNF'], axis=1, inplace=True)
df['Power'] = np.where((df['Rotational speed [rpm]'] != 0) & (df['Torque [Nm]'] != 0),
                       df['Rotational speed [rpm]'] * df['Torque [Nm]'], 0)
df['Power wear'] = df['Power'] * df['Tool wear [min]']
df['Temperature difference'] = df['Process temperature [K]'] - df['Air temperature [K]']
df['Temperature power'] = np.where(df['Power'] != 0, df['Temperature difference'] / df['Power'], 0)
if df['Type'].isnull().any():
    raise ValueError("Type sütununda eksik değerler var!")
df = pd.get_dummies(df, columns=['Type'], drop_first=True)
X = df.drop('Machine failure', axis=1)
y = df['Machine failure']
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Özellik seçimi (10 özellik)
selected_features = feature_selection_rf(X, y_encoded, n_features=10)
X = X[selected_features]
print(f"Seçilen özellik sayısı: {len(selected_features)}")
X_train,X_test,y_train,y_test=train_test_split(X.values,y_encoded,test_size=.2,stratify=y_encoded,random_state=0)

# Ölçeklendirme
scaler = MinMaxScaler(feature_range=(0, 1))
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ADASYN ile sınıf dengesizliğini giderme
df_train = pd.DataFrame(X_train, columns=selected_features)
df_train['label'] = y_train
df_maj = df_train[df_train['label'] == 0]
df_min = df_train[df_train['label'] != 0]
df_maj_downsampled = df_maj.sample(frac=0.5, random_state=0)
df_balanced = pd.concat([df_maj_downsampled, df_min])
X_train = df_balanced.drop('label', axis=1).values
y_train = df_balanced['label'].values
print("ADASYN öncesi sınıf dağılımı:", Counter(y_train))
sampling_strategy = {cls: max(Counter(y_train)[cls], 1500) for cls in np.unique(y_train)}
if 5 in np.unique(y_train):
    sampling_strategy[5] = max(sampling_strategy[5], 2000)
adasyn = ADASYN(random_state=0, sampling_strategy=sampling_strategy, n_neighbors=3)
try:
    X_train_res, y_train_res = adasyn.fit_resample(X_train, y_train)
    X_train_res = pd.DataFrame(X_train_res, columns=selected_features)
    X_train_res = X_train_res[selected_features].values
    print("ADASYN sonrası sınıf dağılımı:", Counter(y_train_res))
except Exception as e:
    print(f"ADASYN hatası: {e}")
    exit(1)

# Zaman pencereleri oluştur
window_size = 5
X_train_res, y_train_res = create_time_windows(X_train_res, y_train_res, window_size)
X_test, y_test = create_time_windows(X_test, y_test, window_size)
print("X_train_res şekli (zaman pencereleri sonrası):", X_train_res.shape)
print("X_test şekli (zaman pencereleri sonrası):", X_test.shape)

# Sınıf ağırlıkları ve alpha_scaled
class_counts = Counter(y_train_res)
total = sum(class_counts.values())
alpha_per_class = [total / class_counts[i] for i in range(len(class_counts))]
alpha_sum = sum(alpha_per_class)
alpha_scaled = [a / alpha_sum for a in alpha_per_class]
print("Alpha per class (otomatik):", alpha_scaled)

# Veriyi 3D formatına dönüştür
X_train_res = X_train_res.reshape(X_train_res.shape[0], window_size, len(selected_features))
X_test = X_test.reshape(X_test.shape[0], window_size, len(selected_features))
print("X_train şekli (3D):", X_train_res.shape)
print("X_test şekli (3D):", X_test.shape)

# Veriyi eğitim ve doğrulama setlerine ayır
X_train_res, X_val, y_train_res, y_val = train_test_split(X_train_res, y_train_res, test_size=0.2, random_state=0, stratify=y_train_res)
model=create_transformer_model(5,10,6,32,.4,.001)
hist=model.fit(X_train_res,tf.keras.utils.to_categorical(y_train_res,6),validation_data=(X_val,tf.keras.utils.to_categorical(y_val,6),np.array(alpha_scaled)[y_val]),sample_weight=np.array(alpha_scaled)[y_train_res],epochs=50,batch_size=32,callbacks=[EarlyStopping(monitor="val_loss",min_delta=.001,patience=10,restore_best_weights=True),ReduceLROnPlateau(patience=5,min_lr=1e-5,factor=.5)],verbose=2)
model.save_weights("trained6.weights.h5")
np.savez("test6.npz",X=X_test,y=y_test,names=selected_features,bg=X_train_res[np.random.default_rng(0).choice(len(X_train_res),50,replace=False)])
