"""Check SHAP attributions and render the class-level summary.

Run train_model.py first to create trained6.weights.h5 and test6.npz in the
current directory, then run this script from that directory.
"""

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

def create_transformer_model(window_size, n_features, num_classes, units=32, dropout_rate=0.3, learning_rate=0.001, num_heads=2):
    """Build the Transformer classifier."""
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
def predict_windows(x):
    return model(x.reshape(-1,5,10), training=False).numpy()

def sample_indices(y):
    rng=np.random.default_rng(7)
    return np.concatenate([rng.choice(np.flatnonzero(y==k),min(30,sum(y==k)),replace=False) for k in range(6)])

def explain(data):
    idx=sample_indices(data['y'])
    x=data['X'][idx].reshape(-1,50)
    explainer=shap.KernelExplainer(predict_windows,data['bg'].reshape(-1,50))
    phi=np.asarray(explainer.shap_values(x,nsamples=256,l1_reg=0.0))
    assert phi.shape==(len(idx),50,6)
    err=np.max(np.abs(phi.sum(1)+explainer.expected_value-predict_windows(x)))
    print(len(idx),np.bincount(data['y'][idx]),err)
    assert err<1e-5
    np.savez('raw6.npz',phi=phi,idx=idx,base=explainer.expected_value)
    return np.abs(phi.reshape(-1,5,10,6)).mean(axis=(0,1,3))


from pathlib import Path
from hashlib import sha256
from sklearn.metrics import classification_report,confusion_matrix
import plot_class_shap as graph

def evaluate(data):
    prob=predict_windows(data["X"])
    pred=prob.argmax(1)
    frame=pd.DataFrame(prob,columns=graph.classes)
    frame["true"]=data["y"]
    frame["pred"]=pred
    frame.to_csv("predictions.csv",index=False)
    print(classification_report(data["y"],pred,target_names=graph.classes,digits=5,zero_division=0))
    print(confusion_matrix(data["y"],pred))
    print("weights",sha256(Path("trained6.weights.h5").read_bytes()).hexdigest())
    model.summary()
    assert model.count_params()==1472 and model.input_shape==(None,5,10)
    assert len([layer for layer in model.layers if isinstance(layer,MultiHeadAttention)])==1
    return prob

if __name__=="__main__":
    model=create_transformer_model(5,10,6,32,.4,.001)
    model.load_weights('trained6.weights.h5')
    data=np.load('test6.npz')
    print(data["names"])
    prob=evaluate(data)
    scores=explain(data)
    raw=np.load("raw6.npz")
    np.testing.assert_allclose(raw["phi"].sum(1)+raw["base"],prob[raw["idx"]],atol=1e-5)
    pd.DataFrame({"Feature":data["names"],"Mean absolute SHAP":scores}).sort_values("Mean absolute SHAP",ascending=False).to_csv("Figure6.csv",index=False)
    graph.plot(*graph.summarize())
