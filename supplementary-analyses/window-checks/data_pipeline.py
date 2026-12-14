"""Prepare the notebook data pipeline without TensorFlow.

Read AI4I, build features and labels, select features, split the rows, and scale
the training data. Construct windows within each class after applying the selected
resampling method."""
from collections import Counter

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE, RandomOverSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

CLASS_NAMES = ("NF", "TWF", "HDF", "PWF", "OSF", "RNF")
FLAG_COLUMNS = ("TWF", "HDF", "PWF", "OSF", "RNF")
WINDOW_SIZE = 5
N_FEATURES = 10
NEIGHBORS = 3
# The notebook's ten features in order of importance. Recompute the ranking to verify it.
PAPER_FEATURES = [
    "Power", "Rotational speed [rpm]", "Power wear", "Torque [Nm]", "Temperature difference",
    "Temperature power", "Tool wear [min]", "Air temperature [K]", "Process temperature [K]", "Type_L",
]
# Each condition specifies NF undersampling, a resampler, a loss, and whether to shuffle rows.
# The paper loss uses inverse-frequency window weights. Equal loss assigns each class 1/6.
# Run Original and RUS with equal weights as separate controls.
# Borderline-SMOTE can skip classes that have no borderline samples.
# Use SMOTE to bring skipped classes up to their targets.
# Methods with the _nofb suffix disable this fallback.
# Shuffle after resampling and before window construction for the row-order control.
# Notebook windows group rows by class and preserve the row order.
# Consecutive synthetic ADASYN rows may come from the same source sample.
METHODS = {
    "Original": dict(reduce_nf=False, sampler=None, loss="paper", shuffle=False),
    "RUS": dict(reduce_nf=True, sampler=None, loss="paper", shuffle=False),
    "Original_eqloss": dict(reduce_nf=False, sampler=None, loss="equal", shuffle=False),
    "RUS_eqloss": dict(reduce_nf=True, sampler=None, loss="equal", shuffle=False),
    "RUS+ROS": dict(reduce_nf=True, sampler="ros", loss="paper", shuffle=False),
    "RUS+SMOTE": dict(reduce_nf=True, sampler="smote", loss="paper", shuffle=False),
    "RUS+BorderlineSMOTE": dict(reduce_nf=True, sampler="borderline", loss="paper", shuffle=False, fallback=True),
    "RUS+BorderlineSMOTE_nofb": dict(reduce_nf=True, sampler="borderline", loss="paper", shuffle=False, fallback=False),
    "RUS+ADASYN": dict(reduce_nf=True, sampler="adasyn", loss="paper", shuffle=False),
    "RUS+ADASYN_shuffled": dict(reduce_nf=True, sampler="adasyn", loss="paper", shuffle=True),
}
PAPER_METHOD = "RUS+ADASYN"


def load_ai4i(csv_path):
    """Read the data, drop UDI and Product ID, and reject missing values."""
    df = pd.read_csv(csv_path)
    df = df.drop(columns=["UDI", "Product ID"])
    if df.isnull().any().any():
        raise ValueError("The dataset contains missing values.")
    return df


def build_label(df):
    """Assign one class from the five fault flags using the notebook's precedence."""
    df = df.copy()
    conditions = [df[name] == 1 for name in FLAG_COLUMNS]
    df["Machine failure"] = np.select(conditions, [1, 2, 3, 4, 5], default=0)
    return df.drop(columns=list(FLAG_COLUMNS))


def add_engineered_features(df):
    """Build power, power wear, temperature difference, and temperature power, plus one-hot encoding for Type with the first level dropped."""
    df = df.copy()
    rpm, torque = df["Rotational speed [rpm]"], df["Torque [Nm]"]
    df["Power"] = np.where((rpm != 0) & (torque != 0), rpm * torque, 0)
    df["Power wear"] = df["Power"] * df["Tool wear [min]"]
    df["Temperature difference"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["Temperature power"] = np.where(df["Power"] != 0, df["Temperature difference"] / df["Power"], 0)
    return pd.get_dummies(df, columns=["Type"], drop_first=True)


def split_features_labels(df):
    """Return floating-point features and integer labels."""
    X = df.drop(columns=["Machine failure"]).astype(float)
    y = LabelEncoder().fit_transform(df["Machine failure"])
    return X, y


def select_features_rf(X, y, n_features=N_FEATURES):
    """Rank features on all rows using two-fold Random Forest grid search and weighted F1."""
    rf = RandomForestClassifier(random_state=0)
    grid = GridSearchCV(rf, {"n_estimators": [100], "max_depth": [20]}, cv=2, scoring="f1_weighted", n_jobs=-1)
    grid.fit(X, y)
    importance = pd.Series(grid.best_estimator_.feature_importances_, index=X.columns)
    return importance.sort_values(ascending=False).head(n_features).index.tolist()


def paper_split(X, y, split_seed, test_size=0.2, min_samples_per_class=1):
    """Reproduce the stratified split. With min_samples_per_class=1, no rows are moved."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=split_seed)
    X_train_df = pd.DataFrame(X_train)
    X_test_df = pd.DataFrame(X_test)
    y_train_s = pd.Series(y_train)
    y_test_s = pd.Series(y_test)
    for cls in np.unique(y):
        count = int((y_test_s == cls).sum())
        if count < min_samples_per_class:
            needed = min_samples_per_class - count
            candidates = X_train_df[y_train_s == cls]
            if len(candidates) >= needed:
                sampled = candidates.iloc[:needed]
                X_test_df = pd.concat([X_test_df, sampled], ignore_index=True)
                y_test_s = pd.concat([y_test_s, pd.Series([cls] * needed)], ignore_index=True)
                X_train_df = X_train_df.drop(index=sampled.index)
                y_train_s = y_train_s.drop(index=sampled.index)
    return X_train_df.values.astype(float), X_test_df.values.astype(float), y_train_s.values, y_test_s.values


def scale_train_test(X_train, X_test):
    """Fit the min-max scaler on training rows only."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    return scaler.fit_transform(X_train), scaler.transform(X_test)


def downsample_majority(X_train, y_train, feature_names, run_seed, fraction=0.5):
    """Randomly keep half of the NF rows as in the notebook."""
    df_train = pd.DataFrame(X_train, columns=feature_names)
    df_train["label"] = y_train
    majority = df_train[df_train["label"] == 0]
    minority = df_train[df_train["label"] != 0]
    balanced = pd.concat([majority.sample(frac=fraction, random_state=run_seed), minority])
    return balanced.drop("label", axis=1).values, balanced["label"].values


def oversampling_targets(y):
    """Target at least 1,500 samples per minority class and 2,000 for RNF. Keep the NF count fixed."""
    counts = Counter(y)
    targets = {int(cls): max(counts[cls], 1500) for cls in np.unique(y)}
    if 5 in targets:
        targets[5] = max(targets[5], 2000)
    return targets


def make_sampler(name, targets, seed):
    """Build a resampler with the common target counts and three neighbors."""
    if name == "adasyn":
        return ADASYN(random_state=seed, sampling_strategy=targets, n_neighbors=NEIGHBORS)
    if name == "smote":
        return SMOTE(random_state=seed, sampling_strategy=targets, k_neighbors=NEIGHBORS)
    if name == "borderline":
        return BorderlineSMOTE(random_state=seed, sampling_strategy=targets, k_neighbors=NEIGHBORS,
                               m_neighbors=10, kind="borderline-1")
    if name == "ros":
        return RandomOverSampler(random_state=seed, sampling_strategy=targets)
    raise ValueError(f"Unknown resampler: {name}")


def fill_missing_classes(X_res, y_res, X_orig, y_orig, targets, seed):
    """Use SMOTE to fill classes below their targets and append the generated rows."""
    counts_res, counts_orig = Counter(y_res.tolist()), Counter(y_orig.tolist())
    missing = {c: counts_orig[c] + (t - counts_res[c]) for c, t in targets.items() if counts_res[c] < t}
    if not missing:
        return X_res, y_res
    smote = SMOTE(random_state=seed, sampling_strategy=missing, k_neighbors=NEIGHBORS)
    X_s, y_s = smote.fit_resample(X_orig, y_orig)
    return np.vstack([X_res, X_s[len(X_orig):]]), np.concatenate([y_res, y_s[len(y_orig):]])


def resample_rows(X_train, y_train, feature_names, method, run_seed):
    """Resample rows for the selected condition before forming windows."""
    config = METHODS[method]
    if config["reduce_nf"]:
        X_train, y_train = downsample_majority(X_train, y_train, feature_names, run_seed)
    before = Counter(y_train.tolist())
    if config["sampler"] is None:
        return np.asarray(X_train), np.asarray(y_train), before
    targets = oversampling_targets(y_train)
    sampler = make_sampler(config["sampler"], targets, run_seed)
    X_res, y_res = sampler.fit_resample(X_train, y_train)
    X_res, y_res = np.asarray(X_res), np.asarray(y_res)
    if config.get("fallback"):
        X_res, y_res = fill_missing_classes(X_res, y_res, np.asarray(X_train), np.asarray(y_train), targets, run_seed)
    if config["shuffle"]:
        order = np.random.default_rng(run_seed).permutation(len(y_res))
        X_res, y_res = X_res[order], y_res[order]
    return X_res, y_res, before


def create_time_windows(X, y, window_size=WINDOW_SIZE, min_samples=5):
    """Form windows within each class in row order, using the last row's label.

If a class has fewer than min_samples rows, repeat each row to form a window."""
    X_windows, y_windows = [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        if len(idx) < min_samples:
            for i in idx:
                X_windows.append(np.repeat(X[i:i + 1], window_size, axis=0))
                y_windows.append(y[i])
        else:
            for i in range(len(idx) - window_size + 1):
                X_windows.append(X[idx[i:i + window_size]])
                y_windows.append(y[idx[i + window_size - 1]])
    return np.array(X_windows), np.array(y_windows)


def class_alpha(y_windows, n_classes=len(CLASS_NAMES)):
    """Normalize the inverse-frequency window weights to sum to one."""
    counts = Counter(y_windows.tolist())
    raw = [len(y_windows) / counts[i] for i in range(n_classes)]
    return [value / sum(raw) for value in raw]


def split_validation(X_windows, y_windows, run_seed):
    """Hold out 20% of the windows for validation. This split can contain synthetic examples."""
    return train_test_split(X_windows, y_windows, test_size=0.2, random_state=run_seed, stratify=y_windows)


def prepare_base(csv_path):
    """Read the data, construct the features, and rank them once with Random Forest."""
    df = add_engineered_features(build_label(load_ai4i(csv_path)))
    X, y = split_features_labels(df)
    rf_selected = select_features_rf(X, y)
    return {"X": X, "y": y, "rf_selected": rf_selected, "features": list(PAPER_FEATURES)}


def prepare_split(base, split_seed):
    """Prepare an 80/20 split. The test windows are shared by all conditions."""
    features = base["features"]
    X_train, X_test, y_train, y_test = paper_split(base["X"][features], base["y"], split_seed)
    X_train, X_test = scale_train_test(X_train, X_test)
    X_test_w, y_test_w = create_time_windows(X_test, y_test)
    return {"X_train": X_train, "y_train": y_train, "X_test_w": X_test_w, "y_test_w": y_test_w,
            "test_rows": Counter(y_test.tolist()), "train_rows": Counter(y_train.tolist())}


def prepare_run(base, split, method, run_seed):
    """Prepare training, validation, and test arrays for one condition."""
    features = base["features"]
    X_res, y_res, before = resample_rows(split["X_train"], split["y_train"], features, method, run_seed)
    X_w, y_w = create_time_windows(X_res, y_res)
    alpha = class_alpha(y_w) if METHODS[method]["loss"] == "paper" else [1.0 / len(CLASS_NAMES)] * len(CLASS_NAMES)
    X_tr, X_val, y_tr, y_val = split_validation(X_w, y_w, run_seed)
    return {
        "X_train": X_tr.astype("float32"), "y_train": y_tr,
        "X_val": X_val.astype("float32"), "y_val": y_val,
        "X_test": split["X_test_w"].astype("float32"), "y_test": split["y_test_w"],
        "alpha": alpha,
        "rows_before_oversampling": dict(before),
        "rows_after_oversampling": dict(Counter(y_res.tolist())),
        "windows_all": dict(Counter(y_w.tolist())),
        "windows_test": dict(Counter(split["y_test_w"].tolist())),
    }
