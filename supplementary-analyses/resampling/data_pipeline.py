"""Prepare the AI4I dataset for the resampling comparison.

The pipeline creates labels and engineered features, ranks features with Random Forest,
splits the rows by class, and fits the scaler on training rows. It then resamples the
training rows, builds windows within each class, and creates a stratified validation split.
The training seed controls undersampling, oversampling, and the validation split."""
from collections import Counter

import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE, RandomOverSampler
from imblearn.under_sampling import EditedNearestNeighbours, TomekLinks
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

CLASS_NAMES = ["NF", "TWF", "HDF", "PWF", "OSF", "RNF"]
WINDOW_SIZE = 5
N_FEATURES = 10
N_NEIGHBORS = 3
RNF_CLASS = 5

# Ten features selected by the notebook, in order of importance.
NB35_FEATURES = [
    "Power", "Rotational speed [rpm]", "Power wear", "Torque [Nm]", "Temperature difference",
    "Temperature power", "Tool wear [min]", "Air temperature [K]", "Process temperature [K]", "Type_L",
]

# reduce_nf halves the NF count. sampler selects the resampling method.
# loss selects notebook class weights or equal weights. shuffle randomizes rows after resampling.
# SMOTE fills classes that Borderline-SMOTE skips because it finds no borderline samples.
METHODS = {
    "RUS+ADASYN": dict(reduce_nf=True, sampler="adasyn", loss="paper", shuffle=False),
    "RUS+ADASYN_table2": dict(reduce_nf=True, sampler="adasyn", loss="paper", shuffle=False,
                              fixed_params={"units": 32, "dropout_rate": 0.4, "learning_rate": 0.001,
                                            "batch_size": 32}),
    "RUS+ADASYN_shuffled": dict(reduce_nf=True, sampler="adasyn", loss="paper", shuffle=True),
    "RUS+SMOTE": dict(reduce_nf=True, sampler="smote", loss="paper", shuffle=False),
    "RUS+BorderlineSMOTE": dict(reduce_nf=True, sampler="borderline", loss="paper", shuffle=False, fallback=True),
    "RUS+ROS": dict(reduce_nf=True, sampler="ros", loss="paper", shuffle=False),
    "RUS+SMOTETomek": dict(reduce_nf=True, sampler="smotetomek", loss="paper", shuffle=False),
    "RUS+SMOTEENN": dict(reduce_nf=True, sampler="smoteenn", loss="paper", shuffle=False),
    "RUS_paperloss": dict(reduce_nf=True, sampler=None, loss="paper", shuffle=False),
    "None_paperloss": dict(reduce_nf=False, sampler=None, loss="paper", shuffle=False),
    "RUS_equal": dict(reduce_nf=True, sampler=None, loss="equal", shuffle=False),
    "None_equal": dict(reduce_nf=False, sampler=None, loss="equal", shuffle=False),
}

DISPLAY_NAMES = {
    "RUS+ADASYN": "RUS+ADASYN (proposed)",
    "RUS+ADASYN_table2": "RUS+ADASYN, Table 2 settings",
    "RUS+ADASYN_shuffled": "RUS+ADASYN, shuffled rows (control)",
    "RUS+SMOTE": "RUS+SMOTE",
    "RUS+BorderlineSMOTE": "RUS+Borderline-SMOTE",
    "RUS+ROS": "RUS+random oversampling",
    "RUS+SMOTETomek": "RUS+SMOTE-Tomek",
    "RUS+SMOTEENN": "RUS+SMOTE-ENN",
    "RUS_paperloss": "RUS only, weighted loss",
    "None_paperloss": "No resampling, weighted loss",
    "RUS_equal": "RUS only, equal class weights",
    "None_equal": "No resampling, equal class weights",
}


def load_data(csv_path):
    """Read the local dataset, drop UDI and Product ID, and reject missing values."""
    df = pd.read_csv(csv_path)
    df = df.drop(["UDI", "Product ID"], axis=1)
    if df.isnull().any().any():
        raise ValueError("The dataset contains missing values.")
    return df


def build_labels_and_features(df):
    """Build the labels and derived features in notebook order."""
    df = df.copy()
    conditions = [(df["TWF"] == 1), (df["HDF"] == 1), (df["PWF"] == 1), (df["OSF"] == 1), (df["RNF"] == 1)]
    df["Machine failure"] = np.select(conditions, [1, 2, 3, 4, 5], default=0)
    df = df.drop(["TWF", "HDF", "PWF", "OSF", "RNF"], axis=1)
    rpm, torque = df["Rotational speed [rpm]"], df["Torque [Nm]"]
    df["Power"] = np.where((rpm != 0) & (torque != 0), rpm * torque, 0)
    df["Power wear"] = df["Power"] * df["Tool wear [min]"]
    df["Temperature difference"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["Temperature power"] = np.where(df["Power"] != 0, df["Temperature difference"] / df["Power"], 0)
    df = pd.get_dummies(df, columns=["Type"], drop_first=True)
    X = df.drop("Machine failure", axis=1)
    y = LabelEncoder().fit_transform(df["Machine failure"])
    return X, y


def feature_selection_rf(X, y, n_features=N_FEATURES):
    """Rank features on all rows using two-fold Random Forest grid search and weighted F1."""
    rf = RandomForestClassifier(random_state=0)
    grid_rf = GridSearchCV(rf, {"n_estimators": [100], "max_depth": [20]}, cv=2, scoring="f1_weighted", n_jobs=1)
    grid_rf.fit(X, y)
    importance = pd.Series(grid_rf.best_estimator_.feature_importances_, index=X.columns)
    return importance.sort_values(ascending=False).head(n_features).index.tolist()


def custom_stratified_split(X, y, test_size=0.2, random_state=0, min_samples_per_class=1):
    """Reproduce the stratified split. With min_samples_per_class=1, no rows are moved."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state)
    X_train_df, X_test_df = pd.DataFrame(X_train), pd.DataFrame(X_test)
    y_train_s, y_test_s = pd.Series(y_train), pd.Series(y_test)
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
    return (X_train_df.values.astype(float), X_test_df.values.astype(float),
            y_train_s.values, y_test_s.values)


def scale_train_test(X_train, X_test):
    """Fit the min-max scaler on training rows only."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    return scaler.fit_transform(X_train), scaler.transform(X_test)


def downsample_nf(X_train, y_train, feature_names, run_seed):
    """Randomly keep half of the NF rows, then append the minority-class rows."""
    df_train = pd.DataFrame(X_train, columns=feature_names)
    df_train["label"] = y_train
    df_maj = df_train[df_train["label"] == 0]
    df_min = df_train[df_train["label"] != 0]
    df_balanced = pd.concat([df_maj.sample(frac=0.5, random_state=run_seed), df_min])
    return df_balanced.drop("label", axis=1).values, df_balanced["label"].values


def sampling_targets(y_train):
    """Target at least 1,500 rows per class and 2,000 for RNF while keeping the NF count fixed."""
    counts = Counter(y_train)
    targets = {int(cls): max(counts[cls], 1500) for cls in np.unique(y_train)}
    if RNF_CLASS in targets:
        targets[RNF_CLASS] = max(targets[RNF_CLASS], 2000)
    return targets


def make_sampler(name, targets, seed):
    """Build a resampler with the common target counts and three neighbors."""
    if name == "adasyn":
        return ADASYN(random_state=seed, sampling_strategy=targets, n_neighbors=N_NEIGHBORS)
    if name == "smote":
        return SMOTE(random_state=seed, sampling_strategy=targets, k_neighbors=N_NEIGHBORS)
    if name == "borderline":
        return BorderlineSMOTE(random_state=seed, sampling_strategy=targets, k_neighbors=N_NEIGHBORS,
                               m_neighbors=10, kind="borderline-1")
    if name == "ros":
        return RandomOverSampler(random_state=seed, sampling_strategy=targets)
    if name == "smotetomek":
        smote = SMOTE(random_state=seed, sampling_strategy=targets, k_neighbors=N_NEIGHBORS)
        return SMOTETomek(random_state=seed, smote=smote, tomek=TomekLinks(sampling_strategy="all"))
    if name == "smoteenn":
        smote = SMOTE(random_state=seed, sampling_strategy=targets, k_neighbors=N_NEIGHBORS)
        return SMOTEENN(random_state=seed, smote=smote,
                        enn=EditedNearestNeighbours(sampling_strategy="all", n_neighbors=N_NEIGHBORS))
    raise ValueError(f"Unknown resampling method: {name}")


def fill_missing_classes(X_res, y_res, X_orig, y_orig, targets, seed):
    """Use SMOTE to fill classes below their targets and append the generated rows."""
    counts_res, counts_orig = Counter(y_res.tolist()), Counter(y_orig.tolist())
    missing = {c: counts_orig[c] + (t - counts_res[c]) for c, t in targets.items() if counts_res[c] < t}
    if not missing:
        return X_res, y_res, []
    smote = SMOTE(random_state=seed, sampling_strategy=missing, k_neighbors=N_NEIGHBORS)
    X_s, y_s = smote.fit_resample(X_orig, y_orig)
    X_out = np.vstack([X_res, X_s[len(X_orig):]])
    y_out = np.concatenate([y_res, y_s[len(y_orig):]])
    return X_out, y_out, sorted(int(c) for c in missing)


def resample_rows(X_train, y_train, feature_names, method, run_seed):
    """Resample rows for the selected method before forming windows."""
    config = METHODS[method]
    info = {"filled_classes": []}
    if config["reduce_nf"]:
        X_train, y_train = downsample_nf(X_train, y_train, feature_names, run_seed)
    X_train, y_train = np.asarray(X_train, dtype=float), np.asarray(y_train)
    info["rows_before"] = dict(Counter(y_train.tolist()))
    if config["sampler"] is None:
        info["rows_after"] = info["rows_before"]
        return X_train, y_train, info
    targets = sampling_targets(y_train)
    X_res, y_res = make_sampler(config["sampler"], targets, run_seed).fit_resample(X_train, y_train)
    X_res, y_res = np.asarray(X_res, dtype=float), np.asarray(y_res)
    if config.get("fallback"):
        X_res, y_res, info["filled_classes"] = fill_missing_classes(X_res, y_res, X_train, y_train, targets, run_seed)
    if config["shuffle"]:
        order = np.random.default_rng(run_seed).permutation(len(y_res))
        X_res, y_res = X_res[order], y_res[order]
    info["rows_after"] = dict(Counter(y_res.tolist()))
    return X_res, y_res, info


def create_time_windows(X, y, window_size=WINDOW_SIZE, min_samples=5):
    """Form windows within each class in row order and assign the last row's label.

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


def class_alpha(y_windows, loss="paper", n_classes=len(CLASS_NAMES)):
    """Return normalized inverse-frequency weights or equal weights."""
    if loss == "equal":
        return [1.0 / n_classes] * n_classes
    counts = Counter(y_windows.tolist())
    total = sum(counts.values())
    alpha_per_class = [total / counts[i] for i in range(n_classes)]
    return [a / sum(alpha_per_class) for a in alpha_per_class]


def split_validation(X_windows, y_windows, run_seed):
    """Create a stratified validation split containing 20% of the windows."""
    return train_test_split(X_windows, y_windows, test_size=0.2, random_state=run_seed, stratify=y_windows)


def prepare_base(csv_path):
    """Read the data, construct the features, and rank them once with Random Forest."""
    X, y = build_labels_and_features(load_data(csv_path))
    selected = feature_selection_rf(X, y)
    return {"X": X, "y": y, "rf_selected": selected, "features": list(NB35_FEATURES)}


def prepare_split(base, split_seed):
    """Prepare an 80/20 split. The test windows are shared by all methods."""
    features = base["features"]
    X_train, X_test, y_train, y_test = custom_stratified_split(base["X"][features], base["y"],
                                                               random_state=split_seed)
    X_train, X_test = scale_train_test(X_train, X_test)
    X_test_w, y_test_w = create_time_windows(X_test, y_test)
    return {"X_train": X_train, "y_train": y_train, "X_test": X_test_w.astype("float32"), "y_test": y_test_w,
            "test_rows": dict(Counter(y_test.tolist()))}


def prepare_run(base, split, method, run_seed):
    """Prepare training, validation, and test arrays for one method and seed."""
    X_res, y_res, info = resample_rows(split["X_train"], split["y_train"], base["features"], method, run_seed)
    X_w, y_w = create_time_windows(X_res, y_res)
    alpha = class_alpha(y_w, METHODS[method]["loss"])
    X_tr, X_val, y_tr, y_val = split_validation(X_w, y_w, run_seed)
    info.update({"windows_all": dict(Counter(y_w.tolist())), "train_windows": int(len(y_tr)),
                 "val_windows": int(len(y_val)),
                 "synthetic_rows": int(sum(info["rows_after"].values()) - sum(info["rows_before"].values()))})
    return {"X_train": X_tr.astype("float32"), "y_train": y_tr, "X_val": X_val.astype("float32"), "y_val": y_val,
            "X_test": split["X_test"], "y_test": split["y_test"], "alpha": alpha, "info": info}
