import glob
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from pathlib import Path

from transformer import TimeSeriesTransformer

TEST_DATA = ['data/teammate0/*.csv', 'data/teammate1/*.csv']
TEST_MODEL = ['models/global_model.keras', 'models/transformer_model.keras']
TEST_SCALER = ['scaler/global_scaler.pkl', 'scaler/transformer_scaler.pkl']

TIME_STEP = 15
WINDOW_STRIDE = 2
FEATURES = ['AccX', 'AccY', 'AccZ', 'GyroX', 'GyroY', 'GyroZ']
LABEL_COLUMN = 'label'
CLASS_NAMES = ['random', 'clockwise', 'counterclockwise']
LABELS = {'random': 0, 'clockwise': 1, 'counterclockwise': 2}


def _encode_label(value):
    if pd.isna(value):
        raise ValueError("Test data contains a missing label.")

    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in LABELS:
            return LABELS[normalized]
        try:
            value = int(normalized)
        except ValueError as error:
            raise ValueError(f"Unknown test label: {value!r}") from error

    label = int(value)
    if label not in range(len(CLASS_NAMES)):
        raise ValueError(f"Test label must be one of 0, 1, or 2; got {label}.")
    return label


def _load_test_windows(path):
    df = pd.read_csv(path)
    missing_columns = [column for column in FEATURES if column not in df]
    if missing_columns:
        raise ValueError(
            f"{path} is missing required columns: {', '.join(missing_columns)}. "
        )

    if LABEL_COLUMN in df:
        labels = np.asarray([_encode_label(value) for value in df[LABEL_COLUMN]])
    else:
        filename = Path(path).stem.lower()
        matching_labels = [
            label for name, label in LABELS.items()
            if filename.startswith(name)
        ]
        if len(matching_labels) != 1:
            raise ValueError(
                f"Cannot infer a single gesture label from {path}. "
                f"Add a '{LABEL_COLUMN}' column or use a filename containing "
                "random, clockwise, or counterclockwise."
            )
        labels = np.full(len(df), matching_labels[0], dtype=np.int32)

    features = df[FEATURES].apply(pd.to_numeric, errors='coerce')
    valid_rows = features.notna().all(axis=1).to_numpy()
    features = features.to_numpy(dtype=np.float32)[valid_rows]
    labels = labels[valid_rows]

    windows = []
    window_labels = []
    for start in range(0, len(features) - TIME_STEP + 1, WINDOW_STRIDE):
        end = start + TIME_STEP
        labels_in_window = labels[start:end]
        if np.all(labels_in_window == labels_in_window[0]):
            windows.append(features[start:end])
            window_labels.append(labels_in_window[0])

    if not windows:
        raise ValueError(
            f"No labeled {TIME_STEP}-row test windows found in {path}."
        )

    return np.asarray(windows, dtype=np.float32), np.asarray(window_labels, dtype=np.int32)


def evaluate():
    if not TEST_DATA or len(TEST_DATA) != len(TEST_MODEL) or len(TEST_DATA) != len(TEST_SCALER):
        raise ValueError("TEST_DATA, TEST_MODEL, and TEST_SCALER must have matching non-empty entries.")

    for data_pattern, model_path, scaler_path in zip(TEST_DATA, TEST_MODEL, TEST_SCALER):
        data_paths = sorted(glob.glob(data_pattern))
        if not data_paths:
            raise FileNotFoundError(f"No test CSV files matched: {data_pattern}")

        test_data = [_load_test_windows(path) for path in data_paths]
        X_test = np.concatenate([data[0] for data in test_data], axis=0)
        y_test = np.concatenate([data[1] for data in test_data], axis=0)
        model = tf.keras.models.load_model(model_path, compile=False)
        scaler = joblib.load(scaler_path)

        if scaler.n_features_in_ != len(FEATURES):
            raise ValueError(
                f"{scaler_path} expects {scaler.n_features_in_} features; "
                f"expected {len(FEATURES)}."
            )

        shape = X_test.shape
        X_test = scaler.transform(
            X_test.reshape(-1, len(FEATURES))
        ).reshape(shape).astype(np.float32)

        probabilities = model.predict(X_test, verbose=0)
        y_pred = np.argmax(probabilities, axis=1)

        print(f'\nEvaluation: {model_path} on {data_pattern}')
        print(f'Test windows: {len(y_test)}')
        print(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')
        print('Confusion matrix (rows=true, columns=predicted):')
        print(confusion_matrix(y_test, y_pred, labels=[0, 1, 2]))
        print('Classification report:')
        print(classification_report(
            y_test,
            y_pred,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            zero_division=0,
        ))


if __name__ == '__main__':
    evaluate()
