
import numpy as np
import pandas as pd
import glob
import joblib
import tensorflow as tf

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from transformer import TimeSeriesTransformer
#DATA_PATH = 'data/*/*.csv'
DATA_PATH = 'data/teammate1/*.csv'
OUTPUT_MODEL_NAME = 't1trained_model.keras'
OUTPUT_SCALER_NAME = 't1trained_scaler.pkl'
TIME_STEP = 15

FEATURES = [
    'AccX', 'AccY', 'AccZ',
    'GyroX', 'GyroY', 'GyroZ'
]


# =====================================
# Load and preprocess data
# =====================================

X_windows = []
y_windows = []

for filename in glob.glob(DATA_PATH):

    df = pd.read_csv(filename)

    # Assign labels
    if 'counterclockwise' in filename.lower():
        label = 2
    elif 'random' in filename.lower():
        label = 0
    else:
        label = 1

    data = df[FEATURES].apply(
        pd.to_numeric,
        errors='coerce'
    ).dropna().to_numpy(dtype=np.float32)

    # Sliding window
    for start in range(0, len(data) - TIME_STEP + 1, 2):

        window = data[start:start + TIME_STEP]

        X_windows.append(window)
        y_windows.append(label)


X = np.array(X_windows, dtype=np.float32)
y = np.array(y_windows, dtype=np.int32)


if len(X) == 0:
    raise ValueError("No valid training windows found.")


# =====================================
# Train / Validation Split
# =====================================

indices = np.arange(len(X))

train_idx, val_idx = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val = X[train_idx], X[val_idx]
y_train, y_val = y[train_idx], y[val_idx]


# =====================================
# Standardization
# =====================================

scaler = StandardScaler()

scaler.fit(
    X_train.reshape(-1, len(FEATURES))
)


def scale_windows(data):

    shape = data.shape

    return scaler.transform(
        data.reshape(-1, shape[-1])
    ).reshape(shape).astype(np.float32)


X_train = scale_windows(X_train)
X_val = scale_windows(X_val)


# =====================================
# Transformer Model
# =====================================

model = TimeSeriesTransformer(
    time_step=TIME_STEP,
    num_features=len(FEATURES),
    num_classes=3,
    num_layers=2,
    d_model=48,
    num_heads=6,
    dff=64,
    dropout_rate=0.1
)


model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


model.build(input_shape=(None, TIME_STEP, len(FEATURES)))

model.summary()


# =====================================
# Training
# =====================================

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)


history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=32,
    callbacks=[early_stopping]
)


# =====================================
# Save Model
# =====================================

model.save(OUTPUT_MODEL_NAME)

joblib.dump(
    scaler,
    OUTPUT_SCALER_NAME
)

print("Model saved!")