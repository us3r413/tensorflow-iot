# Federated model aggregation
import joblib
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

# Importing the custom model registers it so Keras can deserialize the models.
from transformer import TimeSeriesTransformer

OUTPUT_MODEL_NAME = 'global_model.keras'
OUTPUT_SCALER_NAME = 'global_scaler.pkl'
AGG_MODEL = ['models/t0trained_model.keras', 'models/t1trained_model.keras']
AGG_SCALER = ['scaler/t0trained_scaler.pkl', 'scaler/t1trained_scaler.pkl']


def _sample_count(scaler):
    counts = np.asarray(scaler.n_samples_seen_, dtype=np.float64)
    if counts.size == 0 or not np.all(np.isfinite(counts)) or np.any(counts <= 0):
        raise ValueError("Each scaler must have a positive, finite sample count.")
    if not np.all(counts == counts.flat[0]):
        raise ValueError("Scaler feature counts differ; cannot infer model sample weights.")
    return float(counts.flat[0])


def _aggregate_scalers(scalers, sample_counts):
    first = scalers[0]
    if not first.with_mean or not first.with_std:
        raise ValueError("Scaler aggregation requires StandardScaler with_mean and with_std.")

    for scaler in scalers[1:]:
        if (not scaler.with_mean or not scaler.with_std
                or scaler.n_features_in_ != first.n_features_in_):
            raise ValueError("All scalers must use the same fitted feature configuration.")

    total_samples = float(np.sum(sample_counts))
    global_mean = sum(
        count * scaler.mean_
        for scaler, count in zip(scalers, sample_counts)
    ) / total_samples
    global_var = sum(
        count * (scaler.var_ + (scaler.mean_ - global_mean) ** 2)
        for scaler, count in zip(scalers, sample_counts)
    ) / total_samples
    global_scale = np.sqrt(global_var)
    global_scale[global_scale == 0] = 1.0

    result = StandardScaler()
    result.mean_ = global_mean
    result.var_ = global_var
    result.scale_ = global_scale
    result.n_samples_seen_ = total_samples
    result.n_features_in_ = first.n_features_in_
    return result


def aggregate_models():
    if len(AGG_MODEL) != len(AGG_SCALER) or not AGG_MODEL:
        raise ValueError("AGG_MODEL and AGG_SCALER must contain matching, non-empty paths.")

    models = [
        tf.keras.models.load_model(path, compile=False)
        for path in AGG_MODEL
    ]
    scalers = [
        joblib.load(path)
        for path in AGG_SCALER
    ]
    sample_counts = [_sample_count(scaler) for scaler in scalers]

    reference_config = models[0].get_config()
    model_weights = [model.get_weights() for model in models]
    reference_weights = model_weights[0]
    for model, weights in zip(models[1:], model_weights[1:]):
        if model.get_config() != reference_config:
            raise ValueError("All models must have matching architectures.")
        if len(weights) != len(reference_weights) or any(
            weight.shape != reference.shape
            for weight, reference in zip(weights, reference_weights)
        ):
            raise ValueError("All models must have matching weight shapes.")

    global_weights = [
        np.average(
            np.stack([weights[index] for weights in model_weights]),
            axis=0,
            weights=sample_counts,
        )
        for index in range(len(reference_weights))
    ]
    models[0].set_weights(global_weights)
    models[0].save(OUTPUT_MODEL_NAME)

    global_scaler = _aggregate_scalers(scalers, sample_counts)
    joblib.dump(global_scaler, OUTPUT_SCALER_NAME)
    print(f"Global model saved to {OUTPUT_MODEL_NAME}")
    print(f"Global scaler saved to {OUTPUT_SCALER_NAME}")


if __name__ == '__main__':
    aggregate_models()
