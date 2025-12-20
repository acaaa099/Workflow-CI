from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


def load_preprocessed_data(base_dir: Path):
    """Load data hasil preprocessing dari folder namadataset_preprocessing."""
    data_dir = base_dir / "namadataset_preprocessing"

    X_train = np.load(data_dir / "X_train_processed.npy")
    X_test = np.load(data_dir / "X_test_processed.npy")

    # y_train.csv dan y_test.csv masing-masing punya kolom 'target'
    y_train = pd.read_csv(data_dir / "y_train.csv")["target"].values
    y_test = pd.read_csv(data_dir / "y_test.csv")["target"].values

    return X_train, X_test, y_train, y_test


def train_model(X_train, X_test, y_train, y_test):
    """
    Melatih model RandomForestClassifier dan mencatat eksperimen ke MLflow
    menggunakan autolog (tanpa hyperparameter tuning).
    """
    # Aktifkan autolog
    mlflow.sklearn.autolog()

    with mlflow.start_run(run_name="rf_wine_basic", nested=True):

        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            random_state=42,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        # Log manual tambahan (opsional)
        mlflow.log_metric("accuracy_manual", acc)
        mlflow.log_metric("f1_manual", f1)

        print(f"Accuracy: {acc:.4f}")
        print(f"F1-score: {f1:.4f}")


def main():
    # Root = folder Membangun_model
    base_dir = Path(__file__).resolve().parent

    # Simpan mlruns di dalam folder Membangun_model (lokal)
    mlflow.set_tracking_uri("file:" + str(base_dir / "mlruns"))
    mlflow.set_experiment("wine_quality_basic")

    X_train, X_test, y_train, y_test = load_preprocessed_data(base_dir)
    train_model(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()