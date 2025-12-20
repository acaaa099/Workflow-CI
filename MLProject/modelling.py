from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


def load_preprocessed_data(base_dir: Path):
    """
    Load data hasil preprocessing dari folder namadataset_preprocessing.
    File yang dibutuhkan:
      - X_train_processed.npy
      - X_test_processed.npy
      - y_train.csv   (dengan kolom 'target')
      - y_test.csv    (dengan kolom 'target')
    """
    data_dir = base_dir / "namadataset_preprocessing"

    X_train = np.load(data_dir / "X_train_processed.npy")
    X_test = np.load(data_dir / "X_test_processed.npy")

    y_train = pd.read_csv(data_dir / "y_train.csv")["target"].values
    y_test = pd.read_csv(data_dir / "y_test.csv")["target"].values

    return X_train, X_test, y_train, y_test


def train_model(X_train, X_test, y_train, y_test):
    """
    Latih RandomForest dan log:
      - parameter + metrik via mlflow.sklearn.autolog()
      - metric tambahan (accuracy_manual, f1_manual)
      - model ke artifacts/model (untuk tracking)
      - model ke folder lokal ci_model/ (untuk Docker build)
    """
    # Autolog param & metric standar
    mlflow.sklearn.autolog()

    # TIDAK pakai nested=True
    with mlflow.start_run(run_name="rf_wine_basic"):
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            random_state=42,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        # Metric tambahan
        mlflow.log_metric("accuracy_manual", acc)
        mlflow.log_metric("f1_manual", f1)

        # 1) Log sebagai artefak run (mlruns/.../artifacts/model)
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name="rf_wine_ci_model",
        )

        # 2) Simpan juga ke folder lokal tetap: ci_model/
        #    Ini yang akan dipakai CI untuk mlflow models build-docker
        mlflow.sklearn.save_model(
            sk_model=model,
            path="ci_model",
        )

        print(f"Accuracy: {acc:.4f}")
        print(f"F1-score: {f1:.4f}")


def main():
    # Root = folder MLProject (tempat file ini berada)
    base_dir = Path(__file__).resolve().parent

    # Simpan mlruns di dalam folder MLProject
    mlflow.set_tracking_uri("file:" + str(base_dir / "mlruns"))

    # Biarkan pakai Default experiment (ID = 0)
    # JANGAN panggil mlflow.set_experiment di sini

    X_train, X_test, y_train, y_test = load_preprocessed_data(base_dir)
    train_model(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()
