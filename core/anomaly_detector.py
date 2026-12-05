
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest


class AnomalyDetector:

    def __init__(
        self,
        category="unknown",
        n_estimators=200,
        contamination="auto",
        random_state=42
    ):

        self.category = category

        self.n_estimators = n_estimators

        self.contamination = contamination

        self.random_state = random_state

        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1
        )

        self.is_trained = False

        self.feature_dimension = None

        self.training_samples = 0

        self.anomaly_threshold = None

    def _validate_features(self, features):

        features = np.asarray(
            features,
            dtype=np.float32
        )

        # Accept a single feature vector
        if features.ndim == 1:
            features = features.reshape(1, -1)

        if features.ndim != 2:
            raise ValueError(
                "Features must be a 1D or 2D array."
            )

        if features.shape[0] == 0:
            raise ValueError(
                "Feature dataset cannot be empty."
            )

        if features.shape[1] == 0:
            raise ValueError(
                "Feature vectors cannot be empty."
            )

        if not np.all(np.isfinite(features)):
            raise ValueError(
                "Features contain invalid numerical values."
            )

        if (
            self.feature_dimension is not None
            and features.shape[1] != self.feature_dimension
        ):
            raise ValueError(
                f"Expected {self.feature_dimension} features, "
                f"received {features.shape[1]}."
            )

        return features

    def train(self, features):

        features = self._validate_features(features)

        if features.shape[0] < 2:
            raise ValueError(
                "At least two normal training samples "
                "are required."
            )

        print(
            f"\nTraining anomaly detector for: "
            f"{self.category}"
        )

        print(
            f"Training samples: {features.shape[0]}"
        )

        print(
            f"Feature dimensions: {features.shape[1]}"
        )

        self.model.fit(features)

        self.feature_dimension = features.shape[1]

        self.training_samples = features.shape[0]

        # Isolation Forest returns lower scores
        # for more anomalous samples.
        # Negating them makes higher scores
        # represent greater anomaly.

        training_scores = -self.model.score_samples(
            features
        )

        self.anomaly_threshold = float(
            -self.model.offset_
        )

        self.is_trained = True

        print("\nTRAINING COMPLETED")

        print(
            f"Anomaly threshold: "
            f"{self.anomaly_threshold:.6f}"
        )

        print(
            f"Training anomaly score range: "
            f"{training_scores.min():.6f} - "
            f"{training_scores.max():.6f}"
        )

        return self

    def calculate_anomaly_scores(self, features):

        if not self.is_trained:
            raise RuntimeError(
                "Anomaly detector has not been trained."
            )

        features = self._validate_features(features)

        scores = -self.model.score_samples(
            features
        )

        return scores.astype(np.float32)

    def predict(self, features):

        if not self.is_trained:
            raise RuntimeError(
                "Anomaly detector has not been trained."
            )

        features = self._validate_features(features)

        anomaly_scores = self.calculate_anomaly_scores(
            features
        )

        raw_predictions = self.model.predict(
            features
        )

        labels = np.where(
            raw_predictions == -1,
            "defective",
            "normal"
        )

        return {
            "category": self.category,
            "predictions": labels,
            "anomaly_scores": anomaly_scores,
            "threshold": self.anomaly_threshold
        }

    def save_model(self, save_path):

        if not self.is_trained:
            raise RuntimeError(
                "Cannot save an untrained model."
            )

        save_path = Path(save_path)

        save_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        model_data = {
            "category": self.category,
            "model": self.model,
            "feature_dimension": self.feature_dimension,
            "training_samples": self.training_samples,
            "anomaly_threshold": self.anomaly_threshold,
            "n_estimators": self.n_estimators,
            "contamination": self.contamination,
            "random_state": self.random_state
        }

        joblib.dump(
            model_data,
            save_path
        )

        print(
            f"\nModel saved successfully: {save_path}"
        )

    @classmethod
    def load_model(cls, model_path):

        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        # Only load model files created and trusted
        # by this project.

        model_data = joblib.load(
            model_path
        )

        detector = cls(
            category=model_data["category"],
            n_estimators=model_data["n_estimators"],
            contamination=model_data["contamination"],
            random_state=model_data["random_state"]
        )

        detector.model = model_data["model"]

        detector.feature_dimension = (
            model_data["feature_dimension"]
        )

        detector.training_samples = (
            model_data["training_samples"]
        )

        detector.anomaly_threshold = (
            model_data["anomaly_threshold"]
        )

        detector.is_trained = True

        print(
            f"Model loaded successfully: "
            f"{detector.category}"
        )

        return detector


if __name__ == "__main__":

    print("\nFUSIONINSPECT AI")
    print("ANOMALY DETECTION ENGINE")
    print("=" * 50)

    print("Algorithm: Isolation Forest")
    print("Category-specific training: Enabled")
    print("Anomaly scoring: Enabled")
    print("Normal/defective prediction: Enabled")
    print("Model saving: Enabled")
    print("Model loading: Enabled")

    print("\nANOMALY DETECTION ENGINE READY!")
