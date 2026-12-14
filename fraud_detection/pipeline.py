import os
import pickle

import numpy as np

from .data import SyntheticDataGenerator
from .features import FeatureEngineer
from .models import XGBoostDetector, AutoencoderDetector
from .evaluation import evaluate_pipeline

MODEL_DIR = "saved_models"


class FraudPipeline:
    """Orchestrates training and dual-model inference.

    Risk score = 0.7 * XGBoost fraud probability + 0.3 * normalized
    autoencoder reconstruction error.

    Trained artifacts persist to saved_models/ so future runs can skip
    training via load().
    """

    def __init__(self):
        self.generator = SyntheticDataGenerator()
        self.engineer = FeatureEngineer()
        self.detector = XGBoostDetector()
        self.autoencoder = None
        self.error_max = None  # normalization bound learned on normal data

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def run(self, save=True):
        # 1. Data
        data = self.generator.generate()
        X = self.engineer.fit_transform(data)
        y = data["is_fraud"].values
        print(f"Generated {len(data)} transactions ({int(y.sum())} fraudulent).")

        # 2. Supervised model (sees all labeled data)
        self.detector.train(X, y)
        print("XGBoost trained.")

        # 3. Unsupervised model (sees ONLY legitimate transactions)
        X_normal = X[y == 0]
        self.autoencoder = AutoencoderDetector(input_dim=X.shape[1])
        self.autoencoder.train_normal(X_normal, epochs=50)

        # Calibration bound: the WORST reconstruction error seen on normal
        # data. Using the max (not a percentile) means genuine normal data
        # never saturates the anomaly score -- only truly novel behaviour does.
        normal_errors = self.autoencoder.reconstruction_error(X_normal)
        self.error_max = float(normal_errors.max())

        # 4. Dual-model scoring on all data
        scores = self.score(X)
        metrics = evaluate_pipeline(y, scores)

        if save:
            self.save()
        return metrics

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def score(self, X):
        """Combined 0..1 risk score per transaction."""
        xgb_scores = self.detector.predict_proba(X)

        ae_errors = self.autoencoder.reconstruction_error(X)
        # Normalize to 0..1, clipped at the calibration bound.
        # XGBoost carries the vote: it has seen labeled fraud. The
        # autoencoder is a secondary "something looks novel" signal.
        ae_scores = np.clip(ae_errors / self.error_max, 0, 1)

        return 0.7 * xgb_scores + 0.3 * ae_scores

    def predict_transaction(self, transaction):
        """Score a single new transaction (dict of raw feature values).

        Uses the persisted scaler; never refits on inference data.
        """
        import pandas as pd

        df = pd.DataFrame([transaction])
        X = self.engineer.transform(df)
        risk = float(self.score(X)[0])

        if risk < 0.3:
            decision = "APPROVE"
        elif risk < 0.7:
            decision = "REVIEW (step-up auth)"
        else:
            decision = "DECLINE (alert fraud team)"
        return risk, decision

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self):
        """Persist every trained artifact to saved_models/."""
        os.makedirs(MODEL_DIR, exist_ok=True)

        with open(os.path.join(MODEL_DIR, "xgboost.pkl"), "wb") as f:
            pickle.dump(self.detector.model, f)
        with open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb") as f:
            pickle.dump(self.engineer.scaler, f)
        with open(os.path.join(MODEL_DIR, "error_max.txt"), "w") as f:
            f.write(str(self.error_max))
        torch_save = (
            self.autoencoder.state_dict(),
            self.autoencoder.encoder[0].in_features,
        )
        with open(os.path.join(MODEL_DIR, "autoencoder.pth"), "wb") as f:
            pickle.dump(torch_save, f)

        print(f"Models saved to {MODEL_DIR}/")

    def load(self):
        """Restore trained artifacts. Returns True on success."""
        paths = {
            "xgboost": os.path.join(MODEL_DIR, "xgboost.pkl"),
            "scaler": os.path.join(MODEL_DIR, "scaler.pkl"),
            "autoencoder": os.path.join(MODEL_DIR, "autoencoder.pth"),
            "error_max": os.path.join(MODEL_DIR, "error_max.txt"),
        }
        if not all(os.path.exists(p) for p in paths.values()):
            return False

        with open(paths["xgboost"], "rb") as f:
            self.detector.model = pickle.load(f)
        with open(paths["scaler"], "rb") as f:
            self.engineer.scaler = pickle.load(f)
        with open(paths["autoencoder"], "rb") as f:
            state_dict, input_dim = pickle.load(f)
        with open(paths["error_max"], "r") as f:
            self.error_max = float(f.read())

        self.autoencoder = AutoencoderDetector(input_dim=input_dim)
        self.autoencoder.load_state_dict(state_dict)
        self.autoencoder.eval()
        print(f"Models loaded from {MODEL_DIR}/")
        return True
