import numpy as np
import torch
import torch.nn as nn
from xgboost import XGBClassifier


class AutoencoderDetector(nn.Module):
    """PyTorch Autoencoder for unsupervised anomaly detection.

    Trained ONLY on legitimate transactions. Fraud is caught via
    reconstruction error: the network cannot rebuild what it never saw.
    """

    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16), nn.ReLU(), nn.Linear(16, 8)
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, input_dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def train_normal(self, X_normal, epochs=50, lr=1e-3, verbose=True):
        """Fit the autoencoder to legitimate transactions only."""
        X = torch.tensor(np.asarray(X_normal), dtype=torch.float32)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        criterion = nn.MSELoss()
        self.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            reconstructed = self(X)
            loss = criterion(reconstructed, X)
            loss.backward()
            optimizer.step()
            if verbose and (epoch + 1) % 10 == 0:
                print(f"  Autoencoder epoch {epoch + 1}/{epochs} - loss: {loss.item():.6f}")
        return self

    def reconstruction_error(self, X):
        """Per-sample mean squared reconstruction error (risk score 0..inf)."""
        self.eval()
        with torch.no_grad():
            X = torch.tensor(np.asarray(X), dtype=torch.float32)
            reconstructed = self(X)
            errors = ((X - reconstructed) ** 2).mean(dim=1)
        return errors.numpy()


class XGBoostDetector:
    """Supervised fraud detector using XGBoost."""

    def __init__(self):
        self.model = XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            scale_pos_weight=99,  # counteract ~1% fraud imbalance
            eval_metric="logloss",
        )

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        """Fraud probability per sample (0..1)."""
        return self.model.predict_proba(X)[:, 1]
