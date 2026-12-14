import pandas as pd
from sklearn.preprocessing import StandardScaler

class FeatureEngineer:
    """Scales and preprocesses features."""
    def __init__(self):
        self.scaler = StandardScaler()

    def fit_transform(self, df):
        features = df.drop(columns=['is_fraud'])
        scaled_features = self.scaler.fit_transform(features)
        return pd.DataFrame(scaled_features, columns=features.columns)

    def transform(self, df):
        """Scale new data using the ALREADY-fitted scaler (no refitting)."""
        features = df.drop(columns=['is_fraud'], errors='ignore')
        scaled_features = self.scaler.transform(features)
        return pd.DataFrame(scaled_features, columns=features.columns)