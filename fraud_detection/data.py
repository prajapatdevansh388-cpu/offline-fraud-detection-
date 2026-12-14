import numpy as np
import pandas as pd

class SyntheticDataGenerator:
    """Generates synthetic credit card transaction data."""
    def __init__(self, n_samples=10000):
        self.n_samples = n_samples

    def generate(self):
        np.random.seed(42)
        data = {
            'amount': np.random.exponential(scale=100, size=self.n_samples),
            'time_delta': np.random.normal(loc=10, scale=5, size=self.n_samples),
            'merchant_risk': np.random.uniform(0, 1, size=self.n_samples),
            'is_fraud': np.random.choice([0, 1], size=self.n_samples, p=[0.99, 0.01])
        }
        df = pd.DataFrame(data)
        # Induce some correlation for fraud
        df.loc[df['is_fraud'] == 1, 'amount'] += 500
        df.loc[df['is_fraud'] == 1, 'merchant_risk'] += 0.5
        return df