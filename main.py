"""Entry point.

Trains the fraud detection pipeline (first run), then loads the saved
models for instant inference on future runs.
"""
from fraud_detection import FraudPipeline


if __name__ == "__main__":
    pipeline = FraudPipeline()

    if not pipeline.load():
        print("No saved models found - training from scratch...")
        pipeline.run(save=True)
    else:
        print("Skipped training - using saved models.")

    # Demo: score a suspicious and a normal transaction without retraining
    demo_suspicious = {"amount": 2500.0, "time_delta": 3.0, "merchant_risk": 0.95}
    demo_normal = {"amount": 42.5, "time_delta": 12.0, "merchant_risk": 0.2}

    for name, tx in [("suspicious", demo_suspicious), ("normal", demo_normal)]:
        risk, decision = pipeline.predict_transaction(tx)
        print(f"{name:>10}: risk={risk:.3f} -> {decision}")
