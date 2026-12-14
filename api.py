from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fraud_detection import FraudPipeline

app = FastAPI(title="Offline Fraud Detection API")

# Initialize pipeline and load models
pipeline = FraudPipeline()
if not pipeline.load():
    print("Warning: No models found. Run python main.py first to train.")

class Transaction(BaseModel):
    amount: float
    time_delta: float
    merchant_risk: float

@app.get("/")
def read_root():
    return {"status": "online", "model_loaded": pipeline.autoencoder is not None}

@app.post("/score")
def score_transaction(tx: Transaction):
    if pipeline.autoencoder is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the system first.")

    risk, decision = pipeline.predict_transaction(tx.model_dump())
    return {
        "risk_score": round(risk, 4),
        "decision": decision,
        "details": {
            "amount": tx.amount,
            "merchant_risk": tx.merchant_risk
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
