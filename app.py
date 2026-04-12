from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import os

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Fraud Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load model once at startup ─────────────────────────────────────────────────
MODEL_PATH = "models/fraud_model.pkl"
THRESHOLD  = 0.2

try:
    model = joblib.load(MODEL_PATH)
    print(f"✅ Model loaded from {MODEL_PATH}")
except Exception as e:
    model = None
    print(f"❌ Model failed to load: {e}")


# ── Schema ─────────────────────────────────────────────────────────────────────
class Transaction(BaseModel):
    Time: float
    Amount: float
    V1: float;  V2: float;  V3: float;  V4: float
    V5: float;  V6: float;  V7: float;  V8: float
    V9: float;  V10: float; V11: float; V12: float
    V13: float; V14: float; V15: float; V16: float
    V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float
    V25: float; V26: float; V27: float; V28: float


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return FileResponse("static/index.html")

@app.get("/health")
def health():
    return {
        "status": "ok" if model else "error",
        "model_loaded": model is not None,
        "threshold": THRESHOLD,
        "model_path": MODEL_PATH,
    }

@app.post("/predict")
def predict(transaction: Transaction):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        data = transaction.model_dump()
        df   = pd.DataFrame([data])

        proba = float(model.predict_proba(df)[:, 1][0])
        fraud = proba >= THRESHOLD

        return {
            "fraud":       fraud,
            "probability": round(proba, 6),
            "percent":     round(proba * 100, 2),
            "label":       "FRAUD" if fraud else "LEGITIMATE",
            "risk_level":  (
                "CRITICAL" if proba >= 0.75 else
                "HIGH"     if proba >= 0.5  else
                "MEDIUM"   if proba >= 0.2  else
                "LOW"
            ),
            "threshold": THRESHOLD,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Serve static files (put index.html in ./static/) ──────────────────────────
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")


# ── Run ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)