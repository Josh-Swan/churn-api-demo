from pathlib import Path
from typing import List
import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware

THRESHOLD = float(os.getenv("THRESHOLD", "0.3"))
MODEL_PATH = os.getenv("MODEL_PATH", str(Path("artifacts") / "model.pkl"))

model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model = joblib.load(MODEL_PATH)
    yield
    # (optional cleanup)

app = FastAPI(title="Churn Prediction API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:3000",   # local dev
        "http://localhost:3000",   # local dev
        "https://YOUR_GITHUB_PAGES_DOMAIN",  # your live site (add later)
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    rows: List[List[float]] = Field(..., example=[[45, 6749.49, 0, 5.88, 14]])

@app.get("/health")
def health():
    return {"status": "ok", "threshold": THRESHOLD}

@app.post("/predict")
def predict(req: PredictRequest):
    X = pd.DataFrame(req.rows)
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= THRESHOLD).astype(int)
    if preds.tolist()[0] == 0:
        desc = "NO CHURN"
    elif preds.tolist()[0] == 1:
        desc = "CHURN"
    else:
        desc = ""
    return {
        "threshold": THRESHOLD,
        "probabilities": probs.tolist(),
        "predictions": preds.tolist(),
        "pred_description": desc
    }