"""API REST FastAPI exposant la fonction predict() du modèle de churn."""

import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")

app = FastAPI(title="Churn Prediction API", version="1.0")

# Chargement du modèle entraîné depuis le disque, une seule fois au démarrage
try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    model = None


class Customer(BaseModel):
    """Caractéristiques d'un client."""

    CreditScore: int = Field(..., ge=0, le=1000)
    Gender: Literal["Female", "Male"]
    Age: int = Field(..., ge=18, le=120)
    Tenure: int = Field(..., ge=0, le=50)
    Balance: float = Field(..., ge=0)
    NumOfProducts: int = Field(..., ge=1, le=10)
    HasCrCard: int = Field(..., ge=0, le=1)
    IsActiveMember: int = Field(..., ge=0, le=1)
    EstimatedSalary: float = Field(..., ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "CreditScore": 619,
                "Gender": "Female",
                "Age": 42,
                "Tenure": 2,
                "Balance": 0,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 101348.88,
            }
        }
    }


@app.get("/")
def home():
    """Vérifie que l'API fonctionne."""
    return {"message": "API de prédiction du churn", "docs": "/docs"}


@app.post("/predict")
def predict_route(customer: Customer):
    """Effectue une prédiction (0 = reste, 1 = quitte la banque)."""
    if model is None:
        raise HTTPException(
            status_code=503, detail=f"Modèle introuvable : {MODEL_PATH}"
        )
    try:
        return predict(model, customer.model_dump())
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Erreur de prédiction : {exc}"
        ) from exc
