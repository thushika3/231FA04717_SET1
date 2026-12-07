
from pathlib import Path
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal

app = FastAPI(
    title="Used Car Price Classification API",
    version="1.0.0"
)

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "best_model.pkl"
)

model = joblib.load(MODEL_PATH)


class Vehicle(BaseModel):

    vehicle_age_years: int = Field(ge=0)

    kilometers_driven: float = Field(ge=0)

    engine_cc: int = Field(gt=0)

    owner_type: Literal[
        "first", "second", "third_or_more"
    ]

    fuel_type: Literal[
        "petrol", "diesel", "electric", "cng"
    ]

    transmission: Literal[
        "manual", "automatic"
    ]

    service_history: Literal[
        "partial", "complete", "unknown"
    ]


@app.get("/")
def home():
    return {
        "message": "Used Car Price Classification API",
        "status": "Running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post("/predict")
def predict(vehicle: Vehicle):

    data = pd.DataFrame([
        vehicle.model_dump()
    ])

    prediction = model.predict(data)[0]

    return {
        "price_band": str(prediction)
    }
