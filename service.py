"""Standalone FastAPI export of the gated model."""
import os
from pathlib import Path
from functools import lru_cache
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

class Observation(BaseModel):
    Temperature: float=Field(ge=-10,le=65,description="Celsius")
    Humidity: float=Field(ge=0,le=100,description="Percent")
    Light: float=Field(ge=0,le=100_000,description="Lux")
    CO2: float=Field(ge=0,le=20_000,description="ppm")

app=FastAPI(title="Occupancy registry export")

@lru_cache(maxsize=1)
def load():
    path=Path(os.getenv("MODEL_PATH","artifacts/occupancy.joblib"))
    if not path.exists():
        raise HTTPException(503,"No verified model export; run training or mount a verified build.")
    return joblib.load(path)

@app.get("/health")
def health():
    return {"ready":True,"release":load()["release"]}

@app.post("/occupancy")
def score(o:Observation):
    saved=load()
    p=float(saved["model"].predict_proba(pd.DataFrame([o.model_dump()]))[0,1])
    return {"occupancy_probability":p,"occupied_at_0_5":p>=.5,"release":saved["release"]}
