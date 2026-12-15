import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Conversion Serving System")
model=joblib.load("models/model_v1.joblib")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

class PredictRequest(BaseModel):
    age: int
    job: str
    marital: str
    education: str
    default: str
    housing: str
    loan: str
    contact: str
    month: str
    day_of_week: str
    campaign: int
    pdays: int
    previous: int
    poutcome: str
    emp_var_rate: float = Field(alias="emp.var.rate")
    cons_price_idx: float = Field(alias="cons.price.idx")
    cons_conf_idx: float = Field(alias="cons.conf.idx")
    euribor3m: float
    nr_employed: float = Field(alias="nr.employed")

@app.post("/predict")
def predict(record: PredictRequest):
    X = pd.DataFrame([record.model_dump(by_alias=True)])
    proba = model.predict_proba(X)[0, 1]
    return {"conversion_probability": float(proba)}    
