import os

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ml.features import FEATURES, NUMERIC_FEATURES
from ml.model import load_pipeline


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, gt=0)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instances: list[Listing] = Field(min_length=1, max_length=1000)


model = load_pipeline(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
app = FastAPI(title="Прогноз цены Inside Airbnb")


@app.exception_handler(RequestValidationError)
async def validation_error(_request, error):
    # NaN и Infinity не включаем в JSON с описанием ошибки.
    detail = [{"loc": item["loc"], "msg": item["msg"]} for item in error.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
def predict(payload: PredictRequest):
    frame = pd.DataFrame([row.model_dump() for row in payload.instances], columns=FEATURES)
    frame[NUMERIC_FEATURES] = frame[NUMERIC_FEATURES].astype(float)
    predictions = model.predict(frame)
    if not np.isfinite(predictions).all():
        raise HTTPException(status_code=500, detail="Модель вернула нечисловые предсказания")
    return {"predictions": predictions.tolist(), "count": len(predictions)}
