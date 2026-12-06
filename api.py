import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ml.features import FEATURES, NUMERIC_FEATURES
from ml.model import load_pipeline


class Listing(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, strict=True, str_strip_whitespace=True,
    )
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, gt=0)
    neighbourhood_cleansed: str = Field(min_length=1, max_length=200)
    property_type: str = Field(min_length=1, max_length=200)
    room_type: str = Field(min_length=1, max_length=200)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instances: list[Listing] = Field(min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    predictions: list[float]
    count: int


def create_app(model_path=None):
    path = Path(model_path or os.getenv("MODEL_PATH", "artifacts/model.pkl"))

    @asynccontextmanager
    async def lifespan(application):
        application.state.model = load_pipeline(path)
        yield
        del application.state.model

    application = FastAPI(title="Прогноз цены Inside Airbnb", version="1.0.0", lifespan=lifespan)

    @application.exception_handler(RequestValidationError)
    async def validation_error(_request, error):
        # NaN и Infinity не включаем в JSON с описанием ошибки.
        detail = [
            {"loc": item["loc"], "msg": item["msg"], "type": item["type"]}
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

    @application.get("/health")
    def health():
        return {"status": "ok", "model_loaded": True}

    @application.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest):
        frame = pd.DataFrame([row.model_dump() for row in payload.instances], columns=FEATURES)
        # Числовые пропуски заполняет обученный Pipeline.
        frame[NUMERIC_FEATURES] = frame[NUMERIC_FEATURES].astype(float)
        predictions = application.state.model.predict(frame)
        if not np.isfinite(predictions).all():
            raise HTTPException(status_code=500, detail="Модель вернула нечисловые предсказания")
        return PredictResponse(predictions=predictions.tolist(), count=len(predictions))

    return application


app = create_app()
