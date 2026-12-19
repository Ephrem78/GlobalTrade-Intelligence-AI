from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from globaltrade.models.tcn import TCNInference
from globaltrade.prediction.pipeline import (
    generate_prediction,
    MODEL_PATH,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the trained model once during API startup.
    app.state.tcn_model = TCNInference.load(MODEL_PATH)
    yield
    # Application shutdown.


app = FastAPI(
    title="GlobalTrade Intelligence AI",
    description="XAU/USD market prediction API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "GlobalTrade Intelligence AI",
    }


@app.get("/predict")
def predict(request: Request):
    try:
        return generate_prediction(
            model=request.app.state.tcn_model
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        ) from error
