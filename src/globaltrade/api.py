from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from globaltrade.models.tcn import TCNInference
from globaltrade.prediction.pipeline import (
    generate_prediction,
    MODEL_PATH,
)
from globaltrade.services.research_service import ResearchService


class ResearchRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=2000,
    )


class ResearchResponse(BaseModel):
    answer: str
    evidence: list[str]
    retrieved_chunks: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the trained prediction model once.
    app.state.tcn_model = TCNInference.load(MODEL_PATH)

    # Create one reusable research service.
    app.state.research_service = ResearchService()

    yield

    # Close the Qdrant connection during shutdown.
    app.state.research_service.qdrant_client.close()


app = FastAPI(
    title="GlobalTrade Intelligence AI",
    description="Market prediction and research API",
    version="0.2.0",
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


@app.post(
    "/research/ask",
    response_model=ResearchResponse,
)
def ask_research(
    payload: ResearchRequest,
    request: Request,
):
    try:
        return request.app.state.research_service.ask(
            payload.question
        )
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail="Research service is temporarily unavailable.",
        ) from error
