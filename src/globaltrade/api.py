from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from globaltrade.models.tcn import TCNInference
from globaltrade.prediction.pipeline import (
    generate_prediction,
    MODEL_PATH,
)
from globaltrade.agents.market_research_agent import (
    MarketResearchAgent,
)
from globaltrade.prediction.live_pipeline import (
    generate_live_prediction,
)
from globaltrade.services.research_service import ResearchService
from globaltrade.agents.grounding_evaluator import (
    GroundingEvaluator,
    OllamaGroundingJudge,
)


class ResearchRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=2000,
    )


class ResearchResponse(BaseModel):
    answer: str
    evidence: list[str]
    retrieved_chunks: int

class AgentRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=2000,
    )

    requested_tools: list[str] | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the trained prediction model once.
    app.state.tcn_model = TCNInference.load(MODEL_PATH)

    # Create one reusable research service.
    app.state.research_service = ResearchService()

    # Create one semantic grounding judge using existing Ollama settings.
    grounding_judge = OllamaGroundingJudge(
        post_json=app.state.research_service.post_json,
        ollama_url=app.state.research_service.ollama_url,
        model=app.state.research_service.chat_model,
    )

    grounding_evaluator = GroundingEvaluator(
        judge_function=grounding_judge,
    )

    # Create one reusable market research agent.
    app.state.market_research_agent = MarketResearchAgent(
        research_service=app.state.research_service,
        prediction_function=lambda: generate_prediction(
            model=app.state.tcn_model
        ),
        grounding_evaluator=grounding_evaluator,
    )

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

@app.get("/predict/live")
def predict_live(request: Request):
    try:
        return generate_live_prediction(
            model=request.app.state.tcn_model
        )
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail="Live prediction is temporarily unavailable.",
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

@app.post("/agent/market-research")
def run_market_research_agent(
    payload: AgentRequest,
    request: Request,
):
    try:
        return request.app.state.market_research_agent.run(
            question=payload.question,
            requested_tools=payload.requested_tools,
        )

    except PermissionError as error:
        raise HTTPException(
            status_code=403,
            detail=str(error),
        ) from error

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error
