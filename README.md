# GlobalTrade Intelligence AI

A multi-asset AI-powered financial market intelligence platform designed to analyze financial markets, estimate trading opportunities, and provide evidence-based market intelligence.

## 1. Product Vision

Build one evolving AI system that can analyze multiple financial markets, generate probabilistic predictions, evaluate trading opportunities, and provide market intelligence through a production-ready SaaS platform.

Supported markets will expand progressively:

1. Gold
2. Forex
3. Cryptocurrencies
4. Stocks
5. Indices
6. Other commodities

## 2. Initial V1 Scope

| Component | Initial decision |
|---|---|
| Market | Gold (XAU/USD) |
| Trading style | Intraday |
| Candle interval | 15 minutes |
| Prediction horizon | 1 hour |
| Data sources | Free sources initially |
| Model approach | Machine learning baseline |
| API | FastAPI |
| Packaging | Docker |

The initial prediction engine will estimate the probability of profitable long and short trading outcomes.

A separate deterministic trading engine will evaluate opportunities and calculate proposed entry prices, stop losses, take-profit targets, position sizing, and risk/reward.

The system must be able to return NO TRADE when evidence or risk conditions are insufficient.

## 3. Product Access

The platform will have three access levels:

- **Administrator/moderator:** Full system access and exact trading setups.
- **Premium subscribers:** Exact trading setups, including entry, stop loss, and take-profit levels.
- **Free users:** General market outlooks and analysis, without exact premium trading setups.

All users will receive outputs from the same central prediction engine. An authorization layer will control which information each user can access.

## 4. Core Engineering Architecture

Market data ingestion  
→ Data validation and storage  
→ Feature engineering  
→ Machine learning prediction  
→ Trading setup and risk engine  
→ API  
→ Application and user access  
→ Deployment and monitoring

Each component will have a clear responsibility and will be introduced when the system needs it.

## 5. Model Evaluation Principles

The system will prioritize realistic financial evaluation rather than prediction accuracy alone.

Evaluation will include:

- Precision and recall
- Probability calibration
- Net trading expectancy after costs
- Maximum drawdown
- Profit factor
- Trade frequency
- Walk-forward testing

Backtesting must account for spread, commission, slippage, chronological data splits, and lookahead bias.

Predictions are estimates, not guarantees of future market performance.

## 6. Eight-Version Development Roadmap

| Version | Main engineering objective |
|---|---|
| V1 | ML/DL prediction engine, FastAPI, Docker, deployment |
| V2 | Financial RAG chatbot and vector database |
| V3 | MLOps, Airflow, MLflow, model monitoring |
| V4 | Full AI web application and AWS cloud infrastructure |
| V5 | Kubernetes and container orchestration |
| V6 | Kafka and real-time event-driven processing |
| V7 | Ray and distributed AI training |
| V8 | Spark, big data, AI microservices, and production multi-asset SaaS |

This is one evolving product, not eight disconnected projects.

## 7. Engineering Principles

- Build while learning.
- Use evidence and experiments to make engineering decisions.
- Prevent data leakage and lookahead bias.
- Test before trusting model outputs.
- Keep ML predictions separate from deterministic trading and risk rules.
- Introduce technologies only when they solve real problems.
- Prioritize security, reliability, reproducibility, and maintainability.
- Avoid unnecessary rewrites and architecture complexity.
- Paper trade and validate before considering live trading.

## 8. Current Project Status

**Stage:** Initial project and Python environment setup.

**Next engineering objective:** Identify, inspect, and validate a suitable historical XAU/USD data source for the V1 prediction system.