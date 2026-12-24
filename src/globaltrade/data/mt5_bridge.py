
import os

from fastapi import FastAPI, Header, HTTPException

from globaltrade.data.mt5_history import load_recent_m15


BRIDGE_TOKEN = os.environ.get("GLOBALTRADE_MT5_BRIDGE_TOKEN")

app = FastAPI(
    title="GlobalTrade MT5 Data Bridge",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/candles/m15")
def get_m15_candles(
    authorization: str | None = Header(default=None),
    count: int = 300,
):
    if not BRIDGE_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="MT5 bridge authentication is not configured.",
        )

    if authorization != f"Bearer {BRIDGE_TOKEN}":
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token.",
        )

    if count < 32 or count > 1000:
        raise HTTPException(
            status_code=400,
            detail="Count must be between 32 and 1000.",
        )

    try:
        data = load_recent_m15(count=count)

        return {
            "instrument": "XAU/USD",
            "timeframe": "M15",
            "count": len(data),
            "candles": data.to_dict(orient="records"),
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="MT5 candle retrieval failed.",
        ) from exc
