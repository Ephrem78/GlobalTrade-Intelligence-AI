FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml .
COPY src ./src

COPY artifacts/models/xauusd_short_tcn_4r.pt ./artifacts/models/xauusd_short_tcn_4r.pt

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir .

EXPOSE 8000

CMD ["uvicorn", "globaltrade.api:app", "--host", "0.0.0.0", "--port", "8000"]
