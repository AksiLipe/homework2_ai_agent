import os

import requests
from fastapi import FastAPI, HTTPException

from app.schemas import IrisFeatures, LLMRequest, LLMResponse, PredictionResponse
from ml.model import get_model, get_target_names

app = FastAPI(title="Sem2 HW1 API", version="1.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: IrisFeatures) -> PredictionResponse:
    model = get_model()
    target_names = get_target_names()

    row = [[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]]
    prediction = int(model.predict(row)[0])
    probabilities = model.predict_proba(row)[0].tolist()

    return PredictionResponse(
        class_id=prediction,
        class_name=target_names[prediction],
        probabilities=probabilities,
    )


@app.post("/llm/generate", response_model=LLMResponse)
def llm_generate(payload: LLMRequest) -> LLMResponse:
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    try:
        response = requests.post(
            ollama_url,
            json={"model": payload.model, "prompt": payload.prompt, "stream": False},
            timeout=60,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail=f"LLM service unavailable: {exc}",
        ) from exc

    data = response.json()
    text = data.get("response", "").strip()
    if not text:
        raise HTTPException(status_code=502, detail="LLM returned empty response")

    return LLMResponse(model=payload.model, response=text)
