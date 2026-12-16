from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from features import extract_features
from predictor import QualityPredictor
from optimizer import CapacityAwareOptimizer
from ollama_client import generate

app = FastAPI(title="RACER", description="Resource-aware LLM routing demo")
predictor = QualityPredictor()
optimizer = CapacityAwareOptimizer()
STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=12000)

@app.get("/", response_class=HTMLResponse)
def home():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/query")
def query(request: QueryRequest):
    try:
        features = extract_features(request.query)
        scores = predictor.predict(request.query)
        route = optimizer.choose(scores)
        result = generate(route.model_name, request.query)
        return {
            "query": request.query,
            "features": features,
            "predicted_quality": scores,
            "selected_model": route.model_name,
            "routing_score": route.score,
            "remaining_capacity_in_batch": route.remaining_capacity,
            **result,
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))
