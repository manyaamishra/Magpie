import requests
from config import OLLAMA_BASE_URL, OLLAMA_TIMEOUT_SECONDS, MODEL_CONFIG

def generate(model_name: str, prompt: str) -> dict:
    if model_name not in MODEL_CONFIG:
        raise ValueError(f"Unknown model tier: {model_name}")
    tag = MODEL_CONFIG[model_name]["tag"]
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={"model": tag, "prompt": prompt, "stream": False},
        timeout=OLLAMA_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    data = response.json()
    return {
        "model_tier": model_name,
        "model_tag": tag,
        "response": data.get("response", ""),
        "total_duration_ns": data.get("total_duration"),
        "prompt_eval_count": data.get("prompt_eval_count"),
        "eval_count": data.get("eval_count"),
    }
