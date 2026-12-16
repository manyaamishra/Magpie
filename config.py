from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_TIMEOUT_SECONDS = 180

# Verify these tags with `ollama list`; change them to match your installation.
MODEL_CONFIG = {
    "small": {"tag": "llama3.2:3b", "capacity": 20, "resource_cost": 1.0},
    "medium": {"tag": "llama3.1:latest", "capacity": 15, "resource_cost": 2.0},
    "large": {"tag": "qwen2.5:14b", "capacity": 10, "resource_cost": 4.0},
}
MODEL_ORDER = ["small", "medium", "large"]
PREDICTOR_PATH = MODELS_DIR / "quality_predictor.joblib"
FEATURE_COLUMNS = [
    "char_count", "word_count", "estimated_tokens",
    "has_math_terms", "has_code_terms", "question_marks",
]
DEFAULT_QUALITY = {"small": 0.60, "medium": 0.75, "large": 0.85}
QUALITY_WEIGHT = 1.0
RESOURCE_WEIGHT = 0.04
LATENCY_WEIGHT = 0.0
