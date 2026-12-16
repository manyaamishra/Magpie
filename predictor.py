import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from config import FEATURE_COLUMNS, MODEL_CONFIG, PREDICTOR_PATH
from features import extract_features

class QualityPredictor:
    """Predicts expected quality from query features and model identity."""
    def __init__(self, model_path: Path = PREDICTOR_PATH):
        self.model_path = Path(model_path)
        self.model = None
        if self.model_path.exists():
            self.model = joblib.load(self.model_path)

    def predict(self, query: str) -> dict[str, float]:
        base = extract_features(query)
        result = {}
        for model_name in MODEL_CONFIG:
            row = {**base, "model_code": float(list(MODEL_CONFIG).index(model_name))}
            if self.model is not None:
                frame = pd.DataFrame([[row[c] for c in FEATURE_COLUMNS + ["model_code"]]],
                                     columns=FEATURE_COLUMNS + ["model_code"])
                score = float(self.model.predict(frame)[0])
            else:
                # Transparent fallback until a trained model exists.
                complexity = min(0.18, base["estimated_tokens"] / 1000)
                score = {"small": 0.62, "medium": 0.76, "large": 0.86}[model_name] - complexity
            result[model_name] = max(0.0, min(1.0, score))
        return result

def train(csv_path: str):
    data = pd.read_csv(csv_path)
    required = set(FEATURE_COLUMNS + ["model_name", "quality"])
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Training CSV missing columns: {sorted(missing)}")
    model_codes = {name: float(i) for i, name in enumerate(MODEL_CONFIG)}
    data["model_code"] = data["model_name"].map(model_codes)
    data = data.dropna(subset=FEATURE_COLUMNS + ["model_code", "quality"])
    X = data[FEATURE_COLUMNS + ["model_code"]]
    y = data["quality"].astype(float).clip(0, 1)
    if len(data) < 5:
        raise ValueError("Need at least 5 labelled benchmark rows to train.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    reg = RandomForestRegressor(n_estimators=200, random_state=42)
    reg.fit(X_train, y_train)
    pred = reg.predict(X_test)
    PREDICTOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(reg, PREDICTOR_PATH)
    print(f"Saved predictor to {PREDICTOR_PATH}")
    print(f"Holdout MAE: {mean_absolute_error(y_test, pred):.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", help="CSV with features, model_name, quality")
    args = parser.parse_args()
    if args.train:
        train(args.train)
    else:
        print("Usage: python predictor.py --train results/labelled_benchmarks.csv")
