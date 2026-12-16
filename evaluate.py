import argparse
import pandas as pd
from config import MODEL_CONFIG
from features import extract_features
from predictor import QualityPredictor
from optimizer import CapacityAwareOptimizer

def evaluate(input_csv: str, limit: int | None = None):
    df = pd.read_csv(input_csv)
    if "query" not in df.columns:
        raise ValueError("Input CSV must contain a 'query' column.")
    if limit:
        df = df.head(limit)
    predictor = QualityPredictor()
    optimizer = CapacityAwareOptimizer()
    queries = [str(q) for q in df["query"].tolist()]
    predictions = [predictor.predict(q) for q in queries]
    routes = []
    # Process in feasible batches; capacities reset at each batch.
    batch_size = sum(optimizer.capacities.values())
    for start in range(0, len(queries), batch_size):
        batch = predictions[start:start + batch_size]
        routes.extend(optimizer.route_batch(batch))
    print("Routing distribution:")
    print(pd.Series([r.model_name for r in routes]).value_counts())
    print(f"Queries evaluated: {len(routes)}")
    print("This is a routing simulation, not a measured accuracy evaluation.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/RACER_initial_500_queries.csv")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    evaluate(args.input, args.limit)
