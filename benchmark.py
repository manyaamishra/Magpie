import argparse, time
from pathlib import Path
import pandas as pd
from config import MODEL_CONFIG, RESULTS_DIR
from features import extract_features
from ollama_client import generate

def run_benchmark(input_csv: str, limit: int | None = None):
    df = pd.read_csv(input_csv)
    if "query" not in df.columns:
        raise ValueError("Input CSV must contain a 'query' column.")
    if limit:
        df = df.head(limit)
    rows = []
    for idx, row in df.iterrows():
        query = str(row["query"])
        feats = extract_features(query)
        for model_name in MODEL_CONFIG:
            start = time.perf_counter()
            try:
                result = generate(model_name, query)
                latency = time.perf_counter() - start
                rows.append({
                    **feats, "query_id": row.get("query_id", idx),
                    "query": query, "model_name": model_name,
                    "answer": result["response"], "latency_seconds": latency,
                    "prompt_tokens": result["prompt_eval_count"],
                    "completion_tokens": result["eval_count"],
                    "quality": None, "error": None,
                })
                print(f"{idx}: {model_name} completed in {latency:.2f}s")
            except Exception as exc:
                rows.append({
                    **feats, "query_id": row.get("query_id", idx),
                    "query": query, "model_name": model_name,
                    "answer": "", "latency_seconds": None,
                    "prompt_tokens": None, "completion_tokens": None,
                    "quality": None, "error": str(exc),
                })
                print(f"{idx}: {model_name} failed: {exc}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "benchmark_results.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved: {out}")
    print("Note: quality is blank; add validated quality labels before predictor training.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/RACER_initial_500_queries.csv")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run_benchmark(args.input, args.limit)
