import json
from pathlib import Path
import pandas as pd

INPUT = Path("data/MATH500/test.json")
OUTPUT = Path("data/math500_queries.csv")

def load_math500(input_path: Path = INPUT, output_path: Path = OUTPUT):
    if not input_path.exists():
        raise FileNotFoundError(
            f"{input_path} not found. Put the original MATH500 test.json there."
        )
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("data", raw.get("examples", []))
    if not isinstance(raw, list):
        raise ValueError("Expected a JSON list or an object containing data/examples.")
    rows = []
    for i, item in enumerate(raw):
        rows.append({
            "query_id": i,
            "query": item.get("problem", item.get("query", item.get("question", ""))),
            "difficulty": item.get("level", item.get("difficulty", "")),
            "topic": item.get("subject", item.get("topic", "")),
            "ground_truth": item.get("answer", ""),
            "reference_solution": item.get("solution", ""),
            "source": "MATH500",
            "original_id": item.get("unique_id", item.get("id", i)),
            "level": item.get("level", item.get("difficulty", "")),
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Converted {len(rows)} records to {output_path}")

if __name__ == "__main__":
    load_math500()
