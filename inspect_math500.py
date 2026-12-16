import json
from pathlib import Path

path = Path("data/MATH500/test.json")
if not path.exists():
    raise FileNotFoundError(f"Dataset not found: {path}")
data = json.loads(path.read_text(encoding="utf-8"))
records = data if isinstance(data, list) else data.get("data", data.get("examples", []))
print("Record count:", len(records))
if records:
    print("First record:")
    print(json.dumps(records[0], indent=2, ensure_ascii=False))
