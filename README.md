# RACER — Resource-Aware Cost, Accuracy and Efficiency Routing

This is a reconstructed, runnable starter project based on the RACER architecture discussed in ChatGPT.
It is **not a copy of your original source files**: the original `.py` files and full datasets were not attached to this conversation.

## What is included
- FastAPI application (`app.py`)
- Query feature extraction (`features.py`)
- Random Forest quality predictor (`predictor.py`)
- Capacity-aware routing (`optimizer.py`)
- Ollama client (`ollama_client.py`)
- Benchmark runner (`benchmark.py`)
- Evaluation and baseline comparison (`evaluate.py`)
- MATH500 JSON-to-CSV converter (`math500_loader.py`)
- Dataset inspection utility (`inspect_math500.py`)
- Configuration, frontend, requirements, and sample CSV

## Important data note
The full `RACER_initial_500_queries.csv` and original MATH500 `test.json` were not available in this chat.
A tiny sample CSV is included only to show the expected schema. Put your real datasets in `data/`.
Do not use the sample to claim benchmark results.

## Setup (Windows PowerShell)
```powershell
cd racer
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Install Ollama separately, start it, and pull the model tags configured in `config.py`.
Check available tags with `ollama list`.

## Prepare data
Place your initial dataset at:
`data/RACER_initial_500_queries.csv`

Place MATH500 JSON at:
`data/MATH500/test.json`
Then run:
```powershell
python math500_loader.py
```
This writes `data/math500_queries.csv`.

Expected general-query CSV columns:
`query_id,query,difficulty,topic,ground_truth,reference_solution,source,original_id,level`
The loader tolerates common MATH500 field names and maps them into this schema.

## Run the API
```powershell
uvicorn app:app --reload
```
Open http://127.0.0.1:8000

## Train predictor
The predictor needs benchmark observations with a `quality` label. Run benchmarks first:
```powershell
python benchmark.py --input data/RACER_initial_500_queries.csv --limit 20
python predictor.py --train results/benchmark_results.csv
```
The benchmark script can be expensive because it calls each configured local model.

## Evaluate
```powershell
python evaluate.py --input data/RACER_initial_500_queries.csv --limit 20
```
Evaluation is a simple harness; quality scores are not scientifically valid unless you implement and validate a suitable evaluator.
