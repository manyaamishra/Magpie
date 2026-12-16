from dataclasses import dataclass
from typing import Mapping
from config import MODEL_CONFIG, RESOURCE_WEIGHT, DEFAULT_QUALITY

@dataclass
class Route:
    model_name: str
    predicted_quality: float
    score: float
    remaining_capacity: int

class CapacityAwareOptimizer:
    """Greedy per-request router with explicit per-batch capacity accounting."""
    def __init__(self, capacities: Mapping[str, int] | None = None):
        self.capacities = dict(capacities or {
            name: cfg["capacity"] for name, cfg in MODEL_CONFIG.items()
        })
        self.remaining = self.capacities.copy()

    def reset_batch(self):
        self.remaining = self.capacities.copy()

    def choose(self, quality_scores: Mapping[str, float]) -> Route:
        candidates = []
        for name, cfg in MODEL_CONFIG.items():
            if self.remaining.get(name, 0) <= 0:
                continue
            quality = float(quality_scores.get(name, DEFAULT_QUALITY[name]))
            score = quality - RESOURCE_WEIGHT * float(cfg["resource_cost"])
            candidates.append((score, quality, name))
        if not candidates:
            raise RuntimeError(
                "All model capacities are exhausted. Reset the batch or increase capacity."
            )
        score, quality, name = max(candidates)
        self.remaining[name] -= 1
        return Route(name, quality, score, self.remaining[name])

    def route_batch(self, predictions: list[Mapping[str, float]]) -> list[Route]:
        self.reset_batch()
        if len(predictions) > sum(self.capacities.values()):
            raise ValueError(
                f"Batch has {len(predictions)} queries but total capacity is "
                f"{sum(self.capacities.values())}. Increase capacity or use smaller batches."
            )
        return [self.choose(scores) for scores in predictions]
