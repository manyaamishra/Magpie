import re
from typing import Any
from config import FEATURE_COLUMNS

MATH_TERMS = {
    "equation", "calculate", "prove", "integral", "derivative",
    "probability", "theorem", "algebra", "geometry", "matrix",
    "solve", "fraction", "quadratic",
}
CODE_TERMS = {
    "python", "java", "javascript", "code", "function", "debug",
    "algorithm", "program", "sql", "compile",
}

def extract_features(query: str) -> dict[str, float]:
    text = query or ""
    words = re.findall(r"\b[\w']+\b", text.lower())
    lowered = set(words)
    return {
        "char_count": float(len(text)),
        "word_count": float(len(words)),
        "estimated_tokens": float(max(1, round(len(text) / 4))),
        "has_math_terms": float(bool(lowered & MATH_TERMS)),
        "has_code_terms": float(bool(lowered & CODE_TERMS)),
        "question_marks": float(text.count("?")),
    }

def feature_vector(query: str) -> list[float]:
    features = extract_features(query)
    return [features[c] for c in FEATURE_COLUMNS]
