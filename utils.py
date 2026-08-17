import os
import re
import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional
import pandas as pd

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("feedback_system")

# Custom Exceptions
class FeedbackSystemError(Exception):
    """Base exception for the feedback analysis system."""

class MissingAPIKeyError(FeedbackSystemError):
    """Raised when the GROQ_API_KEY is not set."""

class EmptyInputError(FeedbackSystemError):
    """Raised when no usable feedback text is provided."""

class InvalidFileError(FeedbackSystemError):
    """Raised when an uploaded file cannot be parsed."""

class LLMRequestError(FeedbackSystemError):
    """Raised when the Groq/LLM API call fails (network, auth, rate limit)."""

class JSONParseError(FeedbackSystemError):
    """Raised when the LLM response cannot be parsed into JSON."""

# Environment / API key validation
def validate_api_key() -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise MissingAPIKeyError(
            "GROQ_API_KEY is missing. Set it in your .env file or as an "
            "environment variable. See .env.example for the expected format."
        )
    return api_key

# JSON helpers
def safe_json_parse(text: str) -> Dict[str, Any]:
    if not text or not text.strip():
        raise JSONParseError("Empty response received from the model.")
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(cleaned)):
            if cleaned[i] == "{":
                depth += 1
            elif cleaned[i] == "}":
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break

    raise JSONParseError(
        f"Could not parse a valid JSON object from the model response:\n{text[:500]}"
    )

# Input validation
def validate_feedback_text(text: Optional[str]) -> str:
    if text is None:
        raise EmptyInputError("No feedback text was provided.")
    cleaned = text.strip()
    if not cleaned:
        raise EmptyInputError("Feedback text is empty. Please enter some text.")
    if len(cleaned) < 2:
        raise EmptyInputError("Feedback text is too short to analyze.")
    return cleaned

# Satisfaction scoring (fallback heuristic if LLM omits a score)
_SENTIMENT_BASE_SCORE = {
    "positive": 85,
    "neutral": 55,
    "negative": 25,
}

_EMOTION_ADJUSTMENT = {
    "joy": 10, "happiness": 10, "satisfaction": 8, "gratitude": 8,
    "trust": 5, "surprise": 0, "neutral": 0,
    "confusion": -5, "disappointment": -10, "sadness": -10,
    "frustration": -15, "anger": -18, "anxiety": -10, "fear": -8,
    "disgust": -15,
}

def compute_fallback_satisfaction_score(sentiment: str, emotion: str) -> int:
    sentiment_key = (sentiment or "neutral").strip().lower()
    emotion_key = (emotion or "neutral").strip().lower()
    base = _SENTIMENT_BASE_SCORE.get(sentiment_key, 50)
    adjustment = _EMOTION_ADJUSTMENT.get(emotion_key, 0)
    score = base + adjustment
    return max(0, min(100, score))

# CSV export
def results_to_dataframe(results: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append(
            {
                "feedback": r.get("feedback", ""),
                "sentiment": r.get("sentiment", ""),
                "sentiment_confidence": r.get("sentiment_confidence", ""),
                "emotion": r.get("emotion", ""),
                "emotion_intensity": r.get("emotion_intensity", ""),
                "keywords": ", ".join(r.get("keywords", []) or []),
                "main_issue": r.get("main_issue", ""),
                "summary": r.get("summary", ""),
                "satisfaction_score": r.get("satisfaction_score", ""),
                "suggested_action": r.get("suggested_action", ""),
            }
        )
    return pd.DataFrame(rows)

def export_results_to_csv(results: List[Dict[str, Any]], output_path: Optional[str] = None) -> str:
    if not results:
        raise EmptyInputError("No results to export.")
    df = results_to_dataframe(results)
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join("data", f"feedback_analysis_{timestamp}.csv")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("Exported %d results to %s", len(results), output_path)
    return output_path

# Misc helpers
def truncate(text: str, max_len: int = 4000) -> str:
    if text is None:
        return ""
    return text if len(text) <= max_len else text[:max_len] + "...[truncated]"

def top_n_frequent(values: List[str], n: int = 5) -> List[Dict[str, Any]]:
    from collections import Counter
    normalized = [v.strip().lower() for v in values if v and v.strip()]
    counts = Counter(normalized)
    return [{"value": val, "count": cnt} for val, cnt in counts.most_common(n)]