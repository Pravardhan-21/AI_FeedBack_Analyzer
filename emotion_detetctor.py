from typing import Any, Dict
from llm_handler import ask_json
from utils import validate_feedback_text, truncate, logger

_SYSTEM_PROMPT = (
    "You are an expert in emotional analysis of customer communications. "
    "You always respond with only a valid JSON object."
)

_PROMPT_TEMPLATE = """\
Identify the primary emotion expressed in the following customer feedback.
Return ONLY a JSON object with these keys:
- "emotion": the single primary emotion (e.g. Joy, Anger, Frustration,
  Disappointment, Gratitude, Confusion, Sadness, Surprise, Trust, Neutral)
- "intensity": one of "Low", "Medium", "High"
- "secondary_emotion": another emotion also present, or "None"

Feedback:
\"\"\"{feedback}\"\"\"
"""
_VALID_INTENSITIES = {"Low", "Medium", "High"}

def detect_emotion(feedback_text: str) -> Dict[str, Any]:
    text = validate_feedback_text(feedback_text)
    text = truncate(text)
    prompt = _PROMPT_TEMPLATE.format(feedback=text)
    result = ask_json(prompt, system=_SYSTEM_PROMPT)
    intensity = str(result.get("intensity", "Medium")).strip().capitalize()
    if intensity not in _VALID_INTENSITIES:
        logger.warning("Unexpected intensity value '%s', defaulting to Medium", intensity)
        intensity = "Medium"
    return {
        "emotion": result.get("emotion", "Neutral"),
        "intensity": intensity,
        "secondary_emotion": result.get("secondary_emotion", "None"),
    }
