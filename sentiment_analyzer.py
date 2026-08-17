from typing import Any, Dict
from llm_handler import ask_json
from utils import validate_feedback_text, truncate, logger

_SYSTEM_PROMPT = (
    "You are a precise sentiment classification engine for customer "
    "feedback. You always respond with only a valid JSON object."
)

_PROMPT_TEMPLATE = """\
Classify the sentiment of the following customer feedback.

Return ONLY a JSON object with these keys:
- "sentiment": one of "Positive", "Negative", "Neutral"
- "confidence": integer 0-100
- "reasoning": one short sentence explaining why

Feedback:
\"\"\"{feedback}\"\"\"
"""

def analyze_sentiment(feedback_text: str) -> Dict[str, Any]:
    text = validate_feedback_text(feedback_text)
    text = truncate(text)
    prompt = _PROMPT_TEMPLATE.format(feedback=text)
    result = ask_json(prompt, system=_SYSTEM_PROMPT)
    sentiment = str(result.get("sentiment", "Neutral")).strip().capitalize()
    if sentiment not in {"Positive", "Negative", "Neutral"}:
        logger.warning("Unexpected sentiment value '%s', defaulting to Neutral", sentiment)
        sentiment = "Neutral"
    return {
        "sentiment": sentiment,
        "confidence": result.get("confidence", 50),
        "reasoning": result.get("reasoning", ""),
    }