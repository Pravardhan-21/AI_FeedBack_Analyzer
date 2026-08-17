import os
import time
from typing import Any, Dict, Optional
from dotenv import load_dotenv
from utils import (
    validate_api_key,
    safe_json_parse,
    LLMRequestError,
    logger,
)

load_dotenv()
# LangChain + Groq integration
try:
    from langchain_groq import ChatGroq
    from langchain_core.messages import HumanMessage, SystemMessage
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "Missing dependency. Install requirements with:\n"
        "    pip install -r requirements.txt\n"
        f"Original error: {e}"
    )
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
DEFAULT_TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", "0.2"))
MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "3"))
RETRY_BACKOFF_SECONDS = 2
_llm_instance = None

def get_llm(model: Optional[str] = None, temperature: Optional[float] = None) -> "ChatGroq":
    global _llm_instance
    api_key = validate_api_key()  
    if _llm_instance is None or model or temperature is not None:
        _llm_instance = ChatGroq(
            api_key=api_key,
            model=model or DEFAULT_MODEL,
            temperature=DEFAULT_TEMPERATURE if temperature is None else temperature,
        )
    return _llm_instance

def call_llm(prompt: str, system: Optional[str] = None) -> str:
    llm = get_llm()
    messages = []
    if system:
        messages.append(SystemMessage(content=system))
    messages.append(HumanMessage(content=prompt))
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = llm.invoke(messages)
            content = getattr(response, "content", None)
            if not content:
                raise LLMRequestError("The model returned an empty response.")
            return content
        except Exception as exc:  # broad: network/auth/rate-limit errors all land here
            last_error = exc
            logger.warning(
                "LLM call failed (attempt %d/%d): %s", attempt, MAX_RETRIES, exc
            )
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
    raise LLMRequestError(
        f"Failed to get a response from Groq after {MAX_RETRIES} attempts. "
        f"Check your internet connection and GROQ_API_KEY. Last error: {last_error}"
    )

def ask_json(prompt: str, system: Optional[str] = None) -> Dict[str, Any]:
    raw = call_llm(prompt, system=system)
    return safe_json_parse(raw)

_SYSTEM_PROMPT = (
    "You are an expert customer experience analyst. You read raw customer "
    "feedback (which may be in any language) and produce precise, honest, "
    "structured JSON analysis. You never invent facts that aren't implied "
    "by the text. You always respond with ONLY a single valid JSON object "
    "and no other commentary, no markdown fences."
)

_ANALYSIS_PROMPT_TEMPLATE = """\
Analyze the following customer feedback and return ONLY a valid JSON object
(no markdown, no commentary) with EXACTLY these keys:

- "sentiment": one of "Positive", "Negative", "Neutral"
- "sentiment_confidence": a number from 0 to 100 representing your confidence
- "emotion": the single primary emotion expressed (e.g. Joy, Anger, Frustration,
  Disappointment, Gratitude, Confusion, Sadness, Surprise, Trust, Neutral)
- "emotion_intensity": one of "Low", "Medium", "High"
- "keywords": a list of 3-8 important keywords/topics mentioned (short phrases)
- "main_issue": the primary complaint or issue raised, or "None" if not applicable
- "summary": a concise 1-2 sentence summary of the feedback
- "satisfaction_score": an integer from 0 to 100 representing overall customer
  satisfaction implied by this feedback (100 = extremely satisfied, 0 = extremely
  dissatisfied)
- "suggested_action": a short, actionable recommendation for the support/CX team
  on how to respond to or resolve this feedback
- "language": the ISO name of the language the feedback was written in

Customer feedback:
\"\"\"{feedback}\"\"\"

Respond with ONLY the JSON object.
"""

def analyze_feedback_full(feedback_text: str) -> Dict[str, Any]:
    prompt = _ANALYSIS_PROMPT_TEMPLATE.format(feedback=feedback_text)
    result = ask_json(prompt, system=_SYSTEM_PROMPT)
    result.setdefault("sentiment", "Neutral")
    result.setdefault("sentiment_confidence", 50)
    result.setdefault("emotion", "Neutral")
    result.setdefault("emotion_intensity", "Medium")
    result.setdefault("keywords", [])
    result.setdefault("main_issue", "None")
    result.setdefault("summary", "")
    result.setdefault("satisfaction_score", 50)
    result.setdefault("suggested_action", "")
    result.setdefault("language", "Unknown")
    return result

def generate_support_reply(feedback_text: str, analysis: Dict[str, Any]) -> str:
    prompt = f"""\
You are a customer support agent. Write a short, warm, professional reply
(3-5 sentences) to the following customer, addressing their feedback below.
Do not use markdown. Do not include a subject line or signature block, just
the reply body.

Customer feedback:
\"\"\"{feedback_text}\"\"\"

Known analysis:
- Sentiment: {analysis.get('sentiment')}
- Primary emotion: {analysis.get('emotion')}
- Main issue: {analysis.get('main_issue')}

Write the reply now.
"""
    return call_llm(prompt).strip()