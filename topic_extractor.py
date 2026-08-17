from typing import Any, Dict, List
from llm_handler import ask_json
from utils import validate_feedback_text, truncate

_SYSTEM_PROMPT = (
    "You are an expert at extracting structured topics and keywords from "
    "customer feedback text. You always respond with only a valid JSON object."
)

_PROMPT_TEMPLATE = """\
Extract the key topics and the main issue from the following customer feedback.

Return ONLY a JSON object with these keys:
- "keywords": a list of 3-8 short keywords/topics/phrases mentioned
- "main_issue": the primary complaint or issue raised, or "None" if the
  feedback does not describe a problem
- "categories": a list of 1-3 high-level categories this feedback falls
  under (e.g. "Shipping", "Product Quality", "Customer Service", "Pricing",
  "App/Website", "Billing")

Feedback:
\"\"\"{feedback}\"\"\"
"""

def extract_topics(feedback_text: str) -> Dict[str, Any]:
    text = validate_feedback_text(feedback_text)
    text = truncate(text)
    prompt = _PROMPT_TEMPLATE.format(feedback=text)
    result = ask_json(prompt, system=_SYSTEM_PROMPT)
    keywords: List[str] = result.get("keywords", []) or []
    if isinstance(keywords, str):
        keywords = [k.strip() for k in keywords.split(",") if k.strip()]
    categories: List[str] = result.get("categories", []) or []
    if isinstance(categories, str):
        categories = [c.strip() for c in categories.split(",") if c.strip()]
    return {
        "keywords": keywords,
        "main_issue": result.get("main_issue", "None"),
        "categories": categories,
    }