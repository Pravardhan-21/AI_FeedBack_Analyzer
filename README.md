# 💬 AI Customer Feedback & Sentiment Analysis System

An AI-powered application that analyzes customer reviews and feedback to automatically
identify **sentiment**, **emotion**, **key issues/topics**, and **overall customer
satisfaction** — helping support teams triage and respond to customers faster.

Built with **Python**, **LangChain**, and the **Groq API** (LLaMA 3.3 70B by default),
with an interactive **Streamlit** web interface.

---

## 📖 Project Overview

Support teams are often flooded with reviews, survey responses, app store comments,
and support tickets. Manually reading and triaging all of this feedback doesn't
scale. This system uses a large language model (via Groq's ultra-fast inference API)
to automatically read each piece of feedback and extract structured, actionable
insight:

- What is the customer's **sentiment**? (Positive / Negative / Neutral)
- What **emotion** are they expressing? (Anger, Joy, Frustration, Gratitude, etc.)
- What **keywords/topics** are mentioned?
- What is the **main issue or complaint**?
- A short AI-generated **summary** of the feedback
- A numeric **customer satisfaction score** (0–100)
- A **suggested action** for the support team
- An optional AI-drafted **professional reply** to the customer

The system supports both **single feedback analysis** and **bulk analysis** of many
reviews at once (pasted text or uploaded `.txt` / `.csv` / `.xlsx` files), with a
built-in **statistics dashboard** and **CSV export**.

---

## ✨ Features

### Core
- ✅ Enter feedback manually or upload feedback files
- ✅ AI-powered sentiment classification (Positive / Negative / Neutral)
- ✅ Primary emotion detection with intensity (Low / Medium / High)
- ✅ Keyword & topic extraction
- ✅ Main complaint/issue identification
- ✅ Short AI-generated summary per feedback item
- ✅ Numeric customer satisfaction score (0–100)
- ✅ Suggested next action for the support team
- ✅ Graceful error handling: empty input, invalid files, missing API keys, network/API errors

### Bonus
- ✅ **Bulk analysis** of multiple reviews at once (paste or file upload)
- ✅ **Sentiment & emotion charts** (pie chart, bar chart) via Plotly
- ✅ **Customer satisfaction dashboard** with key metrics
- ✅ **CSV export** of analysis results
- ✅ **Auto-generated professional support replies**
- ✅ **Frequently occurring complaints** detector (top recurring issues)
- ✅ **Streamlit web interface**
- ✅ **Multilingual feedback analysis** — the LLM detects and analyzes feedback
  in any language it understands (e.g. Spanish, Chinese, French, etc.), and reports
  the detected language

---

## 🛠️ Technologies Used

| Category            | Technology                                   |
|----------------------|-----------------------------------------------|
| Language             | Python 3.10+                                  |
| AI Framework         | [LangChain](https://python.langchain.com/) (`langchain-groq`) |
| LLM Provider         | [Groq API](https://console.groq.com/) (LLaMA 3.3 70B Versatile) |
| Web Interface        | [Streamlit](https://streamlit.io/)            |
| Data Handling        | pandas, openpyxl                              |
| Charts               | Plotly Express                                |
| Config / Secrets     | python-dotenv                                 |

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/ai-feedback-system.git
cd ai-feedback-system
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure your Groq API key
Get a free API key from [console.groq.com/keys](https://console.groq.com/keys), then:

```bash
cp .env.example .env
```

Edit `.env` and set:
```
GROQ_API_KEY=your_actual_groq_api_key
```

---

## 📦 Required Dependencies

Listed in `requirements.txt`:

```
streamlit>=1.37.0
langchain>=0.2.11
langchain-groq>=0.1.9
langchain-core>=0.2.24
groq>=0.9.0
python-dotenv>=1.0.1
pandas>=2.2.2
openpyxl>=3.1.2
plotly>=5.22.0
```

---

## ▶️ How to Run the Project

### Web interface (recommended)
```bash
streamlit run app.py
```
Then open the URL Streamlit prints (typically `http://localhost:8501`) in your browser.

From there you can:
1. **Single Feedback tab** — paste one review and click "Analyze Feedback"
2. **Bulk Analysis tab** — paste multiple reviews or upload `data/sample_feedback.csv`
   (or your own `.txt`/`.csv`/`.xlsx` file), then click "Run Bulk Analysis"
3. **Dashboard tab** — view sentiment/emotion charts, satisfaction metrics, top
   recurring complaints, and export everything to CSV

### Programmatic / script usage
You can also use the modules directly in Python:

```python
from llm_handler import analyze_feedback_full

result = analyze_feedback_full(
    "The app keeps crashing at checkout and support hasn't replied in 3 days."
)
print(result)
# {
#   'sentiment': 'Negative',
#   'sentiment_confidence': 92,
#   'emotion': 'Frustration',
#   'emotion_intensity': 'High',
#   'keywords': ['app crash', 'checkout', 'support response time'],
#   'main_issue': 'Repeated app crashes during checkout with no support follow-up',
#   'summary': 'Customer is frustrated by repeated checkout crashes and slow support response.',
#   'satisfaction_score': 15,
#   'suggested_action': 'Escalate to engineering to fix the checkout crash and have support contact the customer within 24 hours.',
#   'language': 'English'
# }
```

Or use the individual analysis modules:
```python
from sentiment_analyzer import analyze_sentiment
from emotion_detector import detect_emotion
from topic_extractor import extract_topics

text = "Great product, but shipping took way too long."
print(analyze_sentiment(text))
print(detect_emotion(text))
print(extract_topics(text))
```

---

## 🧪 Sample Customer Feedback

A ready-to-use dataset is provided at `data/sample_feedback.csv` for testing bulk
analysis. A few examples:

| Feedback | Expected Sentiment |
|---|---|
| "I absolutely love this product! It arrived earlier than expected and the quality exceeded my expectations." | Positive |
| "The app keeps crashing every time I try to check out. I've lost two orders because of this bug." | Negative |
| "Customer support was okay, they answered my question but took almost a day to respond." | Neutral |
| "El producto llego roto y el servicio al cliente no responde mis correos." | Negative (Spanish) |
| "支持团队反应很快，问题很快就解决了，非常满意。" | Positive (Chinese) |

Load this file directly in the **Bulk Analysis** tab via "Upload file" to see the
full dashboard in action.

---

## 🛡️ Error Handling

The system handles common failure modes gracefully, with clear messages instead of
crashes:

| Scenario | Behavior |
|---|---|
| Empty / whitespace-only feedback | `EmptyInputError` with a clear message |
| Missing `GROQ_API_KEY` | `MissingAPIKeyError`, shown as a banner in the UI |
| Unsupported/corrupt file upload | `InvalidFileError` with details |
| Network failure / Groq API downtime | `LLMRequestError` after automatic retries |
| Malformed LLM JSON response | `JSONParseError` with safe fallback parsing (handles markdown-fenced JSON) |
| One bad entry during bulk analysis | That entry is skipped and reported; the rest of the batch still completes |
