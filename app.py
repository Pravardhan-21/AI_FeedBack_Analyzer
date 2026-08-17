import os
import tempfile
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from feedback_loader import load_from_text, load_from_file
from llm_handler import analyze_feedback_full, generate_support_reply
from utils import (
    FeedbackSystemError,MissingAPIKeyError,EmptyInputError,InvalidFileError,
    LLMRequestError,JSONParseError,export_results_to_csv,results_to_dataframe,
    top_n_frequent,logger,
)
load_dotenv()
st.set_page_config(
    page_title="AI Customer Feedback & Sentiment Analysis",
    page_icon="💬",
    layout="wide",
)
SENTIMENT_COLORS = {
    "Positive": "#2ecc71",
    "Neutral": "#f1c40f",
    "Negative": "#e74c3c",
}

if "results" not in st.session_state:
    st.session_state.results = []  # list of dicts, each with "feedback" + analysis
if "single_result" not in st.session_state:
    st.session_state.single_result = None
if "support_reply" not in st.session_state:
    st.session_state.support_reply = None

def check_api_key_banner():
    if not os.getenv("GROQ_API_KEY", "").strip():
        st.warning(
            "**GROQ_API_KEY is not set.** Copy `.env.example` to `.env` "
            "and add your Groq API key before running an analysis.",
            icon="🔑",
        )

def run_single_analysis(feedback_text: str):
    with st.spinner("Analyzing feedback with AI..."):
        analysis = analyze_feedback_full(feedback_text)
        analysis["feedback"] = feedback_text
    return analysis

def render_single_result(result: dict):
    sentiment = result.get("sentiment", "Neutral")
    color = SENTIMENT_COLORS.get(sentiment, "#95a5a6")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        f"<div style='padding:12px;border-radius:10px;background:{color}22;"
        f"border:1px solid {color};text-align:center;'>"
        f"<b>Sentiment</b><br><span style='font-size:22px;color:{color}'>{sentiment}</span>"
        f"<br><small>{result.get('sentiment_confidence', '')}% confidence</small></div>",
        unsafe_allow_html=True,
    )
    c2.markdown(
        f"<div style='padding:12px;border-radius:10px;background:#8888;"
        f"text-align:center;'><b>Emotion</b><br><span style='font-size:22px;'>"
        f"{result.get('emotion', '')}</span><br><small>{result.get('emotion_intensity', '')} intensity</small></div>",
        unsafe_allow_html=True,
    )
    score = result.get("satisfaction_score", 50)
    c3.metric("Satisfaction Score", f"{score}/100")
    c4.metric("Detected Language", result.get("language", "Unknown"))
    st.markdown("### 📝 Summary")
    st.info(result.get("summary", "No summary available."))
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### 🏷️ Keywords / Topics")
        keywords = result.get("keywords", [])
        if keywords:
            st.write(" ".join([f"`{k}`" for k in keywords]))
        else:
            st.write("None detected.")
        st.markdown("### ⚠️ Main Issue")
        st.write(result.get("main_issue", "None"))
    with col_b:
        st.markdown("### ✅ Suggested Action for Support Team")
        st.success(result.get("suggested_action", "No action needed."))
    st.markdown("---")
    if st.button("✉️ Generate Professional Support Reply", key="gen_reply_btn"):
        try:
            with st.spinner("Drafting a support reply..."):
                reply = generate_support_reply(result["feedback"], result)
                st.session_state.support_reply = reply
        except FeedbackSystemError as e:
            st.error(f"Could not generate a reply: {e}")
    if st.session_state.support_reply:
        st.markdown("### 💌 Suggested Reply")
        st.text_area("Reply draft", st.session_state.support_reply, height=140)

def render_dashboard(results: list):
    if not results:
        st.info("No analyzed feedback yet. Run a bulk analysis to see the dashboard.")
        return
    df = results_to_dataframe(results)
    st.markdown("## 📊 Sentiment & Satisfaction Dashboard")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Feedback Analyzed", len(df))
    avg_score = pd.to_numeric(df["satisfaction_score"], errors="coerce").mean()
    k2.metric("Avg. Satisfaction Score", f"{avg_score:.1f}" if pd.notnull(avg_score) else "N/A")
    pos_pct = (df["sentiment"] == "Positive").mean() * 100 if len(df) else 0
    k3.metric("% Positive", f"{pos_pct:.1f}%")
    neg_pct = (df["sentiment"] == "Negative").mean() * 100 if len(df) else 0
    k4.metric("% Negative", f"{neg_pct:.1f}%")
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        sentiment_counts = df["sentiment"].value_counts().reset_index()
        sentiment_counts.columns = ["Sentiment", "Count"]
        fig = px.pie(sentiment_counts,names="Sentiment",values="Count",title="Sentiment Distribution",color="Sentiment",color_discrete_map=SENTIMENT_COLORS,)
        st.plotly_chart(fig, use_container_width=True)
    with chart_col2:
        emotion_counts = df["emotion"].value_counts().reset_index()
        emotion_counts.columns = ["Emotion", "Count"]
        fig2 = px.bar(emotion_counts, x="Emotion", y="Count", title="Emotion Breakdown", color="Emotion")
        st.plotly_chart(fig2, use_container_width=True)
    st.markdown("### 🔁 Frequently Occurring Complaints")
    issues = [r.get("main_issue", "") for r in results if r.get("main_issue") and r.get("main_issue").lower() != "none"]
    frequent = top_n_frequent(issues, n=8)
    if frequent:
        freq_df = pd.DataFrame(frequent).rename(columns={"value": "Issue", "count": "Occurrences"})
        fig3 = px.bar(freq_df, x="Occurrences", y="Issue", orientation="h", title="Top Recurring Issues")
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.write("No recurring issues detected yet.")

    st.markdown("### 📋 Full Results Table")
    st.dataframe(df, use_container_width=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ Export Results to CSV",
        data=csv_bytes,
        file_name="feedback_analysis_results.csv",
        mime="text/csv",
    )

# Sidebar
with st.sidebar:
    st.title("💬 AI Feedback Analyzer")
    st.caption("Powered by Groq LLM + LangChain")
    st.markdown("---")
    st.markdown(
        "**Model:** `" + os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile") + "`"
    )
    st.markdown(
        "This tool analyzes customer reviews for sentiment, emotion, key "
        "issues, and satisfaction — supporting single or bulk analysis."
    )
    st.markdown("---")
    if st.button("🗑️ Clear All Results"):
        st.session_state.results = []
        st.session_state.single_result = None
        st.session_state.support_reply = None
        st.success("Cleared.")

# Main tabs
st.title("AI Customer Feedback & Sentiment Analysis System")
check_api_key_banner()
tab_single, tab_bulk, tab_dashboard = st.tabs(
    ["🔍 Single Feedback", "📦 Bulk Analysis", "📊 Dashboard"]
)

# Single Feedback Tab
with tab_single:
    st.subheader("Analyze a single piece of customer feedback")
    example = (
        "I ordered a laptop stand two weeks ago and it still hasn't arrived. "
        "The tracking page hasn't updated in days and support hasn't replied "
        "to my emails. Very frustrating experience."
    )
    feedback_input = st.text_area(
        "Enter customer feedback / review", value="", height=150, placeholder=example
    )
    if st.button("Analyze Feedback", type="primary", key="single_analyze_btn"):
        st.session_state.support_reply = None
        try:
            text = feedback_input.strip() or example
            result = run_single_analysis(text)
            st.session_state.single_result = result
        except MissingAPIKeyError as e:
            st.error(f"🔑 {e}")
        except EmptyInputError as e:
            st.warning(f"✏️ {e}")
        except LLMRequestError as e:
            st.error(f"🌐 API/network error: {e}")
        except JSONParseError as e:
            st.error(f"🤖 The AI response could not be parsed. Please try again. ({e})")
        except FeedbackSystemError as e:
            st.error(f"❌ {e}")
        except Exception as e:  # last-resort safety net
            logger.exception("Unexpected error during single analysis")
            st.error(f"❌ Unexpected error: {e}")
    if st.session_state.single_result:
        st.markdown("---")
        render_single_result(st.session_state.single_result)

#Bulk Analysis Tab
with tab_bulk:
    st.subheader("Analyze multiple customer reviews at once")
    st.caption(
        "Paste multiple reviews (one per line, or separated by blank lines), "
        "or upload a .txt, .csv, or .xlsx file."
    )
    bulk_source = st.radio("Input method", ["Paste text", "Upload file"], horizontal=True)
    feedback_list = None
    if bulk_source == "Paste text":
        bulk_text = st.text_area(
            "Paste multiple feedback entries",
            height=180,
            placeholder="Great product, fast shipping!\nThe app keeps crashing on checkout.\nCustomer support was very helpful today.",
        )
        if st.button("Load Text", key="load_text_btn"):
            try:
                feedback_list = load_from_text(bulk_text)
                st.session_state["bulk_feedback_list"] = feedback_list
                st.success(f"Loaded {len(feedback_list)} feedback entries.")
            except EmptyInputError as e:
                st.warning(f"✏️ {e}")
    else:
        uploaded_file = st.file_uploader(
            "Upload feedback file", type=["txt", "csv", "xlsx", "xls"]
        )
        text_column = st.text_input(
            "Column name containing feedback text (optional, for CSV/Excel)", value=""
        )
        if uploaded_file is not None and st.button("Load File", key="load_file_btn"):
            try:
                suffix = os.path.splitext(uploaded_file.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                feedback_list = load_from_file(tmp_path, text_column=text_column or None)
                st.session_state["bulk_feedback_list"] = feedback_list
                st.success(f"Loaded {len(feedback_list)} feedback entries from '{uploaded_file.name}'.")
            except InvalidFileError as e:
                st.error(f"📄 {e}")
            except EmptyInputError as e:
                st.warning(f"✏️ {e}")
            except FeedbackSystemError as e:
                st.error(f"❌ {e}")
    loaded = st.session_state.get("bulk_feedback_list")
    if loaded:
        st.write(f"**{len(loaded)} entries ready for analysis.**")
        with st.expander("Preview loaded feedback"):
            for i, f in enumerate(loaded[:20], 1):
                st.write(f"{i}. {f}")
            if len(loaded) > 20:
                st.caption(f"...and {len(loaded) - 20} more")
        if st.button("🚀 Run Bulk Analysis", type="primary", key="bulk_analyze_btn"):
            results = []
            progress = st.progress(0, text="Starting analysis...")
            errors = []
            for i, fb in enumerate(loaded, 1):
                try:
                    analysis = analyze_feedback_full(fb)
                    analysis["feedback"] = fb
                    results.append(analysis)
                except MissingAPIKeyError as e:
                    st.error(f"🔑 {e}")
                    break
                except FeedbackSystemError as e:
                    errors.append(f"Entry {i}: {e}")
                    logger.warning("Skipping entry %d due to error: %s", i, e)
                except Exception as e:
                    errors.append(f"Entry {i}: unexpected error - {e}")
                    logger.exception("Unexpected error analyzing entry %d", i)
                progress.progress(i / len(loaded), text=f"Analyzed {i}/{len(loaded)}")

            st.session_state.results.extend(results)
            progress.empty()
            st.success(f"✅ Successfully analyzed {len(results)}/{len(loaded)} entries.")
            if errors:
                with st.expander(f"⚠️ {len(errors)} entries had errors"):
                    for err in errors:
                        st.write(f"- {err}")
            if results:
                df_preview = results_to_dataframe(results)
                st.dataframe(df_preview, use_container_width=True)
                try:
                    csv_bytes = df_preview.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        "⬇️ Export This Batch to CSV",
                        data=csv_bytes,
                        file_name="bulk_feedback_analysis.csv",
                        mime="text/csv",
                        key="bulk_csv_download",
                    )
                except Exception as e:
                    st.error(f"Could not prepare CSV export: {e}")

# Dashboard Tab
with tab_dashboard:
    render_dashboard(st.session_state.results)