
import streamlit as st
from app.service import execute_research
import time

st.set_page_config(
    page_title="ResearchIQ | AI Research Assistant",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- Styling --------------------

st.markdown("""
<style>
/* Research answer typography */
.st-key-answer_content h1 {
    font-size: 22px !important;
    line-height: 1.4 !important;
}

.st-key-answer_content h2 {
    font-size: 19px !important;
    line-height: 1.4 !important;
}

.st-key-answer_content h3 {
    font-size: 17px !important;
    line-height: 1.4 !important;
}

.st-key-answer_content p,
.st-key-answer_content li {
    font-size: 15px !important;
    line-height: 1.7 !important;
}

.st-key-answer_content {
    color: #e2e8f0;
}

.stApp {
    background-color: #0b1120;
    color: #e5e7eb;
}
.main-title {
    font-size: 38px;
    font-weight: 750;
    color: #60a5fa;
    margin-bottom: 0;
}
.subtitle {
    color: #94a3b8;
    font-size: 15px;
    margin-bottom: 25px;
}
.result-card {
    background: #172033;
    border: 1px solid #26364f;
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 12px;
}
.section-title {
    color: #93c5fd;
    font-size: 20px;
    font-weight: 650;
}
div.stButton > button {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


# -------------------- Helpers --------------------


def display_evidence(evidence):
    if not evidence:
        st.info("No evidence was retrieved.")
        return

    for index, item in enumerate(evidence, start=1):
        source_type = str(item.get("source_type", "unknown")).upper()
        source_name = (
            item.get("source_name")
            or item.get("title")
            or "Unnamed source"
        )

        with st.expander(f"E{index} | {source_type} | {source_name}"):
            col1, col2 = st.columns(2)

            with col1:
                st.caption("SOURCE TYPE")
                st.write(source_type)

            with col2:
                st.caption("SOURCE NAME")
                st.write(source_name)

            if item.get("title"):
                st.markdown(f"**Title:** {item['title']}")

            if item.get("page") is not None:
                st.write(f"**Page:** {item['page']}")

            st.markdown(item.get("content", "No content available."))

            if item.get("url"):
                st.markdown(f"[Open original source]({item['url']})")


def display_trace(trace):
    if not trace:
        st.info("Execution trace is unavailable.")
        return

    # Group repeated retrieval entries into one readable section.
    retrieval_steps = [
        step for step in trace
        if step.get("node") == "retrieval"
    ]
    other_steps = [
        step for step in trace
        if step.get("node") != "retrieval"
    ]

    for step in other_steps:
        node = step.get("node", "Unknown")
        status = step.get("status", "Unknown")

        if status in {"success", "completed"}:
            icon = "✅"
        elif status in {"failed", "error"}:
            icon = "❌"
        else:
            icon = "⚠️"

        with st.expander(
            f"{icon} {node.replace('_', ' ').title()} — {status}"
        ):
            for key, value in step.items():
                if key not in {"node", "status"}:
                    st.write(
                        f"**{key.replace('_', ' ').title()}:** {value}"
                    )

    if retrieval_steps:
        with st.expander(
            f"📚 Retrieval — {len(retrieval_steps)} execution entries"
        ):
            for index, step in enumerate(retrieval_steps, start=1):
                st.markdown(f"**Retrieval entry {index}**")
                st.write(
                    f"Status: {step.get('status', 'unknown')}"
                )
                st.write(
                    f"Evidence count: {step.get('evidence_count', 'Not reported')}"
                )
                if step.get("execution_time") is not None:
                    st.write(
                        f"Execution time: {step['execution_time']} seconds"
                    )


def display_result(result):
    status = result.get("status", "unknown")

    st.markdown("## Research Answer")

    if status == "completed":
        st.success("Research completed successfully.")
    elif status == "needs_review":
        st.warning(
            "Answer generated, but the completeness check recommends review."
        )
    elif status == "insufficient_evidence":
        st.warning("Insufficient evidence to generate a complete answer.")
    elif status == "citation_invalid":
        st.error("Citation validation failed.")
    else:
        st.error(f"Research status: {status}")

    answer = result.get("answer") or "No answer was generated."

    st.markdown(
        """
        <div style="
            background-color: #172033;
            border: 1px solid #334155;
            border-left: 4px solid #3b82f6;
            border-radius: 10px;
            padding: 20px;
            margin: 10px 0 20px 0;
        ">
        <div style="color:#93c5fd;font-weight:300;margin-bottom:12px;">
        GENERATED RESPONSE
        </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(key="answer_content"):
        st.markdown(answer)

    st.divider()

    evidence = result.get("evidence", [])
    trace = result.get("execution_trace", [])

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Evidence Retrieved", len(evidence))
    col2.metric("Execution Steps", len(trace))
    col3.metric(
        "Response Time",
        f"{st.session_state.get('last_elapsed', 0):.1f}s")
    col4.metric(
        "Final Status",
        status.replace("_", " ").title())

    st.divider()

    left, right = st.columns([1.15, 1])

    with left:
        st.markdown("### Retrieved Evidence")
        display_evidence(evidence)

    with right:
        st.markdown("### Agent Execution Trace")
        display_trace(trace)

    with st.expander("Citation validation details"):
        st.json(result.get("citation_validation") or {})

    with st.expander("Research plan and evidence grading"):
        st.markdown("**Research Plan**")
        st.json(result.get("plan") or {})
        st.markdown("**Evidence Grading**")
        st.json(result.get("evidence_grade") or {})


# -------------------- Sidebar --------------------

with st.sidebar:
    st.markdown("## 🔎 ResearchIQ")
    st.caption("Adaptive Multi-Source Agentic RAG")

    st.divider()

    st.markdown("### Architecture")
    st.markdown("""
    - 🧠 LangGraph Agent
    - 📚 ChromaDB Retrieval
    - 🔀 Hybrid Search
    - 🌐 Tavily Web Search
    - 🤖 Ollama LLM
    - ✔️ Citation Validation
    """)



# -------------------- Main Interface --------------------

st.markdown(
    '<p class="main-title">ResearchIQ</p>',
    unsafe_allow_html=True,
)

st.markdown(
    '<p class="subtitle">Ask questions. Retrieve evidence. Generate grounded research.</p>',
    unsafe_allow_html=True,
)

st.markdown("### Your Research Question")

question = st.text_area(
    "Enter your question",
    placeholder="Example: Explain how Retrieval-Augmented Generation works.",
    height=120,
    max_chars=1000,
    label_visibility="collapsed",
)

run_button = st.button(
    "🚀 Generate Research",
    type="primary",
    use_container_width=True,
)

if run_button:
    if not question.strip() or len(question.strip()) < 5:
        st.warning("Please enter a research question with at least 5 characters.")

    else:
        try:
            with st.spinner(
                 "ResearchIQ is researching your question..."):
                start_time = time.perf_counter()
                result = execute_research(question.strip())
                elapsed_time = time.perf_counter() - start_time
            st.session_state["last_elapsed"] = elapsed_time

            st.session_state["last_result"] = result
            st.session_state["last_question"] = question.strip()

        except Exception as exc:
            st.error(f"Research execution failed: {exc}")

if "last_result" in st.session_state:
    st.divider()

    st.markdown("### Research Results")
    st.caption(st.session_state.get("last_question", ""))

    display_result(st.session_state["last_result"])
