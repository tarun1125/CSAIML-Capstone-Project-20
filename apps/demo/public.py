"""The public page: ask a question, or look at saved examples.

It only talks to the API service, so it holds no model key and no database login.
The older app.py is for a Mac: its live tabs load a local model and use the admin login.

    SERVICE_URL=http://api:8000 SERVICE_API_KEY=... streamlit run apps/demo/public.py
"""

import json
import os
import urllib.error
import urllib.request

import streamlit as st

from curated_examples import CURATED_EXAMPLES

MAX_QUESTION_CHARS = 500
# The address header set by the tunnel in front of this page.
VISITOR_IP_HEADER = os.environ.get("VISITOR_IP_HEADER", "cf-connecting-ip")
SORRY = "Something went wrong on our side. Please try again later."


class AskFailed(RuntimeError):
    """The message can be shown to the visitor."""


def ask(question: str, visitor: str | None) -> dict:
    headers = {"content-type": "application/json", "x-api-key": os.environ["SERVICE_API_KEY"]}
    if visitor:
        headers["x-visitor-ip"] = visitor  # so the rate limit counts visitors, not this page
    request = urllib.request.Request(os.environ["SERVICE_URL"].rstrip("/") + "/query", headers=headers,
                                     data=json.dumps({"question": question}).encode())
    try:
        with urllib.request.urlopen(request, timeout=90) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as exc:
        # These say what the visitor can do. Anything else is ours to fix.
        if exc.code in (400, 429, 503):
            raise AskFailed(json.loads(exc.read())["detail"].capitalize() + ".") from exc
        raise AskFailed(SORRY) from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise AskFailed(SORRY) from exc


def show_answer(answer: dict):
    st.markdown(f"**Database picked:** `{answer['database']}`")
    st.code(answer["query"] or "(no query)", language="python")
    if not answer["safe"]:
        st.warning("This query was not run, because it did not pass the safety check.")
    elif answer["error"]:
        st.warning(answer["error"].capitalize() + ".")
    else:
        if answer["row_count"] is not None:
            st.caption(f"{answer['row_count']} rows" + (", first ones only" if answer["truncated"] else ""))
        st.json(answer["rows"])
    st.caption(f"Written by {answer['model']}" + (", saved from an earlier question" if answer.get("cached") else ""))


def ask_tab():
    st.info("Your question is sent to Groq or, as a backup, to Google Gemini, together with example questions and "
            "field names. Google may use it to improve its products. We also keep the question and the query in "
            "Langfuse, a monitoring service. Do not type anything private. "
            "The answer is written by AI and can be wrong.")
    with st.form("ask"):
        question = st.text_input("Question", max_chars=MAX_QUESTION_CHARS,
                                 placeholder="What is the average horsepower of the cars before 1980?")
        sent = st.form_submit_button("Ask", type="primary")
    if not sent:
        return
    if not question.strip():
        st.warning("Type a question first.")
        return
    try:
        with st.spinner("Writing and running the query..."):
            answer = ask(question, st.context.headers.get(VISITOR_IP_HEADER))
    except AskFailed as exc:
        st.error(str(exc))
        return
    show_answer(answer)


def examples_tab():
    st.caption("Real saved results. These use no model and no database.")
    example = st.selectbox("Example", CURATED_EXAMPLES, format_func=lambda e: e["question"], key="example")
    st.markdown(f"**Database:** `{example['database']}`")
    columns = st.columns(3)
    for column, arm, label in zip(columns, ("baseline", "rag", "finetuned"),
                                  ("Small model alone", "With examples (RAG)", "Fine-tuned")):
        with column:
            st.markdown(f"**{label}** {'✅ right' if example[arm]['execution_accuracy'] else '❌ wrong'}")
            st.code(example[arm]["query"], language="python")
    st.markdown("**Reference answer**")
    st.code(example["gold"]["query"], language="python")


st.set_page_config(page_title="Ask MongoDB in plain English", layout="wide")
st.title("Ask MongoDB in plain English")
st.caption("Turns a question into a MongoDB query and runs it, read-only, on 23 sample databases.")
ask_page, examples_page = st.tabs(["Ask a question", "Saved examples"])
with ask_page:
    ask_tab()
with examples_page:
    examples_tab()
