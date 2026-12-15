"""Part E4: the care console. Run with:  streamlit run app.py

Offline: the retrieval and the language model are the stand-ins in rag.py and mock_llm.py.
No key and no network are needed, and nothing here creates or records a public address.
"""
import html
import json

import pandas as pd
import streamlit as st

import rag
from guards import guard
from mock_llm import FALLBACK, REFUSAL

# Styling only. System fonts and inline CSS, so the console stays fully offline.
STYLE = """
<style>
:root {
    --red: #E40000; --red-dark: #B80000; --red-tint: #FFF1F1;
    --ink: #1F2328; --muted: #626A73; --line: #E7E3E3; --paper: #FAF8F8;
}
.stApp { background: var(--paper); color: var(--ink);
    font-family: "Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif; }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 880px; padding-top: 3.5rem; padding-bottom: 3rem; }

/* Header: a solid red band, the one strong element on the page */
.st-key-brand { background: var(--red); border-radius: 14px; padding: 1.1rem 1.4rem;
    box-shadow: 0 6px 18px rgba(184, 0, 0, .18); }
.st-key-brand h1 { color: #FFF; font-size: 1.55rem; font-weight: 750; padding: 0;
    letter-spacing: .02em; line-height: 1.25; }
.brand-row { display: flex; flex-wrap: wrap; gap: .6rem; align-items: center;
    justify-content: space-between; color: #FFF; }
.pill { background: #FFF; color: var(--red-dark); border-radius: 999px;
    padding: .25rem .75rem; font-size: .8rem; font-weight: 600; white-space: nowrap; }
.dot { display: inline-block; width: 8px; height: 8px; margin-right: .4rem;
    border-radius: 50%; background: var(--red); }

.welcome h2 { color: var(--ink); font-size: 1.2rem; font-weight: 650; padding: .4rem 0 .2rem; }
.welcome p { color: var(--muted); max-width: 66ch; margin: 0; }

/* Cards */
.st-key-ask_card, .st-key-conversation { background: #FFF; border: 1px solid var(--line);
    border-radius: 14px; padding: 1.2rem 1.3rem; box-shadow: 0 2px 10px rgba(31, 35, 40, .05); }

/* Input label and buttons. The text box itself keeps Streamlit's own styling. */
[data-testid="stTextInput"] label p { color: var(--ink); font-weight: 600; }
.st-key-ask button { background: var(--red); border: 1px solid var(--red); color: #FFF;
    border-radius: 10px; padding: .5rem 1.4rem; }
.st-key-ask button:hover, .st-key-ask button:active { background: var(--red-dark);
    border-color: var(--red-dark); color: #FFF; }
.st-key-ask button p { color: #FFF; font-weight: 650; }
.st-key-ask button:focus-visible, .st-key-clear button:focus-visible {
    outline: 3px solid var(--ink); outline-offset: 2px; }

/* Conversation */
.section { color: var(--ink); font-weight: 650; margin: 0; }
.empty { color: var(--muted); text-align: center; padding: 1.2rem .5rem; margin: 0; }
.question { margin-left: auto; width: fit-content; max-width: 85%; background: var(--red-tint);
    border: 1px solid #F6D0D0; border-radius: 14px 14px 4px 14px; padding: .65rem .9rem;
    color: var(--ink); overflow-wrap: anywhere; }
[data-testid="stAlertContainer"] { border-radius: 10px; }
[data-testid="stAlertContainer"] p { color: var(--ink); }

/* Sidebar */
[data-testid="stSidebar"] { background: #FFF; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] p { color: var(--ink); overflow-wrap: anywhere; }
[data-testid="stSidebar"] hr { margin: .6rem 0; border-color: var(--line); }
.side-brand { border-left: 4px solid var(--red); padding-left: .7rem; line-height: 1.35; }
.side-brand strong { color: var(--red-dark); font-size: .98rem; }
.side-brand span { color: var(--muted); font-size: .82rem; }
.status { background: var(--paper); border: 1px solid var(--line); border-radius: 10px;
    padding: .7rem .85rem; font-size: .86rem; }
.status div { display: flex; justify-content: space-between; gap: .5rem; padding: .12rem 0; }
.status span { color: var(--muted); }
.st-key-clear button { background: #FFF; border: 1px solid var(--red); border-radius: 10px; }
.st-key-clear button p { color: var(--red-dark); }
.st-key-clear button:hover { background: var(--red-tint); border-color: var(--red-dark); }
.st-key-clear button:disabled { border-color: var(--line); background: #FFF; }
.st-key-clear button:disabled p { color: #9AA0A6; }

@media (max-width: 640px) {
    .st-key-brand h1 { font-size: 1.25rem; }
    .question { max-width: 100%; }
}
</style>
"""


@st.cache_resource(show_spinner="Loading the help-centre articles...")
def load_store():
    """Build the chunk store once, with the configuration that rag.py selected."""
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        config = json.load(f)
    articles = pd.read_csv("data/kb_articles.csv", keep_default_na=False)
    return rag.Store(articles, config["strategy"]), config


def clear_history():
    """Empty the question history (runs before the page redraws)."""
    st.session_state.history = []


def render_header():
    with st.container(key="brand"):
        st.title("AIRTEL CARE INTELLIGENCE", anchor=False)
        st.markdown(
            '<div class="brand-row"><span>Intelligent Customer Support Assistant</span>'
            '<span class="pill"><span class="dot"></span>Local · Offline</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="welcome"><h2>Welcome to the care desk</h2>'
        "<p>Ask about plans, billing, refunds, roaming, SIM replacement or fibre service. "
        "Answers come from the help-centre articles.</p></div>",
        unsafe_allow_html=True,
    )


def render_sidebar_top(store, config):
    st.sidebar.markdown(
        '<div class="side-brand"><strong>AIRTEL CARE INTELLIGENCE</strong><br>'
        "<span>Intelligent Customer Support Assistant</span></div>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("**:material/monitor_heart: System status**")
    rows = (
        ("Mode", "Local · Offline"),
        ("Knowledge chunks", len(store.chunks)),
        ("Retrieval", "%s, k = %s" % (config["strategy"], config["k"])),
        ("Similarity threshold", "%.2f" % config["threshold"]),
    )
    st.sidebar.markdown(
        '<div class="status">%s</div>' % "".join(
            "<div><span>%s</span><b>%s</b></div>" % (label, html.escape(str(value)))
            for label, value in rows
        ),
        unsafe_allow_html=True,
    )
    st.sidebar.divider()


def render_sidebar_history():
    st.sidebar.markdown("**:material/history: Question history**")
    st.sidebar.button(
        "Clear chat history",
        key="clear",
        icon=":material/delete:",
        on_click=clear_history,
        disabled=not st.session_state.history,
    )
    if not st.session_state.history:
        st.sidebar.caption("No questions yet.")
    for entry in st.session_state.history:
        st.sidebar.markdown("%s  \n*%s*" % (entry["question"] or "(empty)", entry["outcome"]))
        st.sidebar.divider()


def main():
    st.set_page_config(page_title="Airtel Care Intelligence", page_icon="📡", layout="centered")
    st.markdown(STYLE, unsafe_allow_html=True)
    render_header()
    if "history" not in st.session_state:
        st.session_state.history = []

    store, config = load_store()

    with st.container(key="ask_card"):
        question = st.text_input(
            "Ask the care desk",
            key="question",
            placeholder="What is the early closure fee on a two year contract?",
        )
        asked = st.button("Ask Assistant", key="ask", icon=":material/send:")

    with st.container(key="conversation"):
        st.markdown('<p class="section">Conversation</p>', unsafe_allow_html=True)
        if asked:
            # Escaped, because this is customer text placed inside HTML.
            st.markdown(
                '<div class="question">%s</div>' % html.escape(question or "(empty)"),
                unsafe_allow_html=True,
            )
            decision = guard(question)
            if decision != "allow":
                st.warning("Blocked: " + decision)
                outcome = "blocked (%s)" % decision
            else:
                with st.spinner("Checking the help-centre articles..."):
                    answer = rag.answer(store, question, config["k"], config["threshold"])
                if answer in (FALLBACK, REFUSAL):
                    st.error(answer)
                    outcome = "no answer"
                else:
                    st.success(answer)
                    outcome = "answered"
            st.session_state.history.append({"question": question, "outcome": outcome})
        else:
            st.markdown(
                '<p class="empty">Type a question above and select Ask Assistant '
                "to see the reply here.</p>",
                unsafe_allow_html=True,
            )

    # Drawn after the question is processed, so the newest entry is already listed.
    render_sidebar_top(store, config)
    render_sidebar_history()


main()