
from __future__ import annotations

import html
import json
import re
import time
import traceback
from datetime import datetime

import streamlit as st

st.set_page_config(
    page_title="Multi-Agent Research System",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    from agents import (
        build_reader_agent,
        build_search_agent,
        critic_chain,
        writer_chain,
    )
except Exception as exc:
    st.error(
        "Could not load agents.py. Check that dependencies are installed and "
        f"your .env keys are set.\n\n{exc}"
    )
    st.stop()


READER_CONTEXT_CHARS = 800
MAX_HISTORY = 10

STAGES = [
    {"key": "search", "name": "Search Agent", "desc": "Finds recent sources on the web"},
    {"key": "reader", "name": "Reader Agent", "desc": "Picks the best result and scrapes the page"},
    {"key": "writer", "name": "Writer Chain", "desc": "Drafts the research report"},
    {"key": "critic", "name": "Critic Chain", "desc": "Reviews the report and gives feedback"},
]
STAGE_NAMES = {s["key"]: s["name"] for s in STAGES}

EXAMPLES = [
    "Recent advances in small language models for on-device inference",
    "Current state of solid-state battery commercialisation",
    "How retrieval-augmented generation is used in enterprise search",
    "India's semiconductor manufacturing incentives and progress",
]

URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');
:root {
  --paper: #F4F5F7;
  --surface: #FFFFFF;
  --line: #DCE0E6;
  --line-strong: #C3C9D2;
  --ink: #1A2330;
  --muted: #667085;
  --accent: #1B5E7B;
  --ok: #2E7D4F;
  --err: #B3261E;
  --sans: 'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, sans-serif;
  --serif: 'Source Serif 4', Georgia, 'Times New Roman', serif;
}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-family: var(--sans); }
.stApp { background: var(--paper); color: var(--ink); }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1120px; padding-top: 2.5rem; padding-bottom: 4rem; }

/* Page header */
.app-title { font-size: 1.65rem; font-weight: 600; letter-spacing: -0.015em; line-height: 1.2; margin: 0; }
.app-sub { color: var(--muted); font-size: 0.95rem; line-height: 1.5; max-width: 62ch; margin: 0.35rem 0 1.75rem; }
.group-label { font-size: 0.9rem; font-weight: 600; margin: 1.75rem 0 0.6rem; }
.field-label { font-size: 0.85rem; font-weight: 500; margin-bottom: 0.35rem; }
.field-hint { font-size: 0.82rem; color: var(--muted); padding-top: 0.6rem; }

/* Input form */
[data-testid="stForm"] { background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 1.1rem 1.25rem 1rem; }
.stTextInput [data-baseweb="input"] { background: #fff; border: 1px solid var(--line-strong); border-radius: 4px; }
.stTextInput [data-baseweb="input"]:focus-within { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(27, 94, 123, 0.18); }
.stTextInput input { font-size: 0.95rem; padding: 0.65rem 0.8rem; }
.stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {
  border-radius: 4px; font-weight: 500; font-size: 0.88rem; padding: 0.5rem 1rem; box-shadow: none;
}

/* Sidebar */
[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--line); }
.sb-head { font-size: 0.82rem; font-weight: 600; margin: 1.4rem 0 0.5rem; }
.sb-head.first { margin-top: 0.4rem; }
.sb-empty { font-size: 0.84rem; color: var(--muted); }
.sb-steps { margin: 0; padding: 0; list-style: none; }
.sb-steps li { display: flex; gap: 0.7rem; padding: 0.5rem 0; font-size: 0.84rem; line-height: 1.4; border-bottom: 1px solid var(--line); }
.sb-steps li:last-child { border-bottom: 0; }
.sb-steps b { display: block; font-weight: 600; }
.sb-steps .d { display: block; color: var(--muted); }
.sb-n { color: var(--muted); min-width: 0.9rem; font-variant-numeric: tabular-nums; }
[data-testid="stSidebar"] .stButton { width: 100%; }
[data-testid="stSidebar"] .stButton button {
  width: 100%; height: auto; min-height: 0; justify-content: flex-start; text-align: left;
  background: transparent; border: 1px solid transparent; color: var(--ink);
  padding: 0.4rem 0.5rem; font-weight: 400; font-size: 0.84rem; line-height: 1.35;
}
[data-testid="stSidebar"] .stButton button:hover { background: var(--paper); border-color: var(--line); color: var(--ink); }
[data-testid="stSidebar"] .stButton button p { text-align: left; white-space: normal; font-size: 0.84rem; }

/* Pipeline status strip */
.pipeline { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); background: var(--surface); border: 1px solid var(--line); border-radius: 6px; overflow: hidden; }
.step { padding: 0.9rem 1.05rem 1rem; border-top: 3px solid var(--line); border-right: 1px solid var(--line); }
.step:last-child { border-right: 0; }
.step.running { border-top-color: var(--accent); background: #F7FAFC; }
.step.done { border-top-color: var(--ok); }
.step.failed { border-top-color: var(--err); }
.step-head { display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.35rem; }
.step-n { flex: none; width: 1.25rem; height: 1.25rem; border-radius: 50%; border: 1px solid var(--line-strong); color: var(--muted);
  font-size: 0.72rem; font-weight: 500; display: flex; align-items: center; justify-content: center; font-variant-numeric: tabular-nums; }
.step.running .step-n { border-color: var(--accent); color: var(--accent); }
.step.failed .step-n { background: var(--err); border-color: var(--err); color: #fff; }
.step.done .step-n { background: var(--ok); border-color: var(--ok); font-size: 0; }
.step.done .step-n::after { content: ""; display: block; width: 4px; height: 8px; margin-top: -2px;
  border: solid #fff; border-width: 0 1.6px 1.6px 0; transform: rotate(45deg); }
.step-name { font-size: 0.92rem; font-weight: 600; }
.step-desc { font-size: 0.82rem; color: var(--muted); line-height: 1.4; min-height: 2.4em; }
.step-status { margin-top: 0.7rem; font-size: 0.82rem; color: var(--muted); display: flex; align-items: center; gap: 0.45rem; font-variant-numeric: tabular-nums; }
.step.running .step-status { color: var(--accent); font-weight: 500; }
.step.done .step-status { color: var(--ok); }
.step.failed .step-status { color: var(--err); font-weight: 500; }
.pulse { width: 7px; height: 7px; border-radius: 50%; background: var(--accent); animation: pulse 1.1s ease-in-out infinite; }
@keyframes pulse { 0%, 100% { opacity: 0.25; } 50% { opacity: 1; } }
@media (prefers-reduced-motion: reduce) { .pulse { animation: none; } }

/* Results */
.result-topic { font-size: 1.2rem; font-weight: 600; letter-spacing: -0.01em; margin: 2.25rem 0 0; }
.result-meta { font-size: 0.84rem; color: var(--muted); margin-top: 0.2rem; }
.summary { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); background: var(--surface); border: 1px solid var(--line); border-radius: 6px; margin: 1rem 0 1.5rem; }
.summary > div { padding: 0.8rem 1.05rem; border-right: 1px solid var(--line); }
.summary > div:last-child { border-right: 0; }
.s-label { font-size: 0.8rem; color: var(--muted); }
.s-value { font-size: 1.25rem; font-weight: 600; margin-top: 0.1rem; font-variant-numeric: tabular-nums; }
.empty { background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 1.4rem 1.5rem; margin-top: 1.75rem; font-size: 0.92rem; color: var(--muted); line-height: 1.55; }
.empty b { color: var(--ink); font-weight: 600; display: block; margin-bottom: 0.15rem; }

/* Tabs and document text */
.stTabs [data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { height: auto; padding: 0.6rem 0; background: transparent; font-size: 0.9rem; font-weight: 500; color: var(--muted); }
.stTabs [aria-selected="true"] { color: var(--accent); }
[data-testid="stVerticalBlockBorderWrapper"] { background: var(--surface); border-radius: 6px; }
.stApp .stTabs [data-testid="stMarkdown"] p,
.stApp .stTabs [data-testid="stMarkdown"] li { font-family: var(--serif); font-size: 1.02rem; line-height: 1.7; max-width: 74ch; }
.stApp .stTabs [data-testid="stMarkdown"] h1,
.stApp .stTabs [data-testid="stMarkdown"] h2,
.stApp .stTabs [data-testid="stMarkdown"] h3,
.stApp .stTabs [data-testid="stMarkdown"] h4 { font-family: var(--sans); font-weight: 600; letter-spacing: -0.01em; }
.stApp .stTabs [data-testid="stMarkdown"] h1 { font-size: 1.5rem; }
.stApp .stTabs [data-testid="stMarkdown"] h2 { font-size: 1.2rem; }
.stApp .stTabs [data-testid="stMarkdown"] h3 { font-size: 1.05rem; }

@media (max-width: 860px) {
  .pipeline, .summary { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .step, .summary > div { border-bottom: 1px solid var(--line); }
}
</style>
"""


def esc(value) -> str:
    return html.escape(str(value))


def as_text(content) -> str:
    """Normalise agent/chain output (str, message object or content blocks) to text."""
    content = getattr(content, "content", content)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(p for p in parts if p)
    return str(content)


def extract_urls(text: str) -> list[str]:
    seen, urls = set(), []
    for url in URL_RE.findall(text or ""):
        url = url.rstrip(".,;:")
        if url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50] or "research-report"


def tracker_html(status: dict, timings: dict) -> str:
    cells = []
    for index, stage in enumerate(STAGES, start=1):
        key = stage["key"]
        state = status.get(key, "pending")
        elapsed = timings.get(key, 0.0)
        if state == "running":
            line = '<span class="pulse"></span>Running'
        elif state == "done":
            line = f"Done in {elapsed:.1f} s"
        elif state == "failed":
            line = f"Failed after {elapsed:.1f} s"
        else:
            line = "Waiting"
        cells.append(
            f'<div class="step {state}">'
            f'<div class="step-head"><span class="step-n">{index}</span>'
            f'<span class="step-name">{stage["name"]}</span></div>'
            f'<div class="step-desc">{stage["desc"]}</div>'
            f'<div class="step-status">{line}</div>'
            "</div>"
        )
    return f'<div class="pipeline">{"".join(cells)}</div>'


def static_tracker(result: dict | None) -> str:
    if not result:
        return tracker_html({}, {})
    return tracker_html({s["key"]: "done" for s in STAGES}, result["timings"])


def summary_html(items: list[tuple[str, str]]) -> str:
    cells = "".join(
        f'<div><div class="s-label">{esc(label)}</div><div class="s-value">{esc(value)}</div></div>'
        for label, value in items
    )
    return f'<div class="summary">{cells}</div>'


# --------------------------------------------------------------------------
# Pipeline execution (mirrors pipeline.py)
# --------------------------------------------------------------------------

class StageError(Exception):
    def __init__(self, key: str, original: Exception):
        super().__init__(str(original))
        self.key = key
        self.original = original


@st.cache_resource(show_spinner=False)
def get_agents():
    return build_search_agent(), build_reader_agent()


def run_pipeline(topic: str, placeholder) -> dict:
    status: dict[str, str] = {}
    timings: dict[str, float] = {}
    state: dict[str, str] = {}

    def draw():
        placeholder.markdown(tracker_html(status, timings), unsafe_allow_html=True)

    def run_stage(key: str, fn):
        status[key] = "running"
        draw()
        started = time.perf_counter()
        try:
            output = fn()
        except Exception as exc:
            timings[key] = time.perf_counter() - started
            status[key] = "failed"
            draw()
            raise StageError(key, exc) from exc
        timings[key] = time.perf_counter() - started
        status[key] = "done"
        draw()
        return output

    def do_search() -> str:
        search_agent, _ = get_agents()
        out = search_agent.invoke({
            "messages": [("user", f"Find recent, reliable and detailed information about the topic '{topic}'")]
        })
        return as_text(out["messages"][-1])

    def do_read() -> str:
        _, reader_agent = get_agents()
        out = reader_agent.invoke({
            "messages": [("user",
                f"Based on the following search results about '{topic}', "
                f"pick the most relevant URL and scrape it for deeper content.\n\n"
                f"Search Results:\n{state['search_results'][:READER_CONTEXT_CHARS]}"
            )]
        })
        return as_text(out["messages"][-1])

    def do_write() -> str:
        research = (
            f"SEARCH RESULTS: \n {state['search_results']}\n\n"
            f"DETAILED SCRAPED CONTENT: \n {state['scraped_content']}"
        )
        return as_text(writer_chain.invoke({"topic": topic, "research": research}))

    def do_critique() -> str:
        return as_text(critic_chain.invoke({"report": state["report"]}))

    draw()
    state["search_results"] = run_stage("search", do_search)
    state["scraped_content"] = run_stage("reader", do_read)
    state["report"] = run_stage("writer", do_write)
    state["feedback"] = run_stage("critic", do_critique)

    return {
        "id": time.time_ns(),
        "topic": topic,
        "created": datetime.now().strftime("%d %b %Y, %H:%M"),
        "state": state,
        "timings": timings,
    }


def init_state():
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("history", [])


def queue_topic(topic: str):
    st.session_state["topic_input"] = topic
    st.session_state["queued_topic"] = topic


def load_run(run_id: int):
    for run in st.session_state["history"]:
        if run["id"] == run_id:
            st.session_state["result"] = run
            st.session_state["topic_input"] = run["topic"]
            break


def clear_history():
    st.session_state["history"] = []



def render_sidebar():
    steps = "".join(
        f'<li><span class="sb-n">{i}</span><div><b>{s["name"]}</b><span class="d">{s["desc"]}</span></div></li>'
        for i, s in enumerate(STAGES, start=1)
    )
    with st.sidebar:
        st.markdown(
            f'<div class="sb-head first">How it works</div><ul class="sb-steps">{steps}</ul>'
            '<div class="sb-head">Example topics</div>',
            unsafe_allow_html=True,
        )
        for i, topic in enumerate(EXAMPLES):
            st.button(topic, key=f"example_{i}", on_click=queue_topic, args=(topic,))
        return st.container()


def render_history(box):
    history = st.session_state["history"]
    with box:
        st.markdown('<div class="sb-head">History</div>', unsafe_allow_html=True)
        if not history:
            st.markdown('<div class="sb-empty">Completed runs appear here.</div>', unsafe_allow_html=True)
            return
        for run in history:
            label = run["topic"] if len(run["topic"]) <= 60 else run["topic"][:57] + "..."
            st.button(label, key=f"run_{run['id']}", on_click=load_run, args=(run["id"],))
        st.button("Clear history", key="clear_history", on_click=clear_history)


def render_results(res: dict):
    state = res["state"]
    urls = extract_urls(state["search_results"])
    words = len(state["report"].split())
    total = sum(res["timings"].values())
    slug = slugify(res["topic"])

    st.markdown(
        f'<div class="result-topic">{esc(res["topic"])}</div>'
        f'<div class="result-meta">Generated {esc(res["created"])}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        summary_html([
            ("Total time", f"{total:.1f} s"),
            ("Report length", f"{words:,} words"),
            ("URLs in search output", str(len(urls))),
            ("Stages completed", f"{len(res['timings'])} of {len(STAGES)}"),
        ]),
        unsafe_allow_html=True,
    )

    tab_report, tab_review, tab_search, tab_source = st.tabs(
        ["Report", "Critic review", "Search results", "Scraped source"]
    )

    with tab_report:
        export_md = f"# {res['topic']}\n\n{state['report']}\n"
        export_json = json.dumps(
            {"topic": res["topic"], "created": res["created"], "timings": res["timings"], **state},
            indent=2,
        )
        left, right, _ = st.columns([1.2, 1.2, 3])
        left.download_button(
            "Download report (.md)", data=export_md, file_name=f"{slug}.md",
            mime="text/markdown", key=f"dl_md_{res['id']}",
        )
        right.download_button(
            "Download full run (.json)", data=export_json, file_name=f"{slug}.json",
            mime="application/json", key=f"dl_json_{res['id']}",
        )
        with st.container(border=True):
            st.markdown(state["report"])

    with tab_review:
        with st.container(border=True):
            st.markdown(state["feedback"])

    with tab_search:
        if urls:
            st.markdown("**URLs found in the search output**")
            st.markdown("\n".join(f"{i}. [{u}]({u})" for i, u in enumerate(urls, start=1)))
        st.markdown("**Search Agent output**")
        with st.container(height=420, border=True):
            st.markdown(state["search_results"])

    with tab_source:
        st.markdown("**Content scraped by the Reader Agent**")
        with st.container(height=520, border=True):
            st.markdown(state["scraped_content"])


def render_empty_state():
    st.markdown(
        '<div class="empty"><b>No report yet</b>'
        "Enter a topic above and select Run research. Each completed run is kept in "
        "History in the sidebar for the rest of this session.</div>",
        unsafe_allow_html=True,
    )


init_state()
st.markdown(CSS, unsafe_allow_html=True)
history_box = render_sidebar()

st.markdown(
    '<div class="app-title">Multi-Agent Research System</div>'
    '<div class="app-sub">Enter a topic. Four agents search the web, read the best source, '
    "write a report, and review it.</div>",
    unsafe_allow_html=True,
)

run_topic = st.session_state.pop("queued_topic", None)

with st.form("research_form"):
    st.markdown('<div class="field-label">Research topic</div>', unsafe_allow_html=True)
    topic_value = st.text_input(
        "Research topic",
        key="topic_input",
        label_visibility="collapsed",
        placeholder="For example: Recent advances in small language models",
    )
    col_button, col_hint = st.columns([1, 4])
    submitted = col_button.form_submit_button("Run research", type="primary")
    col_hint.markdown(
        '<div class="field-hint">Runs the four stages in sequence.</div>',
        unsafe_allow_html=True,
    )

if submitted:
    if topic_value.strip():
        run_topic = topic_value.strip()
    else:
        st.warning("Enter a research topic to continue.")

st.markdown('<div class="group-label">Pipeline status</div>', unsafe_allow_html=True)
tracker_slot = st.empty()

if run_topic:
    st.session_state["result"] = None
    try:
        result = run_pipeline(run_topic, tracker_slot)
    except StageError as err:
        st.error(
            f"{STAGE_NAMES[err.key]} failed: {err.original}\n\n"
            "Check your API keys in .env and your network connection, then run it again."
        )
        with st.expander("Technical details"):
            st.code(traceback.format_exc())
    else:
        st.session_state["result"] = result
        st.session_state["history"] = ([result] + st.session_state["history"])[:MAX_HISTORY]
else:
    tracker_slot.markdown(static_tracker(st.session_state["result"]), unsafe_allow_html=True)

current = st.session_state["result"]
if current:
    render_results(current)
elif not run_topic:
    render_empty_state()

render_history(history_box)