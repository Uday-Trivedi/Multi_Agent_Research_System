# Multi-Agent Research System

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/Framework-LangChain-1C3C3C)
![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4)
![Tavily](https://img.shields.io/badge/Search-Tavily-0F172A)

An automated research assistant that converts a topic into a structured, reviewed research report. Two LangChain agents and two LLM chains work in sequence to search the web, read the most relevant source, write the report, and critique it. A Streamlit interface shows each stage running live.

## Overview

Manual research involves finding sources, reading them, summarising the findings, and checking the quality of the result. This project automates that workflow end to end and adds an independent review step at the end.

The user enters a topic. The system returns:

- A structured report with an introduction, key findings, a conclusion, and sources
- A critic review with a score out of 10, strengths, areas to improve, and a one-line verdict
- The raw search results and scraped source content, for transparency

## Demo

**Figure 1. Pipeline status and run summary.** Each stage reports its state and execution time. The summary shows total time, report length, and stages completed.

![Pipeline overview](assets/demo-overview.png)

**Figure 2. Generated report.** The report tab renders the Writer Chain output, with the critic review, search results, and scraped source available in separate tabs.

![Generated report](assets/demo-report.png)

## Architecture

![Architecture diagram](Architecture_Diagram.png)

*Figure 3. High-level system flow. In the implementation, the agents are built with LangChain's `create_agent`, and the Critic Chain reviews the report produced by the Writer Chain, so the two chains run one after the other.*

The pipeline is sequential. Each stage writes its output to a shared `state` dictionary, and later stages read from it.

| Stage | Component | Type | Input | Output (`state` key) |
|-------|-----------|------|-------|----------------------|
| 1 | Search Agent | Agent with the `web_search` tool (Tavily) | Research topic | `search_results` |
| 2 | Reader Agent | Agent with the `scrape_url` tool | First 800 characters of the search results | `scraped_content` |
| 3 | Writer Chain | Prompt, LLM, output parser | Topic, search results, scraped content | `report` |
| 4 | Critic Chain | Prompt, LLM, output parser | Generated report | `feedback` |

**Data flow**

1. The Search Agent calls the Tavily API and retrieves up to five results, each with a title, URL, and a 300-character snippet.
2. The Reader Agent selects the most relevant URL from the search output and scrapes it. Scripts, styles, navigation, and footers are removed, and the first 3,000 characters of clean text are returned.
3. The Writer Chain combines the search results and scraped content and produces a report with an Introduction, Key Findings (minimum three points), Conclusion, and Sources.
4. The Critic Chain evaluates the report and returns a score, strengths, areas to improve, and a one-line verdict.

## Features

- End-to-end research workflow from a single topic input
- Tool-using agents for live web search and page scraping
- Prompt-based chains for report writing and critique
- Live pipeline status with per-stage execution time
- Run summary showing total time, report length, URLs found, and stages completed
- Tabbed results: report, critic review, search results, scraped source
- Download options for the report (Markdown) and the full run (JSON)
- Session history of recent runs and one-click example topics
- Clear error messages that identify the stage that failed
- Agents are cached across runs to avoid rebuilding them on every request
- The pipeline also runs from the command line without the UI

## Tech Stack

| Layer | Technology | Purpose |
|-------|------------|---------|
| Language | Python | Core implementation |
| LLM | Google Gemini via `langchain-google-genai` (`gemini-3.5-flash`, temperature 0) | Reasoning, writing, and review |
| Orchestration | LangChain (`create_agent`, LCEL chains) | Agents, prompts, and chaining |
| Web search | Tavily API (`tavily-python`) | Recent and reliable sources |
| Web scraping | `requests`, `BeautifulSoup4` | Extracting clean page text |
| Interface | Streamlit | Interactive web UI |
| Configuration | `python-dotenv` | API key management |

## Project Structure

```
Multi_Agent_System/
├── app.py                     # Streamlit user interface
├── pipeline.py                # Sequential orchestration for command-line use
├── agents.py                  # Search Agent, Reader Agent, Writer Chain, Critic Chain
├── tools.py                   # web_search (Tavily) and scrape_url (BeautifulSoup) tools
├── requirements.txt           # Python dependencies
├── Architecture_Diagram.png   # System architecture diagram
├── README.md
├── .env                       # API keys (not committed)
├── .gitignore
├── .streamlit/
│   └── config.toml            # Streamlit theme
└── assets/
    ├── demo-overview.png      # Demo screenshot: pipeline status
    └── demo-report.png        # Demo screenshot: generated report
```

## Getting Started

### Prerequisites

- Python 3.10 or higher
- A [Tavily](https://app.tavily.com) API key
- A [Google AI Studio](https://aistudio.google.com) API key for Gemini

### Installation

```bash
git clone https://github.com/Uday-Trivedi/Multi_Agent_System.git
cd Multi_Agent_System

python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```env
TAVILY_API_KEY=your_tavily_api_key
GOOGLE_API_KEY=your_google_api_key
```

The `.env` file contains secrets and must be listed in `.gitignore`. Do not commit it.

### Run the web interface

```bash
streamlit run app.py
```

The application opens at `http://localhost:8501`.

### Run from the command line

```bash
python pipeline.py
```

Enter a topic when prompted. The output of each stage is printed to the terminal.

## Usage

1. Enter a research topic, or select one of the example topics in the sidebar.
2. Select **Run research**.
3. Watch the four stages complete in the Pipeline status panel.
4. Review the report, the critic feedback, and the supporting search and scraped content in the result tabs.
5. Download the report or the full run if required.

## Configuration Reference

| Parameter | Value | Location |
|-----------|-------|----------|
| Model | `gemini-3.5-flash` | `agents.py` |
| Temperature | `0` | `agents.py` |
| Search results per query | `5` | `tools.py` |
| Snippet length | `300` characters | `tools.py` |
| Scrape timeout | `8` seconds | `tools.py` |
| Scraped text limit | `3000` characters | `tools.py` |
| Search context passed to Reader Agent | `800` characters | `pipeline.py`, `app.py` |
| Runs kept in session history | `10` | `app.py` |

## Design Decisions

- **Agents for tool use, chains for text generation.** Searching and scraping need the model to decide when and how to call a tool, so they are agents. Writing and reviewing are fixed prompt-to-text transformations, so they are simple chains (`prompt | llm | StrOutputParser()`).
- **`create_agent` instead of `create_react_agent`.** Tool schemas are sent through the model API's native tool-calling interface instead of being embedded in the prompt text, and the agent loop runs on LangGraph.
- **Shared state dictionary.** Each stage stores its output under a named key, which keeps the data flow explicit and easy to debug.
- **Bounded inputs.** Snippets, scraped text, and the context passed between stages are truncated to control token usage and latency.
- **Defensive scraping.** The scraper uses a request timeout and returns an error message instead of raising, so a failed page does not crash the pipeline.
- **Temperature set to 0.** This reduces variation between runs for the same topic.

## Limitations and Future Work

- The Reader Agent scrapes a single URL, so depth depends on one source. Scraping several URLs in parallel would improve coverage.
- The scraper does not execute JavaScript, so pages that render content dynamically may return little text.
- The Critic Chain reviews the report but its feedback is not passed back to the Writer Chain. An iterative revise-until-threshold loop is a natural extension.
- The critic is an LLM judgement and does not verify claims against sources. Automated citation checking would improve reliability.
- Stages run sequentially, and a typical run takes about a minute.
- Run history is kept only for the current browser session. Persistent storage would allow reports to be revisited later.
- Possible deployment targets are Streamlit Community Cloud or a Docker container.

## Troubleshooting

| Issue | Likely cause and fix |
|-------|----------------------|
| A stage fails with an authentication error | The API key is missing or incorrect. Check `TAVILY_API_KEY` and `GOOGLE_API_KEY` in `.env`. |
| `ModuleNotFoundError` | The virtual environment is not active, or dependencies are not installed. Run `pip install -r requirements.txt`. |
| Scraped content is empty or shows an error message | The site blocked the request, timed out, or relies on JavaScript. Try a different topic or source. |
| Requests fail with rate-limit errors | The API quota has been reached. Wait and retry, or check the plan limits for the service. |

## Author

**Uday Trivedi**
Integrated M.Tech (Software Engineering), VIT Chennai

- LinkedIn: [linkedin.com/in/udaytrivedi-2b62a7293](https://www.linkedin.com/in/udaytrivedi-2b62a7293)
- GitHub: [github.com/Uday-Trivedi](https://github.com/Uday-Trivedi)