# Architecture, Third-Party Tools & Python Module Responsibilities

This document complements [REQUIREMENTS_AND_PLAN.md](file:///c:/Users/khani/Documents/Abraham/REQUIREMENTS_AND_PLAN.md) by detailing every **third-party library/service** used in the project and the exact responsibility of **every Python module**.

---

## 1. Third-Party Tools & Libraries

| Package / Tool | Category | What It Does in This Project |
|---|---|---|
| **langgraph** | Orchestration | Defines the stateful multi-agent workflow (`StateGraph`), passes shared `AnalyzerState` across nodes, and executes agents in sequence (`news -> domain -> top_stocks -> corporate_updates -> prediction -> token_tracker`). |
| **langchain / langchain-core** | LLM Abstraction | Provides unified message classes (`SystemMessage`, `HumanMessage`), structured output / JSON parsing helpers, and the base `BaseChatModel` interface so agents remain provider-agnostic. |
| **langchain-google-genai** | LLM Provider (Default) | Connects to Google Gemini models (e.g., `gemini-3.5-flash-lite`) using `GOOGLE_API_KEY` from `.env`, returning both text content and `usage_metadata` (prompt/output/total tokens). |
| **langchain-openai** | LLM Provider (Optional/Fallback) | Connects to OpenAI models (e.g., `gpt-4o-mini`) when `LLM_PROVIDER=openai` or configured as `FALLBACK_LLM_PROVIDER=openai`. |
| **langchain-anthropic** | LLM Provider (Optional/Fallback) | Connects to Anthropic Claude models (e.g., `claude-3-5-sonnet-latest`) when `LLM_PROVIDER=anthropic` or configured as `FALLBACK_LLM_PROVIDER=anthropic`. |
| **python-dotenv** | Config & Security | Loads API keys and runtime configuration from `.env` into process environment variables without hardcoding secrets in Python source code. |
| **pydantic** | Schema & Validation | Enforces strict, typed schemas for news items, domain impacts, corporate updates, stock predictions, and token summaries so LLM outputs are validated before downstream use. |
| **feedparser** | News Ingestion | Parses RSS/Atom feeds from global and Indian news publishers (USA, Europe, Africa, Gulf, Asia, India) and ticker-specific Google News RSS feeds—no API key required. |
| **yfinance** | Market & Corporate Data | Fetches NSE stock data (`SYMBOL.NS`), including latest price, 1D/5D/1M returns, market cap, dividend yield/history, upcoming earnings/calendar events, and recent company news. |
| **pandas** | Tabular Data & CSV I/O | Reads `mystocklist.csv`, enriches/sorts top-10 sector stock lists, appends rows to `latest_stock_list.csv` with consistent columns, and writes prediction CSV reports. |
| **requests** | HTTP Client | Fetches optional NewsAPI articles (when `NEWSAPI_KEY` is provided) and supports HTTP requests with explicit timeouts and safe user-agent headers. |
| **beautifulsoup4** | HTML Cleaning | Strips HTML tags/entities from RSS summaries so LLM prompts receive clean, compact plain text (reducing wasted tokens). |
| **rich** | Terminal UI | Renders readable console panels and tables for agent progress, sector impacts, stock predictions, corporate updates, and the agent-wise token usage report. |

---

## 2. External Data Sources Used

| Source | Cost / Key Needed | Used By | Purpose |
|---|---|---|---|
| **Regional RSS Feeds** (Reuters/BBC/CNBC/AP/Gulf News/AllAfrica/Nikkei/Mint/Economic Times/Moneycontrol/Business Standard) | Free / No key | `data_sources.py` → `news_agent.py` | Latest news for USA, Europe, Africa, Gulf, Asia, and India |
| **NewsAPI** (Optional) | Optional `NEWSAPI_KEY` | `data_sources.py` → `news_agent.py` | Supplements RSS feeds when a key is supplied in `.env` |
| **Google News RSS (Query-based)** | Free / No key | `data_sources.py` → `corporate_updates_agent.py` | Recent company-specific headlines for dividends, AGM/meetings, and quarterly results |
| **Yahoo Finance (`yfinance`)** | Free / No key | `data_sources.py` → `top_stocks_agent.py`, `corporate_updates_agent.py`, `prediction_agent.py` | Live/delayed NSE prices, market caps, dividend data, earnings calendars, and price momentum |
| **Configured LLM Provider API** (Gemini / OpenAI / Anthropic) | Key in `.env` | `llm_client.py` → all LLM agents | News synthesis, domain impact reasoning, corporate event classification, and UP/FALL predictions |

---

## 3. Python Module Responsibilities

### Root Files
| File | Responsibility |
|---|---|
| `main.py` | CLI entry point. Parses arguments (`--dry-run`, `--watchlist`, `--output-csv`, `--include-domain-updates`, `--max-news-per-region`), builds and invokes the LangGraph workflow, prints rich terminal summaries, and saves final reports under `reports/`. |

### Core Package (`src/`)
| File | Responsibility |
|---|---|
| `src/__init__.py` | Marks `src` as a Python package and exposes package metadata. |
| `src/config.py` | Central configuration hub. Loads `.env` via `python-dotenv`, defines retry/timeout constants (`LLM_MAX_RETRIES = 3`, `LLM_TIMEOUT_SECONDS = 300`), file paths (`mystocklist.csv`, `latest_stock_list.csv`, `reports/`), regional RSS feed URLs, and supported business domains. |
| `src/state.py` | Defines all Pydantic schemas (`NewsArticle`, `DomainImpact`, `StockRow`, `CorporateUpdate`, `StockPrediction`, `AgentTokenStats`) and the LangGraph `AnalyzerState` `TypedDict` shared across every graph node. |
| `src/token_tracker.py` | Thread-safe telemetry store for token accounting. Records prompt tokens, completion tokens, total tokens, call counts, retries, failures, timeouts, elapsed time, and model/provider per agent. Generates formatted tables, JSON, and Markdown reports. |
| `src/llm_client.py` | Resilient LangChain LLM wrapper. Instantiates primary and optional fallback chat models with `max_retries=0` and `timeout=300`. Implements exact retry-on-failure policy (up to 3 retries with exponential backoff), hard 5-minute (`300s`) call cancellation via `ThreadPoolExecutor`, fallback switching, JSON extraction/validation helpers, and automatic logging to `TokenTracker`. |
| `src/data_sources.py` | All non-LLM external data access: regional RSS scraping with HTML stripping & deduplication, optional NewsAPI fetcher, curated NSE top-10+ stocks catalog per business domain, `yfinance` market metrics & corporate calendar fetcher, Google News RSS ticker-event fetcher, and CSV helpers for reading `mystocklist.csv` and appending to `latest_stock_list.csv`. |
| `src/graph.py` | Builds and compiles the LangGraph `StateGraph`, wiring all six nodes (`news_agent`, `domain_agent`, `top_stocks_agent`, `corporate_updates_agent`, `prediction_agent`, `token_tracker_agent`) with clean state transitions. |

### Agents Package (`src/agents/`)
| File | Task | Responsibility |
|---|---|---|
| `src/agents/__init__.py` | — | Exports all agent node functions cleanly. |
| `src/agents/news_agent.py` | **Task 1** | Fetches latest news across USA, Europe, Africa, Gulf, Asia, and India via `data_sources.py`, deduplicates headlines, and uses the LLM to synthesize key global and India-specific market themes (with token tracking under `news_agent`). |
| `src/agents/domain_agent.py` | **Task 2** | Feeds synthesized and raw headlines into the LLM to determine impacted business domains/sectors, sentiment (`bullish`/`bearish`/`mixed`/`neutral`), impact score (`1–10`), affected regions, and reasoning. |
| `src/agents/top_stocks_agent.py` | **Task 3** | Takes impacted domains, pulls the top 10 Indian NSE shares for each domain, enriches them with `yfinance` market data (price, market cap, 1D/5D change), optionally lets the LLM add a concise sector-stock relevance note, and **always appends** all rows to `latest_stock_list.csv`. |
| `src/agents/corporate_updates_agent.py` | **Task 5** | Reads stock tickers from `mystocklist.csv` (and optionally top newly-flagged stocks), retrieves `yfinance` calendars/dividends/earnings/news plus Google News RSS corporate headlines, and uses the LLM to classify **dividend notices**, **shareholder/board meetings**, **upcoming quarterly results**, and **results quality (better/worse/inline)**. |
| `src/agents/prediction_agent.py` | **Task 4** | Loads `mystocklist.csv` holdings, combines global/India news, domain sentiment, corporate updates, and price momentum metrics, and uses the LLM to predict **UP** or **FALL** per stock with confidence score, rationale, catalysts, and risks. Saves results to `reports/predictions.csv`. |
| `src/agents/tracker_agent.py` | **Token Tracker** | Reads `TokenTracker` snapshot at the end of the pipeline, builds the agent-wise and total token usage report (including retries, failures, timeouts, and execution time), persists `reports/token_usage_report.json` & `.md`, and attaches the summary to the graph state. |

---

## 4. Resilience Flow Inside `llm_client.py`

```mermaid
flowchart TD
    S["Agent calls invoke_json() / invoke_text()"] --> P["Primary LLM (timeout = 300s, SDK max_retries = 0)"]
    P -->|"Success"| T1["Record tokens in TokenTracker & return"]
    P -->|"Error or Timeout (>300s)"| R{"Retries < 3?"}
    R -->|"Yes (1/3, 2/3, 3/3)"| B["Exponential backoff & record retry"] --> P
    R -->|"No (3 retries exhausted)"| F{"Fallback LLM configured?"}
    F -->|"Yes"| FL["Run Fallback LLM (same 300s timeout & max 3 retries)"]
    FL -->|"Success"| T2["Record tokens in TokenTracker & return"]
    FL -->|"Failed"| E["Record final failure & raise/degrade gracefully"]
    F -->|"No"| E
```

---

## 5. Key Design Decisions & Safeguards
1. **Why disable SDK retries (`max_retries=0`)?** If both the SDK and our wrapper retried 3 times, a single failure could trigger `4 × 4 = 16` API calls. Disabling SDK retries guarantees the user's exact rule: *retry only 3 times, only on failure*.
2. **Why append to `latest_stock_list.csv`?** The requirement specifies top 10 shares per domain should *always be added* to `latest_stock_list.csv`. Each row includes `run_id` and `timestamp_ist` so historical runs stay intact and auditable.
3. **Why support `--dry-run`?** Users can verify RSS news fetching, domain mapping, `latest_stock_list.csv` appending, and `yfinance` corporate updates immediately even before pasting an API key into `.env` (with 0 tokens burned).
4. **Why separate `requirements.txt`, `.env`, and `.gitignore`?** Keeps dependencies reproducible, isolates secrets out of source code, and prevents accidental Git commits of API keys.
