# Indian Stock Market Sentiment Analyzer — Requirements & Implementation Plan

## 1. Project Overview
The **Indian Stock Market Sentiment Analyzer** is a multi-agent AI system built with **LangGraph** and **LangChain**. It gathers global and Indian financial news, identifies impacted business domains/sectors, curates the top 10 Indian shares per impacted domain into `latest_stock_list.csv`, monitors corporate updates (dividends, shareholder/board meetings, upcoming and reported quarterly results), predicts **UP** or **FALL** movements for a user's personal watchlist (`mystocklist.csv`), and tracks exact **token usage** per agent and in total.

---

## 2. Functional Requirements

| ID | Requirement | Input | Output |
|---|---|---|---|
| **FR-1** | **Task 1 — Global & Indian News Agent**: Collect the latest news across **USA, Europe, Africa, Gulf (Middle East), Asia, and specifically India**, with India weighted for domestic relevance. | Regional RSS feeds (optional NewsAPI/GNews if configured) | Normalized, deduplicated news items + concise regional & India macro summary |
| **FR-2** | **Task 2 — Domain/Business Impact Agent**: Analyze collected news and decide which business domains/categories (e.g., IT, Banking & Finance, Oil & Gas, Auto, Pharma, FMCG, Metals, Infrastructure, Defence, Power, Telecom, Real Estate, Chemicals, Aviation & Logistics, Renewables) are impacted, with sentiment (`bullish`, `bearish`, `mixed`, `neutral`), impact score (`1–10`), and rationale. | News items & regional summary from Task 1 | Structured list of impacted domains with sentiment, catalysts, and impact scores |
| **FR-3** | **Task 3 — Top 10 Shares Agent**: For each impacted domain, fetch the **top 10 Indian equity shares** (NSE tickers) enriched with live market data (where reachable) and **always append** them to `latest_stock_list.csv` with timestamp, run ID, domain, sentiment, rank, and price/market metrics. | Impacted domains from Task 2 | Updated `latest_stock_list.csv` (append-only audit trail) + in-memory top-stocks mapping |
| **FR-4** | **Task 4 — Portfolio Prediction Agent**: Read `mystocklist.csv` and predict whether each stock will go **UP** or **FALL** based on global/India news, impacted domain sentiment, corporate updates, and recent price context. | `mystocklist.csv` + outputs of Tasks 1, 2, 3, and 5 | Structured predictions (`UP` / `FALL`, confidence %, horizon, key drivers, risks) + CSV/Markdown report |
| **FR-5** | **Task 5 — Corporate Updates Agent**: Read the latest corporate updates for tracked stocks (`mystocklist.csv` and top impacted stocks), detecting: **dividend notices**, **shareholder/AGM/EGM/board meetings**, **upcoming quarterly results**, and **recent quarterly results quality (better / worse / inline)**. | Tickers from `mystocklist.csv` (and top flagged stocks from Task 3) | Structured corporate-update feed + LLM event classification per stock |
| **FR-6** | **Token Tracking Agent**: Track tokens burned in the entire pipeline—**prompt/input tokens**, **completion/output tokens**, **total tokens**, call count, retries, failures, timeouts, and elapsed latency—reported **agent-wise** and as an **overall total**. | Runtime telemetry recorded by `ResilientLLMClient` | Console summary table + `reports/token_usage_report.json` & `.md` |

---

## 3. Non-Functional & Reliability Requirements

1. **Orchestration Framework**: Use **LangGraph** (`StateGraph`) for stateful multi-agent execution and **LangChain** for LLM provider integrations, message schemas, and prompt handling.
2. **Retry Mechanism (Exact 3-Retry Policy)**:
   - Underlying SDK auto-retries are disabled (`max_retries=0`) so retry behavior is deterministic.
   - If an LLM call succeeds on the initial attempt, **no retries** occur.
   - If an LLM call fails (network error, rate limit, transient API error, parse/timeout failure), retry **only up to 3 times** (`retry 1/3`, `retry 2/3`, `retry 3/3`) with exponential backoff.
   - After 3 failed retries, trigger the configured **fallback LLM** (if set in `.env`) using the same safety rules; otherwise record the failure cleanly and continue or degrade gracefully.
3. **Hard Timeout (5 Minutes / 300 Seconds)**:
   - Every LLM call is capped at **300 seconds (5 minutes)**.
   - Enforced at two layers: HTTP/client `timeout=300` (so the provider connection is aborted) and a `ThreadPoolExecutor` `future.result(timeout=300)` guard (so even a stalled call is cancelled promptly on Windows).
4. **Secrets & Git Safety**:
   - Store all LLM API keys and optional news API keys in a separate `.env` file.
   - Provide `.env.example` as a safe template with empty placeholders.
   - Add `.env`, Python caches, virtual environments, and generated run artifacts to `.gitignore` so keys are never committed to Git.
5. **Maintainability & Documentation**:
   - Clear module-level docstrings, function docstrings, type hints, and inline comments in all Python files.
   - `requirements.txt` listing all dependencies.
   - Separate architecture document: `ARCHITECTURE_AND_TOOLS.md`.
6. **Zero-Key Data Fallback**:
   - News collection works out of the box using free regional RSS feeds (USA, Europe, Africa, Gulf, Asia, India), with optional `NEWSAPI_KEY` enrichment.
   - Stock universe and market/corporate data use a curated NSE sector catalog enriched dynamically via `yfinance` and Google News RSS per ticker.

---

## 4. Implementation Plan

### Phase 1 — Configuration, Security & Schemas
- Create `.gitignore`, `.env.example`, `.env` (placeholder only), `requirements.txt`, and sample `mystocklist.csv`.
- Build `src/config.py` to load environment variables, timeouts (`300s`), retry limit (`3`), regional RSS feed registry, and file paths.
- Build `src/state.py` with Pydantic models and the LangGraph `AnalyzerState` `TypedDict`.

### Phase 2 — Resilient LLM Wrapper & Token Tracking
- Build `src/token_tracker.py` (`TokenTracker`) with thread-safe per-agent accumulators (input/output/total tokens, calls, retries, failures, timeouts, elapsed time, provider/model breakdown) and JSON/Markdown/table formatters.
- Build `src/llm_client.py` (`ResilientLLMClient`) integrating LangChain chat models (Google Gemini default, plus OpenAI and Anthropic support), optional fallback model, `max_retries=0` on the SDK, explicit max-3-retries-on-failure loop with backoff, 300-second cancellation timeout, and automatic token recording on every call.

### Phase 3 — Real-World Data Sources
- Build `src/data_sources.py`:
  - Multi-region RSS fetcher (USA, Europe, Africa, Gulf, Asia, India) with optional NewsAPI merge, deduplication, and recency sorting.
  - Curated Indian NSE top-10+ stock catalog mapped across 15 major business domains/sectors.
  - `yfinance` enrichment helper (current price, 1D/5D/1M % change, market cap, dividend info, upcoming earnings/calendar, shareholder/corporate actions, recent company news).
  - Targeted Google News RSS fetcher per stock for dividend notices, AGM/shareholder meetings, and quarterly results news.

### Phase 4 — LangGraph Agents
1. `src/agents/news_agent.py` (**Task 1**): Fetches news for all 6 regions and asks the LLM to synthesize macro themes and India-relevant signals.
2. `src/agents/domain_agent.py` (**Task 2**): Classifies impacted business domains with sentiment direction, impact score, and news drivers.
3. `src/agents/top_stocks_agent.py` (**Task 3**): Resolves top 10 NSE shares per impacted domain, enriches with market metrics, and **always appends** rows to `latest_stock_list.csv`.
4. `src/agents/corporate_updates_agent.py` (**Task 5**): Collects and classifies dividends, shareholder/board meetings, upcoming quarterly results, and better/worse earnings results for watchlist & key domain stocks.
5. `src/agents/prediction_agent.py` (**Task 4**): Reads `mystocklist.csv` and fuses news, domain sentiment, corporate updates, and price momentum to predict `UP` or `FALL` for each stock.
6. `src/agents/tracker_agent.py` (**Token Tracker Agent**): Generates final agent-wise and total token usage reports.

### Phase 5 — Graph Orchestration & Execution Ordering
```mermaid
flowchart LR
    A["news_agent (Task 1)"] --> B["domain_agent (Task 2)"]
    B --> C["top_stocks_agent (Task 3) -> latest_stock_list.csv"]
    C --> D["corporate_updates_agent (Task 5)"]
    D --> E["prediction_agent (Task 4) -> mystocklist.csv"]
    E --> F["token_tracker_agent (Agent-wise & Total Tokens)"]
```

> **Why Task 5 runs before Task 4 in the graph:** Corporate events (upcoming quarterly results, earnings beats/misses, dividend notices, AGM/board meetings) directly influence short-term stock movement. Fetching them first lets the Prediction Agent (`Task 4`) factor real stock-specific catalysts into every **UP / FALL** call.

### Phase 6 — CLI, Reporting & Verification
- Create `main.py` with CLI flags (`--dry-run` option to test data fetching without spending LLM tokens, `--watchlist`, `--output-csv`, `--include-domain-updates`, `--max-news-per-region`).
- Write `reports/` outputs for the full sentiment briefing, corporate updates, portfolio predictions, and token usage report.
- Verify syntax, module imports, CSV append behavior, exact 3-retry policy, 5-minute timeout cancellation logic, fallback invocation, and token accounting via automated verification checks (mocked LLM + unit checks).
