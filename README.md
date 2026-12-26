# Indian Stock Market Sentiment Analyzer

Multi-agent Indian stock market sentiment analyzer built with **LangGraph** and **LangChain**.

## Documentation
- Requirements & implementation plan: [REQUIREMENTS_AND_PLAN.md](REQUIREMENTS_AND_PLAN.md)
- Third-party tools & Python module responsibilities: [ARCHITECTURE_AND_TOOLS.md](ARCHITECTURE_AND_TOOLS.md)

## Quick Start

1. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Configure API key in `.env`** (already gitignored via `.gitignore`)
   - Set `LLM_PROVIDER` (`gemini`, `openai`, or `anthropic`), `LLM_MODEL`, and the matching API key (`GOOGLE_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`).
   - Optionally set `FALLBACK_LLM_PROVIDER` and `FALLBACK_LLM_MODEL` for automatic fallback after 3 failed retries.
4. **Update your holdings in `mystocklist.csv`** (a sample portfolio is included).
5. **Run the analyzer**
   ```powershell
   # Live LLM run
   python main.py

   # Dry run (fetches live RSS + Yahoo Finance data, appends latest_stock_list.csv, 0 LLM tokens)
   python main.py --dry-run
   ```

## Safety & Reliability Built In
- **Max 3 retries only on failure** (`LLM_MAX_RETRIES=3`, SDK auto-retries disabled with `max_retries=0`).
- **Hard 5-minute (300s) timeout cancellation** (`LLM_TIMEOUT_SECONDS=300`) at both HTTP client and executor level.
- **Fallback LLM switching** after primary exhausts 3 retries (when configured in `.env`).
- **Token Tracker Agent** reports agent-wise and total prompt/completion/total tokens, retries, timeouts, and fallbacks in both the terminal and `reports/token_usage_report.md` / `.json`.
- **Append-only `latest_stock_list.csv`** always adds the top 10 shares per impacted domain with `run_id` and IST timestamp.
