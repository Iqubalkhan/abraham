"""External data sources module for news, NSE sector universes, market data, and CSV I/O.

Separating non-LLM data fetching into this module keeps every agent clean,
testable, and resilient to transient publisher or market-feed hiccups.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import quote_plus

import feedparser
import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.config import REGIONAL_RSS_FEEDS, REQUIRED_REGIONS
from src.state import NewsArticle

logger = logging.getLogger(__name__)

# Indian Standard Time (UTC+05:30) for auditable timestamps in CSVs/reports.
IST = timezone(timedelta(hours=5, minutes=30))

# Standard CSV columns enforced on latest_stock_list.csv (Task 3 append-only log).
LATEST_STOCK_CSV_COLUMNS: List[str] = [
    "run_id",
    "timestamp_ist",
    "domain",
    "sentiment",
    "impact_score",
    "rank",
    "symbol",
    "company_name",
    "last_price",
    "change_1d_pct",
    "change_5d_pct",
    "market_cap_cr",
    "relevance_note",
]

# HTTP headers used when pulling RSS or optional API payloads.
_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    )
}

# Curated top Indian NSE equities by domain/business category (10+ per sector).
# This ensures Task 3 always returns authentic Indian NSE tickers even when
# direct NSE website scraping is blocked.
NSE_DOMAIN_UNIVERSE: Dict[str, List[tuple[str, str]]] = {
    "Banking & Finance": [
        ("HDFCBANK.NS", "HDFC Bank Ltd"),
        ("ICICIBANK.NS", "ICICI Bank Ltd"),
        ("SBIN.NS", "State Bank of India"),
        ("KOTAKBANK.NS", "Kotak Mahindra Bank Ltd"),
        ("AXISBANK.NS", "Axis Bank Ltd"),
        ("BAJFINANCE.NS", "Bajaj Finance Ltd"),
        ("BAJAJFINSV.NS", "Bajaj Finserv Ltd"),
        ("INDUSINDBK.NS", "IndusInd Bank Ltd"),
        ("BANKBARODA.NS", "Bank of Baroda"),
        ("JIOFIN.NS", "Jio Financial Services Ltd"),
    ],
    "IT": [
        ("TCS.NS", "Tata Consultancy Services Ltd"),
        ("INFY.NS", "Infosys Ltd"),
        ("HCLTECH.NS", "HCL Technologies Ltd"),
        ("WIPRO.NS", "Wipro Ltd"),
        ("TECHM.NS", "Tech Mahindra Ltd"),
        ("LTIM.NS", "LTIMindtree Ltd"),
        ("PERSISTENT.NS", "Persistent Systems Ltd"),
        ("COFORGE.NS", "Coforge Ltd"),
        ("MPHASIS.NS", "Mphasis Ltd"),
        ("OFSS.NS", "Oracle Financial Services Software Ltd"),
    ],
    "Oil & Gas": [
        ("RELIANCE.NS", "Reliance Industries Ltd"),
        ("ONGC.NS", "Oil and Natural Gas Corporation Ltd"),
        ("BPCL.NS", "Bharat Petroleum Corporation Ltd"),
        ("IOC.NS", "Indian Oil Corporation Ltd"),
        ("HINDPETRO.NS", "Hindustan Petroleum Corporation Ltd"),
        ("GAIL.NS", "GAIL (India) Ltd"),
        ("OIL.NS", "Oil India Ltd"),
        ("PETRONET.NS", "Petronet LNG Ltd"),
        ("IGL.NS", "Indraprastha Gas Ltd"),
        ("MGL.NS", "Mahanagar Gas Ltd"),
    ],
    "Auto": [
        ("MARUTI.NS", "Maruti Suzuki India Ltd"),
        ("M&M.NS", "Mahindra & Mahindra Ltd"),
        ("TATAMOTORS.NS", "Tata Motors Ltd"),
        ("BAJAJ-AUTO.NS", "Bajaj Auto Ltd"),
        ("EICHERMOT.NS", "Eicher Motors Ltd"),
        ("HEROMOTOCO.NS", "Hero MotoCorp Ltd"),
        ("TVSMOTOR.NS", "TVS Motor Company Ltd"),
        ("ASHOKLEY.NS", "Ashok Leyland Ltd"),
        ("BHARATFORG.NS", "Bharat Forge Ltd"),
        ("MOTHERSON.NS", "Samvardhana Motherson International Ltd"),
    ],
    "Pharma": [
        ("SUNPHARMA.NS", "Sun Pharmaceutical Industries Ltd"),
        ("DRREDDY.NS", "Dr. Reddy's Laboratories Ltd"),
        ("CIPLA.NS", "Cipla Ltd"),
        ("DIVISLAB.NS", "Divi's Laboratories Ltd"),
        ("LUPIN.NS", "Lupin Ltd"),
        ("AUROPHARMA.NS", "Aurobindo Pharma Ltd"),
        ("TORNTPHARM.NS", "Torrent Pharmaceuticals Ltd"),
        ("ZYDUSLIFE.NS", "Zydus Lifesciences Ltd"),
        ("APOLLOHOSP.NS", "Apollo Hospitals Enterprise Ltd"),
        ("BIOCON.NS", "Biocon Ltd"),
    ],
    "FMCG": [
        ("HINDUNILVR.NS", "Hindustan Unilever Ltd"),
        ("ITC.NS", "ITC Ltd"),
        ("NESTLEIND.NS", "Nestle India Ltd"),
        ("BRITANNIA.NS", "Britannia Industries Ltd"),
        ("TATACONSUM.NS", "Tata Consumer Products Ltd"),
        ("DABUR.NS", "Dabur India Ltd"),
        ("GODREJCP.NS", "Godrej Consumer Products Ltd"),
        ("MARICO.NS", "Marico Ltd"),
        ("COLPAL.NS", "Colgate-Palmolive (India) Ltd"),
        ("VBL.NS", "Varun Beverages Ltd"),
    ],
    "Metals": [
        ("TATASTEEL.NS", "Tata Steel Ltd"),
        ("JSWSTEEL.NS", "JSW Steel Ltd"),
        ("HINDALCO.NS", "Hindalco Industries Ltd"),
        ("VEDL.NS", "Vedanta Ltd"),
        ("COALINDIA.NS", "Coal India Ltd"),
        ("NMDC.NS", "NMDC Ltd"),
        ("SAIL.NS", "Steel Authority of India Ltd"),
        ("JINDALSTEL.NS", "Jindal Steel & Power Ltd"),
        ("NATIONALUM.NS", "National Aluminium Company Ltd"),
        ("HINDZINC.NS", "Hindustan Zinc Ltd"),
    ],
    "Infrastructure": [
        ("LT.NS", "Larsen & Toubro Ltd"),
        ("ADANIPORTS.NS", "Adani Ports and SEZ Ltd"),
        ("ULTRACEMCO.NS", "UltraTech Cement Ltd"),
        ("AMBUJACEM.NS", "Ambuja Cements Ltd"),
        ("GRASIM.NS", "Grasim Industries Ltd"),
        ("SIEMENS.NS", "Siemens Ltd"),
        ("ABB.NS", "ABB India Ltd"),
        ("RVNL.NS", "Rail Vikas Nigam Ltd"),
        ("IRCON.NS", "Ircon International Ltd"),
        ("GMRINFRA.NS", "GMR Airports Infrastructure Ltd"),
    ],
    "Defence": [
        ("HAL.NS", "Hindustan Aeronautics Ltd"),
        ("BEL.NS", "Bharat Electronics Ltd"),
        ("MAZDOCK.NS", "Mazagon Dock Shipbuilders Ltd"),
        ("COCHINSHIP.NS", "Cochin Shipyard Ltd"),
        ("BDL.NS", "Bharat Dynamics Ltd"),
        ("GRSE.NS", "Garden Reach Shipbuilders & Engineers Ltd"),
        ("DATAPATTNS.NS", "Data Patterns (India) Ltd"),
        ("SOLARINDS.NS", "Solar Industries India Ltd"),
        ("BEML.NS", "BEML Ltd"),
        ("ASTRAMICRO.NS", "Astra Microwave Products Ltd"),
    ],
    "Power": [
        ("NTPC.NS", "NTPC Ltd"),
        ("POWERGRID.NS", "Power Grid Corporation of India Ltd"),
        ("TATAPOWER.NS", "Tata Power Company Ltd"),
        ("ADANIPOWER.NS", "Adani Power Ltd"),
        ("JSWENERGY.NS", "JSW Energy Ltd"),
        ("NHPC.NS", "NHPC Ltd"),
        ("SJVN.NS", "SJVN Ltd"),
        ("TORNTPOWER.NS", "Torrent Power Ltd"),
        ("CESC.NS", "CESC Ltd"),
        ("BHEL.NS", "Bharat Heavy Electricals Ltd"),
    ],
    "Telecom": [
        ("BHARTIARTL.NS", "Bharti Airtel Ltd"),
        ("IDEA.NS", "Vodafone Idea Ltd"),
        ("INDUSTOWER.NS", "Indus Towers Ltd"),
        ("TATACOMM.NS", "Tata Communications Ltd"),
        ("HFCL.NS", "HFCL Ltd"),
        ("TEJASNET.NS", "Tejas Networks Ltd"),
        ("ITI.NS", "ITI Ltd"),
        ("ROUTE.NS", "Route Mobile Ltd"),
        ("TTML.NS", "Tata Teleservices (Maharashtra) Ltd"),
        ("RAILTEL.NS", "RailTel Corporation of India Ltd"),
    ],
    "Chemicals": [
        ("PIDILITIND.NS", "Pidilite Industries Ltd"),
        ("SRF.NS", "SRF Ltd"),
        ("UPL.NS", "UPL Ltd"),
        ("PIIND.NS", "PI Industries Ltd"),
        ("DEEPAKNTR.NS", "Deepak Nitrite Ltd"),
        ("AARTIIND.NS", "Aarti Industries Ltd"),
        ("TATACHEM.NS", "Tata Chemicals Ltd"),
        ("NAVINFLUOR.NS", "Navin Fluorine International Ltd"),
        ("ATUL.NS", "Atul Ltd"),
        ("CLEAN.NS", "Clean Science and Technology Ltd"),
    ],
    "Real Estate": [
        ("DLF.NS", "DLF Ltd"),
        ("GODREJPROP.NS", "Godrej Properties Ltd"),
        ("OBEROIRLTY.NS", "Oberoi Realty Ltd"),
        ("LODHA.NS", "Macrotech Developers Ltd"),
        ("PRESTIGE.NS", "Prestige Estates Projects Ltd"),
        ("BRIGADE.NS", "Brigade Enterprises Ltd"),
        ("SOBHA.NS", "Sobha Ltd"),
        ("PHOENIXLTD.NS", "Phoenix Mills Ltd"),
        ("SUNTECK.NS", "Sunteck Realty Ltd"),
        ("NBCC.NS", "NBCC (India) Ltd"),
    ],
    "Aviation & Logistics": [
        ("INDIGO.NS", "InterGlobe Aviation Ltd"),
        ("CONCOR.NS", "Container Corporation of India Ltd"),
        ("DELHIVERY.NS", "Delhivery Ltd"),
        ("BLUEDART.NS", "Blue Dart Express Ltd"),
        ("SCI.NS", "Shipping Corporation of India Ltd"),
        ("GESHIP.NS", "Great Eastern Shipping Company Ltd"),
        ("TCI.NS", "Transport Corporation of India Ltd"),
        ("VRL.NS", "VRL Logistics Ltd"),
        ("ALLCARGO.NS", "Allcargo Logistics Ltd"),
        ("MAHABANK.NS", "Bank of Maharashtra"),
    ],
    "Renewables": [
        ("ADANIGREEN.NS", "Adani Green Energy Ltd"),
        ("SUZLON.NS", "Suzlon Energy Ltd"),
        ("IREDA.NS", "Indian Renewable Energy Development Agency Ltd"),
        ("TATAPOWER.NS", "Tata Power Company Ltd"),
        ("NTPC.NS", "NTPC Ltd"),
        ("INOXWIND.NS", "Inox Wind Ltd"),
        ("SWANENERGY.NS", "Swan Energy Ltd"),
        ("KPIGREEN.NS", "KPI Green Energy Ltd"),
        ("WAAREEENER.NS", "Waaree Energies Ltd"),
        ("PREMIERENE.NS", "Premier Energies Ltd"),
    ],
}


def clean_html(text: str) -> str:
    """Strip HTML tags and normalize whitespace so RSS summaries save LLM tokens."""
    if not text:
        return ""
    soup = BeautifulSoup(text, "html.parser")
    plain = soup.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", plain).strip()


def _deduplicate_articles(articles: List[NewsArticle]) -> List[NewsArticle]:
    """Deduplicate articles case-insensitively by normalized headline."""
    seen: set[str] = set()
    unique: List[NewsArticle] = []
    for article in articles:
        key = re.sub(r"[^a-z0-9]+", " ", article.title.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(article)
    return unique


def fetch_rss_url(url: str, region: str, limit: int = 8) -> List[NewsArticle]:
    """Fetch and parse a single RSS/Atom URL with explicit HTTP timeout."""
    items: List[NewsArticle] = []
    try:
        resp = requests.get(url, headers=_HTTP_HEADERS, timeout=15)
        resp.raise_for_status()
        parsed = feedparser.parse(resp.content)
        feed_title = str(parsed.feed.get("title", "")).strip()

        for entry in parsed.entries[:limit]:
            title = clean_html(str(entry.get("title", "")))
            if not title:
                continue
            summary = clean_html(str(entry.get("summary", entry.get("description", ""))))
            if len(summary) > 320:
                summary = summary[:317] + "..."
            items.append(
                NewsArticle(
                    region=region,
                    title=title,
                    summary=summary,
                    source=feed_title or str(entry.get("source", {}).get("title", "")),
                    url=str(entry.get("link", "")),
                    published=str(entry.get("published", entry.get("updated", ""))),
                )
            )
    except Exception as exc:  # noqa: BLE001 - isolate bad feeds so others still succeed
        logger.warning("RSS fetch failed for region=%s url=%s: %s", region, url, exc)
    return items


def _fetch_newsapi_region(region: str, api_key: str, limit: int) -> List[NewsArticle]:
    """Optional NewsAPI enrichment when ``NEWSAPI_KEY`` is provided in ``.env``."""
    if not api_key:
        return []

    query_map = {
        "USA": "US stock market OR Federal Reserve OR Wall Street",
        "Europe": "European economy OR ECB OR Eurozone stocks",
        "Africa": "Africa economy OR mining OR energy trade",
        "Gulf": "OPEC OR Gulf oil OR Middle East economy",
        "Asia": "Asia stock market OR China Japan economy",
        "India": "Indian stock market OR Sensex OR Nifty OR RBI",
    }
    query = query_map.get(region, f"{region} economy markets")
    try:
        resp = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q": query,
                "language": "en",
                "sortBy": "publishedAt",
                "pageSize": limit,
                "apiKey": api_key,
            },
            timeout=15,
        )
        resp.raise_for_status()
        articles = []
        for row in resp.json().get("articles", []):
            title = clean_html(str(row.get("title") or ""))
            if not title or title == "[Removed]":
                continue
            summary = clean_html(str(row.get("description") or ""))[:320]
            articles.append(
                NewsArticle(
                    region=region,
                    title=title,
                    summary=summary,
                    source=str((row.get("source") or {}).get("name") or "NewsAPI"),
                    url=str(row.get("url") or ""),
                    published=str(row.get("publishedAt") or ""),
                )
            )
        return articles
    except Exception as exc:  # noqa: BLE001
        logger.warning("NewsAPI fetch failed for region=%s: %s", region, exc)
        return []


def fetch_regional_news(
    max_per_region: int = 8,
    newsapi_key: str = "",
) -> Dict[str, List[Dict[str, Any]]]:
    """Collect latest news across USA, Europe, Africa, Gulf, Asia, and India."""
    regional_results: Dict[str, List[Dict[str, Any]]] = {}

    for region in REQUIRED_REGIONS:
        collected: List[NewsArticle] = []
        for feed_url in REGIONAL_RSS_FEEDS.get(region, []):
            collected.extend(fetch_rss_url(feed_url, region=region, limit=max_per_region))
            if len(collected) >= max_per_region * 2:
                break

        # Merge optional NewsAPI results when configured.
        if newsapi_key:
            collected.extend(_fetch_newsapi_region(region, newsapi_key, limit=max_per_region))

        # Give India slightly higher allowance since it drives domestic sentiment directly.
        cap = max_per_region + 4 if region == "India" else max_per_region
        deduped = _deduplicate_articles(collected)[:cap]
        regional_results[region] = [a.model_dump() for a in deduped]

    return regional_results


def get_domain_stock_candidates(domain: str, top_n: int = 10) -> List[tuple[str, str]]:
    """Return top NSE stock candidates for a domain (fuzzy-matching domain labels)."""
    if domain in NSE_DOMAIN_UNIVERSE:
        return NSE_DOMAIN_UNIVERSE[domain][:top_n]

    lowered = domain.lower()
    for known_domain, stocks in NSE_DOMAIN_UNIVERSE.items():
        if known_domain.lower() in lowered or lowered in known_domain.lower():
            return stocks[:top_n]

    # Keyword fallbacks so varied LLM labels still map to real Indian sectors.
    keyword_map = {
        "bank": "Banking & Finance",
        "financ": "Banking & Finance",
        "nbfc": "Banking & Finance",
        "tech": "IT",
        "software": "IT",
        "ai": "IT",
        "energy": "Oil & Gas",
        "oil": "Oil & Gas",
        "gas": "Oil & Gas",
        "crude": "Oil & Gas",
        "ev": "Auto",
        "vehicle": "Auto",
        "health": "Pharma",
        "consumer": "FMCG",
        "steel": "Metals",
        "mining": "Metals",
        "infra": "Infrastructure",
        "cement": "Infrastructure",
        "rail": "Infrastructure",
        "aerospace": "Defence",
        "utility": "Power",
        "solar": "Renewables",
        "wind": "Renewables",
        "green": "Renewables",
        "airline": "Aviation & Logistics",
        "shipping": "Aviation & Logistics",
        "logistic": "Aviation & Logistics",
        "realty": "Real Estate",
        "chemical": "Chemicals",
        "fertil": "Chemicals",
    }
    for keyword, target in keyword_map.items():
        if keyword in lowered:
            return NSE_DOMAIN_UNIVERSE[target][:top_n]

    # Safe fallback: large-cap diversified leaders if an unexpected sector appears.
    return NSE_DOMAIN_UNIVERSE["Banking & Finance"][:top_n]


def fetch_stock_market_snapshot(symbol: str) -> Dict[str, Any]:
    """Fetch price, 1D/5D % change, and market cap (in INR crore) via ``yfinance``."""
    snapshot: Dict[str, Any] = {
        "last_price": None,
        "change_1d_pct": None,
        "change_5d_pct": None,
        "market_cap_cr": None,
    }
    try:
        import yfinance as yf

        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="10d", auto_adjust=True)
        if hist is not None and not hist.empty and "Close" in hist:
            closes = hist["Close"].dropna()
            if len(closes) >= 1:
                snapshot["last_price"] = round(float(closes.iloc[-1]), 2)
            if len(closes) >= 2 and closes.iloc[-2] != 0:
                pct_1d = ((closes.iloc[-1] - closes.iloc[-2]) / closes.iloc[-2]) * 100
                snapshot["change_1d_pct"] = round(float(pct_1d), 2)
            if len(closes) >= 6 and closes.iloc[-6] != 0:
                pct_5d = ((closes.iloc[-1] - closes.iloc[-6]) / closes.iloc[-6]) * 100
                snapshot["change_5d_pct"] = round(float(pct_5d), 2)

        # fast_info avoids slow full-profile requests when only market cap is needed.
        fast_info = getattr(ticker, "fast_info", None)
        if fast_info is not None:
            mcap = fast_info.get("market_cap") if hasattr(fast_info, "get") else getattr(fast_info, "market_cap", None)
            if mcap:
                # 1 Crore = 10,000,000 INR.
                snapshot["market_cap_cr"] = round(float(mcap) / 1e7, 2)
    except Exception as exc:  # noqa: BLE001 - market data outages must not abort the run
        logger.debug("Market snapshot unavailable for %s: %s", symbol, exc)
    return snapshot


def fetch_stock_corporate_raw_data(symbol: str, company_name: str = "") -> Dict[str, Any]:
    """Gather dividends, earnings dates, calendar, and corporate news for one NSE stock."""
    raw: Dict[str, Any] = {
        "symbol": symbol,
        "company_name": company_name,
        "upcoming_earnings_date": "Unknown",
        "recent_dividends": [],
        "recent_news": [],
        "market_snapshot": fetch_stock_market_snapshot(symbol),
    }

    # 1. Yahoo Finance calendar / dividends / news.
    try:
        import yfinance as yf

        ticker = yf.Ticker(symbol)
        cal = ticker.calendar
        if isinstance(cal, dict) and cal.get("Earnings Date"):
            ed = cal["Earnings Date"]
            if isinstance(ed, list) and ed:
                raw["upcoming_earnings_date"] = str(ed[0])
            else:
                raw["upcoming_earnings_date"] = str(ed)

        divs = ticker.dividends
        if divs is not None and not divs.empty:
            tail = divs.tail(3)
            raw["recent_dividends"] = [
                f"{idx.strftime('%Y-%m-%d')}: INR {round(float(val), 2)}"
                for idx, val in tail.items()
            ]

        yf_news = ticker.news or []
        for item in yf_news[:5]:
            # yfinance v0.2.50+ nests metadata inside item["content"].
            content = item.get("content", item) if isinstance(item, dict) else {}
            title = clean_html(str(content.get("title", "")))
            if title:
                raw["recent_news"].append(title)
    except Exception as exc:  # noqa: BLE001
        logger.debug("yfinance corporate lookup failed for %s: %s", symbol, exc)

    # 2. Google News RSS targeted query for dividends, AGM/meetings, and quarterly results.
    search_term = company_name or symbol.replace(".NS", "").replace(".BO", "")
    query = quote_plus(
        f'"{search_term}" (dividend OR AGM OR "shareholder meeting" OR "board meeting" OR "quarterly results" OR Q1 OR Q2 OR Q3 OR Q4)'
    )
    rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    for article in fetch_rss_url(rss_url, region="India", limit=6):
        if article.title not in raw["recent_news"]:
            raw["recent_news"].append(article.title)

    return raw


def load_watchlist_csv(path: Path) -> List[Dict[str, Any]]:
    """Read user holdings/watchlist from ``mystocklist.csv``."""
    if not path.exists():
        raise FileNotFoundError(
            f"Watchlist CSV not found at {path}. Create mystocklist.csv with at least a 'symbol' column."
        )
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "symbol" not in df.columns:
        raise ValueError("mystocklist.csv must contain a 'symbol' column.")

    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        symbol = str(row.get("symbol", "")).strip().upper()
        if not symbol or symbol == "NAN":
            continue
        # Default bare NSE tickers (e.g. 'TCS') to Yahoo Finance '.NS' suffix.
        if "." not in symbol:
            symbol = f"{symbol}.NS"
        records.append(
            {
                "symbol": symbol,
                "company_name": "" if pd.isna(row.get("company_name")) else str(row.get("company_name")).strip(),
                "sector": "" if pd.isna(row.get("sector")) else str(row.get("sector")).strip(),
                "notes": "" if pd.isna(row.get("notes")) else str(row.get("notes")).strip(),
            }
        )
    return records


def append_latest_stock_list_csv(path: Path, rows: List[Dict[str, Any]]) -> int:
    """Always append Task 3 top-10 stock rows to ``latest_stock_list.csv``."""
    if not rows:
        return 0

    df = pd.DataFrame(rows)
    for col in LATEST_STOCK_CSV_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[LATEST_STOCK_CSV_COLUMNS]

    path.parent.mkdir(parents=True, exist_ok=True)
    # Write header only if the file does not exist or is completely empty.
    write_header = (not path.exists()) or path.stat().st_size == 0
    df.to_csv(path, mode="a", header=write_header, index=False, encoding="utf-8")
    return len(df)


def build_timestamped_csv_path(
    base_dir: Path,
    subfolder: str,
    filename_stem: str,
    timestamp_ist: str = "",
) -> Path:
    """Build ``<base_dir>/<YYYY-MM-DD>/<subfolder>/<stem>_<YYYY-MM-DD_HH-MM-SS>.csv``."""
    dt: datetime
    if timestamp_ist:
        try:
            dt = datetime.fromisoformat(timestamp_ist)
        except ValueError:
            dt = datetime.now(IST)
    else:
        dt = datetime.now(IST)

    date_folder = dt.strftime("%Y-%m-%d")
    ts_slug = dt.strftime("%Y-%m-%d_%H-%M-%S")
    return base_dir / date_folder / subfolder / f"{filename_stem}_{ts_slug}.csv"


def now_ist_iso() -> str:
    """Return current Indian Standard Time formatted as ISO-8601 string."""
    return datetime.now(IST).isoformat(timespec="seconds")
