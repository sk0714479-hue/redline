import difflib
import json
import math
import os
from datetime import datetime
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from finance_math import compute_all_finance_math
from google import genai
from google.genai import types
from parser import extract_key_pages
from pydantic import BaseModel
from verify import find_sources, find_warnings, to_number
import yfinance as yf

load_dotenv()

IST = ZoneInfo("Asia/Kolkata")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# One filing context per browser session, so users never see each other's PDFs.
FILING_CONTEXTS: dict[str, str] = {}
MAX_SESSIONS = 100


def _save_context(session_id: str, text: str) -> None:
  if len(session_id) < 16:
    return
  FILING_CONTEXTS.pop(session_id, None)
  if text:
    FILING_CONTEXTS[session_id] = text
    while len(FILING_CONTEXTS) > MAX_SESSIONS:
      FILING_CONTEXTS.pop(next(iter(FILING_CONTEXTS)))

SYSTEM_PROMPT = """
You are a senior equity research and forensic financial analyst.
Analyze the provided annual report / earnings call excerpts.
Extract raw numeric values in a single consistent unit (prefer INR Crore) inside "raw_financials" so our Python engine can run exact Altman Z-Score, Beneish M-Score, Piotroski F-Score, Tax Forensics, DuPont, CCC, WACC, Governance, and Debt Maturity formulas.
Also extract Operational KPIs (non-financial unit economics like store count, orders, ARPU, capacity utilization) and Management Tone & Evasion metrics.
NEVER invent a number—use null if not explicitly present in the excerpts.
Fill every balance sheet field from BOTH pages of the balance sheet (current_liabilities, payables, deferred_tax_liab are usually on the second page).
"source_pages" maps every non-null number in raw_financials to the PAGE number you read it from, keyed like "current.total_assets".
"shares_outstanding" is the number of equity shares at year end, for both years.
"payables" is the total of trade payables. "ebit" is profit before tax plus finance costs.
"audit_fee" includes a stated total of fees paid to the statutory auditor.
"ceo_remuneration" is pay of the CEO or Managing Director individually. A total for all Key Managerial Personnel is NOT CEO pay: use null.
"sga" must be a line reported as selling, general and administrative expenses; if there is no such line use null.
Take financial values from the CONSOLIDATED financial statements when they are present; use standalone figures only if there are no consolidated ones.

Return ONLY valid JSON with this exact structure:
{
  "company_name": "Company Name",
  "fiscal_period": "e.g., FY24 - FY25",
  "source_pages": {"current.revenue": 181, "prior.revenue": 181},
  "summary": "3-sentence executive overview covering business model, financial health, and key trend.",
  "raw_financials": {
    "unit": "₹ Cr",
    "current": {
      "revenue": null, "cogs": null, "gross_profit": null, "pbt": null, "ebit": null, "ebitda": null,
      "net_profit": null, "operating_cash_flow": null, "capex": null, "interest_expense": null,
      "tax_expense": null, "cash_tax_paid": null, "deferred_tax_asset": null, "deferred_tax_liab": null,
      "disputed_tax": null, "effective_tax_rate": null,
      "total_assets": null, "current_assets": null, "current_liabilities": null,
      "cash": null, "receivables": null, "inventory": null, "payables": null, "ppe": null,
      "depreciation": null, "sga": null, "total_equity": null, "retained_earnings": null,
      "total_debt": null, "long_term_debt": null, "total_liabilities": null, "market_cap": null,
      "contingent_liabilities": null, "related_party_txns": null,
      "audit_fee": null, "non_audit_fee": null, "ceo_remuneration": null,
      "promoter_pledge_pct": null, "shares_outstanding": null, "debt_due_lt_1y": null, "debt_due_1_3y": null, "debt_due_gt_3y": null
    },
    "prior": {
      "revenue": null, "cogs": null, "gross_profit": null, "net_profit": null,
      "total_assets": null, "current_assets": null, "current_liabilities": null,
      "receivables": null, "ppe": null, "depreciation": null, "sga": null,
      "total_debt": null, "long_term_debt": null, "promoter_pledge_pct": null, "shares_outstanding": null
    }
  },
  "operational_kpis": [
    {"label": "e.g., Store Count / Active Users", "value": "1,240", "note": "+12% YoY"}
  ],
  "management_tone": {
    "score": 68,
    "label": "Confident / Neutral / Defensive",
    "hedge_words": ["headwinds", "cautious", "deferred"],
    "summary": "Brief 1-sentence assessment of management candor and tone."
  },
  "shareholding": {
    "labels": ["Promoters", "FII", "DII", "Public"],
    "values": [0, 0, 0, 0]
  },
  "key_metrics": [
    {"label": "Revenue", "value": "₹X Cr", "change": "+X% YoY"}
  ],
  "financial_bars": {
    "labels": ["FY23", "FY24", "FY25"],
    "revenue": [100, 140, 185],
    "profit": [10, 18, 25],
    "unit": "₹ Cr"
  },
  "revenue_mix": {
    "labels": ["Segment A", "Segment B"],
    "values": [60, 40],
    "title": "Revenue Mix (%)"
  },
  "comparison_highlights": ["Bullet comparing performance across years."],
  "promise_tracker": [
    {"topic": "Margin Target", "promise": "Guided 13%", "reality": "Delivered 13.5%", "status": "Met"}
  ],
  "red_flags": [
    {
      "severity": "High",
      "category": "Auditor Remark",
      "title": "Short 4-7 word headline",
      "explanation": "Clear 2-sentence explanation.",
      "quote": "Exact short verbatim quote",
      "page": 118
    }
  ]
}
"""


class ChatRequest(BaseModel):
  question: str


def _clean_val(val):
  if val is None:
    return None
  try:
    f = float(val)
    return None if (math.isnan(f) or math.isinf(f)) else round(f, 4)
  except (TypeError, ValueError):
    return None


def _statutory_tax_for_symbol(symbol: str, currency: str) -> tuple[float, str]:
  sym = (symbol or "").upper()
  if sym.endswith(".NS") or sym.endswith(".BO") or currency == "INR":
    return 25.17, "India (25.17% incl. surcharge/cess)"
  if sym.endswith(".TO") or sym.endswith(".V") or currency == "CAD":
    return 26.5, "Canada Federal/Provincial (~26.5%)"
  if sym.endswith(".L") or currency == "GBP":
    return 25.0, "UK Statutory (25.0%)"
  if sym.endswith(".T") or currency == "JPY":
    return 30.62, "Japan Effective Statutory (~30.6%)"
  return 21.0, "US Federal Baseline (21.0%)"


def _format_unit_val(val, unit: str):
  if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
    return "N/A"
  num = float(val)
  is_inr = "₹" in unit
  locale = "en-IN" if is_inr else "en-US"
  abs_num = abs(num)
  if abs_num < 10:
    txt = f"{num:,.2f}"
  elif abs_num < 100:
    txt = f"{num:,.1f}"
  else:
    txt = f"{num:,.0f}"
  if is_inr:
    return f"₹{txt} Cr"
  return f"{txt} {unit}"


def _prefer_indian_listing(raw_q: str, candidates: list[str]) -> list[str]:
  q = raw_q.strip().upper()
  if "." in q:
    return candidates
  prioritized = [f"{q}.NS", f"{q}.BO"]
  for sym in candidates:
    if sym not in prioritized:
      prioritized.append(sym)
  return prioritized


@app.get("/")
def health_check():
  return {"status": "ok"}


@app.get("/suggest")
def suggest_companies(q: str):
  """Live autocomplete suggestions as the user types."""
  if not q or len(q.strip()) < 1:
    return {"results": []}
  try:
    quotes = yf.Search(q.strip(), max_results=6).quotes or []
    results = []
    for item in quotes:
      sym = item.get("symbol")
      name = item.get("longname") or item.get("shortname") or sym
      exch = item.get("exchDisp") or item.get("exchange") or ""
      if sym:
        results.append({"symbol": sym, "name": name, "exchange": exch})
    return {"results": results}
  except Exception:
    return {"results": []}


@app.get("/live-price")
def get_live_price(symbol: str):
  """Returns the latest live/intraday stock price and daily change."""
  try:
    t = yf.Ticker(symbol.strip().upper())
    fi = t.fast_info
    price = fi.last_price
    prev_close = fi.previous_close
    currency = fi.currency or "USD"
    if price is None:
      return {"error": "Price unavailable"}
    change = (price - prev_close) if prev_close else 0
    pct = (change / prev_close * 100) if prev_close else 0
    return {
        "symbol": symbol.strip().upper(),
        "price": round(float(price), 2),
        "change": round(float(change), 2),
        "change_pct": round(float(pct), 2),
        "currency": currency,
        "as_of_ist": datetime.now(IST).strftime("%H:%M:%S IST"),
    }
  except Exception:
    return {"error": "Could not fetch live price"}


@app.get("/stock-history")
def get_stock_history(symbol: str, period: str = "max"):
  """
  Returns split-adjusted OHLC + close prices converted to IST for intraday ranges:
  'live', '1d', '1mo', '6mo', '1y', '2y', '3y', '5y', '10y', 'max'.
  """
  p = period.lower()
  if p in ("live", "1d"):
    yf_period = "1d"
    yf_interval = "1m" if p == "live" else "5m"
    date_fmt = "%H:%M"
  elif p in ("1mo", "6mo", "1y", "2y", "3y", "5y", "10y", "max"):
    yf_period, yf_interval, date_fmt = p, "1d", "%Y-%m-%d"
  else:
    yf_period, yf_interval, date_fmt = "max", "1d", "%Y-%m-%d"

  try:
    t = yf.Ticker(symbol.strip().upper())
    hist = t.history(period=yf_period, interval=yf_interval)
    if hist is None or hist.empty:
      return {"labels": [], "prices": [], "ohlc": [], "first_date": None}

    idx = hist.index
    if p in ("live", "1d"):
      if getattr(idx, "tz", None) is None:
        idx = idx.tz_localize("UTC").tz_convert(IST)
      else:
        idx = idx.tz_convert(IST)

    step = max(1, len(hist) // 180)
    sampled = hist.iloc[::step]
    sampled_idx = idx[::step]

    labels = [d.strftime(date_fmt) for d in sampled_idx]
    prices = [round(float(v), 2) for v in sampled["Close"]]
    ohlc = [
        {
            "o": round(float(row["Open"]), 2),
            "h": round(float(row["High"]), 2),
            "l": round(float(row["Low"]), 2),
            "c": round(float(row["Close"]), 2),
        }
        for _, row in sampled.iterrows()
    ]
    return {
        "symbol": symbol.strip().upper(),
        "period": p,
        "first_date": idx[0].strftime("%Y-%m-%d"),
        "latest_date": idx[-1].strftime("%Y-%m-%d %H:%M IST" if p in ("live", "1d") else "%Y-%m-%d"),
        "labels": labels,
        "prices": prices,
        "ohlc": ohlc,
    }
  except Exception:
    return {"labels": [], "prices": [], "ohlc": [], "first_date": None}


@app.get("/company-search")
def company_search(query: str, years_limit: int = 5):
  """Search any public company worldwide and extract full multi-year financials."""
  raw_q = query.strip()
  candidates = [raw_q.upper()]

  try:
    search_results = yf.Search(raw_q, max_results=5).quotes or []
    for item in search_results:
      sym = item.get("symbol")
      if sym and sym not in candidates:
        candidates.append(sym)
  except Exception:
    pass

  if "." not in raw_q:
    for suffix in (".NS", ".BO"):
      c = f"{raw_q.upper()}{suffix}"
      if c not in candidates:
        candidates.append(c)

  candidates = _prefer_indian_listing(raw_q, candidates)

  ticker = None
  info = {}
  chosen = raw_q.upper()
  for cand in candidates:
    try:
      t = yf.Ticker(cand)
      i = t.info or {}
      if i.get("regularMarketPrice") is not None or not t.financials.empty:
        ticker, info, chosen = t, i, cand
        break
    except Exception:
      continue

  if ticker is None:
    return {
        "error": (
            f"Could not find financial data for '{query}'. "
            "Try an exact ticker like TCS.NS, RELIANCE.NS, AAPL, or CSCO."
        )
    }

  # Cross-listing fallback for missing .info metadata on .BO / .NS tickers
  meta_fallback = {}
  if not info.get("sector") or not info.get("dividendYield") or not info.get("beta"):
    alt_sym = None
    if chosen.endswith(".BO"):
      alt_sym = chosen[:-3] + ".NS"
    elif chosen.endswith(".NS"):
      alt_sym = chosen[:-3] + ".BO"
    if alt_sym:
      try:
        meta_fallback = yf.Ticker(alt_sym).info or {}
      except Exception:
        meta_fallback = {}

  def get_meta(key, default=None):
    val = info.get(key)
    if val is None or val == "":
      val = meta_fallback.get(key)
    return val if val not in (None, "") else default

  fin = ticker.financials
  bs = ticker.balance_sheet
  cf = ticker.cashflow

  years = []
  fy_end_date = None
  if fin is not None and not fin.empty:
    sorted_cols = sorted(fin.columns)[-years_limit:]
    years = [str(col.year) for col in sorted_cols]
    fy_end_date = sorted_cols[-1].strftime("%Y-%m-%d")

  fy_cols = sorted(fin.columns)[-years_limit:] if fin is not None and not fin.empty else []

  def get_series(df, row_names):
    if df is None or df.empty:
      return [None] * len(years)
    for name in row_names:
      if name in df.index:
        return [_clean_val(df.loc[name, col]) if col in df.columns else None for col in fy_cols]
    return [None] * len(years)

  currency = info.get("currency")
  try:
    fi = ticker.fast_info
    if getattr(fi, "currency", None):
      currency = fi.currency
  except Exception:
    pass
  if not currency:
    currency = "INR" if (chosen.endswith(".NS") or chosen.endswith(".BO")) else "USD"

  divisor = 1e7 if currency == "INR" else 1e6
  unit = "₹ Cr" if currency == "INR" else f"{currency} M"
  statutory_tax_pct, tax_jurisdiction = _statutory_tax_for_symbol(chosen, currency)

  def scale(arr):
    return [round(x / divisor, 4) if x is not None else None for x in arr]

  def last(arr, idx=-1):
    if not arr or abs(idx) > len(arr):
      return None
    return arr[idx]

  # Income Statement
  s_rev = scale(get_series(fin, ["Total Revenue", "Operating Revenue"]))
  s_cogs = scale(get_series(fin, ["Cost Of Revenue", "Reconciled Cost Of Revenue"]))
  s_gp = scale(get_series(fin, ["Gross Profit"]))
  s_sga = scale(get_series(fin, ["Selling General And Administration", "Selling General Administrative"]))
  s_ebit = scale(get_series(fin, ["EBIT", "Operating Income"]))
  s_ebitda = scale(get_series(fin, ["EBITDA", "Normalized EBITDA"]))
  s_pbt = scale(get_series(fin, ["Pretax Income"]))
  s_tax = scale(get_series(fin, ["Tax Provision"]))
  s_pat = scale(get_series(fin, ["Net Income", "Net Income Common Stockholders"]))
  s_int = scale(get_series(fin, ["Interest Expense", "Interest Expense Non Operating"]))
  s_depr = scale(get_series(fin, ["Reconciled Depreciation", "Depreciation And Amortization In Income Statement"]))

  # Balance Sheet
  s_assets = scale(get_series(bs, ["Total Assets"]))
  s_ca = scale(get_series(bs, ["Current Assets", "Total Current Assets"]))
  s_cl = scale(get_series(bs, ["Current Liabilities", "Total Current Liabilities"]))
  s_cash = scale(get_series(bs, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"]))
  s_recv = scale(get_series(bs, ["Accounts Receivable", "Receivables"]))
  s_inv = scale(get_series(bs, ["Inventory"]))
  s_pay = scale(get_series(bs, ["Accounts Payable", "Payables"]))
  s_ppe = scale(get_series(bs, ["Net PPE", "Gross PPE"]))
  s_eq = scale(get_series(bs, ["Stockholders Equity", "Total Equity Gross Minority Interest"]))
  s_ret = scale(get_series(bs, ["Retained Earnings"]))
  s_debt = scale(get_series(bs, ["Total Debt"]))
  s_lt_debt = scale(get_series(bs, ["Long Term Debt"]))
  s_liab = scale(get_series(bs, ["Total Liabilities Net Minority Interest"]))

  # Cash Flow Statement
  s_ocf = scale(get_series(cf, ["Operating Cash Flow", "Total Cash From Operating Activities"]))
  s_capex = scale(get_series(cf, ["Capital Expenditure"]))
  s_cash_tax = scale(get_series(cf, ["Taxes Paid", "Cash Taxes Paid", "Income Taxes Paid", "Income Tax Paid Supplemental Data", "Taxes Paid Supplemental Data"]))
  s_depr_cf = scale(get_series(cf, ["Depreciation And Amortization", "Depreciation"]))

  latest_rev = last(s_rev)
  latest_pat = last(s_pat)
  latest_pbt = last(s_pbt)
  latest_tax = last(s_tax)
  latest_ebitda = last(s_ebitda)
  latest_ocf = last(s_ocf)
  latest_capex_raw = last(s_capex)
  latest_debt = last(s_debt) or 0
  latest_cash = last(s_cash) or 0
  latest_depr = last(s_depr) if last(s_depr) is not None else last(s_depr_cf)
  prior_depr = last(s_depr, -2) if last(s_depr, -2) is not None else last(s_depr_cf, -2)

  # --- Fallback price, shares, market cap & P/E ---
  live_price = info.get("regularMarketPrice")
  shares_out = info.get("sharesOutstanding") or meta_fallback.get("sharesOutstanding")
  try:
    fi = ticker.fast_info
    if live_price is None:
      live_price = fi.last_price
    if shares_out is None:
      shares_out = getattr(fi, "shares", None)
  except Exception:
    pass

  if shares_out is None and bs is not None and not bs.empty:
    s_shares = get_series(bs, ["Ordinary Shares Number", "Share Issued"])
    shares_out = last(s_shares)

  raw_mcap = info.get("marketCap") or meta_fallback.get("marketCap")
  if not raw_mcap and live_price and shares_out:
    raw_mcap = float(live_price) * float(shares_out)

  mcap_scaled = round(raw_mcap / divisor, 4) if raw_mcap else None
  trailing_pe = _clean_val(get_meta("trailingPE"))
  eps_ttm = _clean_val(get_meta("epsTrailingTwelveMonths"))
  if trailing_pe is None and mcap_scaled and latest_pat and latest_pat > 0:
    trailing_pe = round(mcap_scaled / latest_pat, 2)

  raw_name = get_meta("longName") or get_meta("shortName") or ""
  display_name = (
      f"{raw_name} ({chosen})"
      if raw_name and raw_name.upper() != chosen.upper()
      else chosen
  )

  sector_val = get_meta("sector", "N/A")
  industry_val = get_meta("industry", "")
  fwd_pe_val = _clean_val(get_meta("forwardPE"))
  div_yield_raw = get_meta("dividendYield")
  beta_val = _clean_val(get_meta("beta"))

  financial_table = [
      {
          "year": f"FY{y}",
          "revenue": s_rev[i] if i < len(s_rev) else None,
          "ebitda": s_ebitda[i] if i < len(s_ebitda) else None,
          "pat": s_pat[i] if i < len(s_pat) else None,
          "ocf": s_ocf[i] if i < len(s_ocf) else None,
          "debt": s_debt[i] if i < len(s_debt) else None,
      }
      for i, y in enumerate(years)
  ]

  raw_financials = {
      "unit": unit,
      "statutory_tax_rate_pct": statutory_tax_pct,
      "current": {
          "revenue": latest_rev,
          "cogs": last(s_cogs),
          "gross_profit": last(s_gp),
          "sga": last(s_sga),
          "ebit": last(s_ebit),
          "ebitda": latest_ebitda,
          "pbt": latest_pbt,
          "tax_expense": latest_tax,
          "cash_tax_paid": abs(last(s_cash_tax)) if last(s_cash_tax) is not None else None,
          "net_profit": latest_pat,
          "interest_expense": abs(last(s_int)) if last(s_int) is not None else None,
          "depreciation": abs(latest_depr) if latest_depr is not None else None,
          "operating_cash_flow": latest_ocf,
          "capex": abs(latest_capex_raw) if latest_capex_raw is not None else 0,
          "total_assets": last(s_assets),
          "current_assets": last(s_ca),
          "current_liabilities": last(s_cl),
          "cash": latest_cash,
          "receivables": last(s_recv),
          "inventory": last(s_inv),
          "payables": last(s_pay),
          "ppe": last(s_ppe),
          "total_equity": last(s_eq),
          "retained_earnings": last(s_ret),
          "total_debt": latest_debt,
          "long_term_debt": last(s_lt_debt) or latest_debt,
          "total_liabilities": last(s_liab),
          "market_cap": mcap_scaled,
      },
      "prior": {
          "revenue": last(s_rev, -2),
          "cogs": last(s_cogs, -2),
          "gross_profit": last(s_gp, -2),
          "sga": last(s_sga, -2),
          "net_profit": last(s_pat, -2),
          "depreciation": abs(prior_depr) if prior_depr is not None else None,
          "total_assets": last(s_assets, -2),
          "current_assets": last(s_ca, -2),
          "current_liabilities": last(s_cl, -2),
          "receivables": last(s_recv, -2),
          "ppe": last(s_ppe, -2),
          "total_debt": last(s_debt, -2) or 0,
          "long_term_debt": last(s_lt_debt, -2) or (last(s_debt, -2) or 0),
      },
  }

  math_out = compute_all_finance_math(raw_financials)
  if isinstance(math_out, dict):
    if isinstance(math_out.get("tax"), dict):
      math_out["tax"]["statutory_tax_rate_pct"] = statutory_tax_pct
      if latest_pbt and latest_tax is not None and latest_pbt != 0:
        etr = (latest_tax / latest_pbt) * 100
        math_out["tax"]["effective_tax_rate_pct"] = round(etr, 2)
        math_out["tax"]["etr_gap_bps"] = round((etr - statutory_tax_pct) * 100, 0)
    if latest_ocf is not None and latest_pat and latest_pat != 0:
      if isinstance(math_out.get("solvency"), dict):
        math_out["solvency"]["ocf_to_pat_pct"] = round((latest_ocf / latest_pat) * 100, 2)

  ev_est = (mcap_scaled or 0) + latest_debt - latest_cash
  ocf_to_pat = round((latest_ocf / latest_pat) * 100, 2) if (latest_ocf is not None and latest_pat) else None

  missing_fields = [
      name
      for name, present in [
          ("Sector", sector_val != "N/A"),
          ("Forward P/E", fwd_pe_val is not None),
          ("Dividend Yield", bool(div_yield_raw)),
          ("Cash Tax Paid", raw_financials["current"]["cash_tax_paid"] is not None),
      ]
      if not present
  ]
  coverage_warning = (
      f"Incomplete API feed ({chosen}): missing {', '.join(missing_fields)}. "
      "Upload Annual Report PDF & Run Audit for filing-verified figures."
      if missing_fields
      else None
  )

  now_ist = datetime.now(IST).strftime("%d %b %Y, %H:%M IST")

  return {
      "source": "ticker",
      "audit_badge": "Yahoo Finance (yfinance) · Unaudited API",
      "coverage_warning": coverage_warning,
      "currency": currency,
      "data_provider": "Yahoo Finance (yfinance)",
      "tax_jurisdiction": tax_jurisdiction,
      "fetched_at_ist": now_ist,
      "fx_timestamp_ist": now_ist,
      "fy_end_date": fy_end_date or "N/A",
      "basis": f"Consolidated · {unit}",
      "shares_outstanding": shares_out,
      "eps_ttm": eps_ttm,
      "cash_latest": latest_cash,
      "debt_latest": latest_debt,
      "raw_denominators": {
          "market_cap": round(mcap_scaled, 2) if mcap_scaled is not None else None,
          "debt": round(latest_debt, 2),
          "cash": round(latest_cash, 2),
          "ev": round(ev_est, 2) if mcap_scaled is not None else None,
          "ebitda": round(latest_ebitda, 2) if latest_ebitda is not None else None,
          "pat": round(latest_pat, 2) if latest_pat is not None else None,
          "ocf": round(latest_ocf, 2) if latest_ocf is not None else None,
          "capex": round(abs(latest_capex_raw), 2) if latest_capex_raw is not None else 0.0,
          "ocf_to_pat_pct": ocf_to_pat,
          "shares_unit": round(shares_out / divisor, 2) if shares_out else None,
      },
      "symbol": chosen,
      "company_name": display_name,
      "fiscal_period": f"FY{years[0]} – FY{years[-1]}" if years else "Latest Available",
      "pbt_latest": latest_pbt,
      "financial_table": financial_table,
      "summary": get_meta(
          "longBusinessSummary",
          "Auto-fetched financial overview across available fiscal years.",
      ),
      "operational_kpis": [
          {"label": "Sector", "value": sector_val, "note": industry_val or "Not reported in feed"},
          {"label": "Market Cap", "value": _format_unit_val(mcap_scaled, unit), "note": f"Price: {round(float(live_price), 2) if live_price else 'N/A'} {currency}"},
          {"label": "Trailing P/E", "value": round(float(trailing_pe), 2) if trailing_pe is not None else "N/A", "note": f"TTM EPS: {eps_ttm if eps_ttm is not None else 'N/A'} · Fwd: {round(float(fwd_pe_val), 2) if fwd_pe_val is not None else 'N/A'}"},
          {"label": "Dividend Yield", "value": f"{round(float(div_yield_raw), 2)}%" if div_yield_raw else "Not reported in feed", "note": f"Beta: {round(float(beta_val), 2) if beta_val is not None else 'Not reported in feed'}"},
      ],
      "management_tone": {
          "score": 50,
          "label": "N/A (Auto-Fetch)",
          "hedge_words": [],
          "summary": "Upload an annual report PDF or earnings call transcript to score management tone.",
      },
      "key_metrics": [
          {"label": f"Revenue ({years[-1] if years else 'Latest'})", "value": _format_unit_val(latest_rev, unit), "change": ""},
          {"label": f"Net Profit ({years[-1] if years else 'Latest'})", "value": _format_unit_val(latest_pat, unit), "change": ""},
          {"label": f"Tax Expense ({years[-1] if years else 'Latest'})", "value": _format_unit_val(latest_tax, unit), "change": ""},
          {"label": f"Debt ({years[-1] if years else 'Latest'})", "value": _format_unit_val(latest_debt, unit), "change": ""},
      ],
      "financial_bars": {
          "labels": [f"FY{y}" for y in years],
          "revenue": s_rev,
          "profit": s_pat,
          "unit": unit,
      },
      "revenue_mix": {
          "labels": ["Net Profit", "Tax Expense", "Other Costs"],
          "values": [
              max(0.0, float(latest_pat or 0)),
              max(0.0, float(latest_tax or 0)),
              max(0.0, float((latest_rev or 0) - (latest_pat or 0) - (latest_tax or 0))),
          ],
          "title": f"Revenue Split ({unit})",
      },
      "comparison_highlights": [
          f"Auto-fetched {len(years)} fiscal years of P&L, Balance Sheet, and Cash Flow statements for {chosen} ({unit}).",
          "Note: Disputed Tax, Audit Fees, CEO Remuneration, Promoter Pledge, and Debt Maturity buckets (<1Y / 1-3Y / >3Y) are only available inside official Annual Report PDFs.",
      ],
      "promise_tracker": [],
      "red_flags": [],
      "math_engine": math_out,
  }


@app.get("/compare-tickers")
def compare_tickers(symbols: str):
  """Compare 2+ global tickers side-by-side without uploading PDFs (e.g. TCS.NS,INFY.NS)."""
  raw_list = [s.strip().upper() for s in symbols.split(",") if s.strip()]
  if not raw_list:
    return {"error": "Provide at least 1 comma-separated ticker (e.g., AAPL, MSFT)."}

  rows = []
  for sym in raw_list[:6]:
    try:
      data = company_search(sym, years_limit=3)
      if data.get("error"):
        rows.append({"symbol": sym, "error": data["error"]})
        continue
      m = data.get("math_engine", {})
      f = m.get("forensic", {})
      d = m.get("dupont", {})
      e = m.get("efficiency", {})
      t = m.get("tax", {})
      s = m.get("solvency", {})
      v = m.get("valuation", {})
      kpis = {x["label"]: x["value"] for x in data.get("operational_kpis", [])}
      rows.append({
          "symbol": data.get("symbol", sym),
          "name": data.get("company_name", sym),
          "market_cap": kpis.get("Market Cap", "N/A"),
          "pe": kpis.get("Trailing P/E", "N/A"),
          "roe": f"{d['roe_pct']}%" if d.get("roe_pct") is not None else "N/A",
          "roce": f"{d['roce_pct']}%" if d.get("roce_pct") is not None else "N/A",
          "net_margin": f"{d['net_margin_pct']}%" if d.get("net_margin_pct") is not None else "N/A",
          "etr": f"{t['effective_tax_rate_pct']}%" if t.get("effective_tax_rate_pct") is not None else "N/A",
          "ccc": f"{e['ccc_days']} d" if e.get("ccc_days") is not None else "N/A",
          "debt_eq": s.get("debt_to_equity") if s.get("debt_to_equity") is not None else "N/A",
          "altman_z": f.get("altman_z") if f.get("altman_z") is not None else "N/A",
          "piotroski": f"{f['piotroski_f']}/{f['piotroski_max']}" if f.get("piotroski_max") else "N/A",
          "fcf_yield": f"{v['fcf_yield_pct']}%" if v.get("fcf_yield_pct") is not None else "N/A",
      })
    except Exception:
      rows.append({"symbol": sym, "error": "Failed to fetch data"})

  return {"rows": rows}


class RecalcRequest(BaseModel):
  raw_financials: dict


MAX_FILES = 6
MAX_PDF_MB = 25


async def _read_pdf(f: UploadFile) -> bytes:
  data = await f.read(MAX_PDF_MB * 1024 * 1024 + 1)
  if len(data) > MAX_PDF_MB * 1024 * 1024:
    raise HTTPException(413, f"{f.filename} is larger than {MAX_PDF_MB} MB. Split it or upload a smaller file.")
  if b"%PDF" not in data[:1024]:
    raise HTTPException(400, f"{f.filename} is not a PDF file.")
  return data


def _check_count(files):
  if len(files) > MAX_FILES:
    raise HTTPException(413, f"Please upload at most {MAX_FILES} PDFs at a time.")


def _pages_text(pdf_bytes: bytes, name: str, max_pages: int) -> str:
  try:
    return extract_key_pages(pdf_bytes, max_pages=max_pages)
  except Exception as error:
    print(f"PDF read failed: {error!r}")
    raise HTTPException(400, f"Could not read {name}. It may be damaged or password protected.")


def _ask_ai(contents, **config):
  try:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config=types.GenerateContentConfig(**config),
    )
    return response.text
  except Exception as error:
    print(f"AI request failed: {error!r}")
    raise HTTPException(502, "The AI service is busy or over its limit. Please try again in a minute.")


def _ai_json(contents) -> dict:
  text = _ask_ai(contents, response_mime_type="application/json", temperature=0.1)
  try:
    data = json.loads(text)
  except (TypeError, ValueError):
    data = None
  if not isinstance(data, dict):
    raise HTTPException(502, "The AI returned an unreadable answer. Please run it again.")
  return data


def _build_numbers(raw_fin: dict) -> dict:
  """All Python calculations; used by /analyze and /recalculate."""
  raw_fin = raw_fin if isinstance(raw_fin, dict) else {}
  clean = {"unit": raw_fin.get("unit") or "\u20b9 Cr"}
  for period in ("current", "prior"):
    values = raw_fin.get(period) or {}
    clean[period] = {k: to_number(v) for k, v in values.items()}
  cur = clean["current"]
  if cur.get("ebit") is None and cur.get("pbt") is not None and cur.get("interest_expense") is not None:
    cur["ebit"] = cur["pbt"] + cur["interest_expense"]
  # The AI may send this as 24.39 instead of 0.2439, so let Python work it out.
  cur.pop("effective_tax_rate", None)
  math_engine = compute_all_finance_math(clean)
  return {
      "raw_financials": clean,
      "math_engine": math_engine,
      "warnings": find_warnings(clean, math_engine),
      "raw_denominators": {
          "market_cap": cur.get("market_cap"),
          "debt": cur.get("total_debt"),
          "cash": cur.get("cash"),
          "ev": None,
          "ebitda": cur.get("ebitda"),
          "pat": cur.get("net_profit"),
          "ocf": cur.get("operating_cash_flow"),
          "capex": abs(cur["capex"]) if cur.get("capex") is not None else None,
          "ocf_to_pat_pct": math_engine["solvency"]["ocf_to_pat_pct"],
          "shares_unit": None,
      },
  }


@app.post("/recalculate")
def recalculate(req: RecalcRequest):
  """Re-runs the math after the user corrects a number. No AI cost."""
  return _build_numbers(req.raw_financials)


@app.post("/analyze")
async def analyze_pdfs(files: list[UploadFile] = File(...), x_session_id: str = Header("")):
  _check_count(files)
  combined_text = []

  for f in files:
    pdf_bytes = await _read_pdf(f)
    extracted = _pages_text(pdf_bytes, f.filename, 25)
    if extracted:
      combined_text.append(f"=== FILE: {f.filename} ===\n{extracted}")

  if not combined_text:
    _save_context(x_session_id, "")
    return {
        "company_name": "Unknown",
        "summary": "No readable text could be extracted (PDF may be scanned).",
        "operational_kpis": [],
        "management_tone": {
            "score": 50,
            "label": "Unknown",
            "hedge_words": [],
            "summary": "",
        },
        "key_metrics": [],
        "financial_bars": {"labels": [], "revenue": [], "profit": [], "unit": "₹ Cr"},
        "revenue_mix": {"labels": [], "values": [], "title": "Breakdown"},
        "comparison_highlights": [],
        "promise_tracker": [],
        "red_flags": [],
        "math_engine": compute_all_finance_math({}),
    }

  full_prompt = "\n\n".join(combined_text)
  _save_context(x_session_id, full_prompt)

  data = _ai_json([SYSTEM_PROMPT, full_prompt])
  data.update(_build_numbers(data.get("raw_financials")))
  data["sources"] = find_sources(data["raw_financials"], data.pop("source_pages", None), full_prompt)
  data["tax_jurisdiction"] = "India (25.17%)"
  data["fetched_at_ist"] = datetime.now(IST).strftime("%d %b %Y, %H:%M IST")
  data["data_provider"] = "Uploaded Annual Report PDF(s)"
  data["audit_badge"] = "Filing-Verified (PDF Audit)"
  return data


@app.post("/diff")
async def redline_diff(files: list[UploadFile] = File(...)):
  """Literal sentence-level redline diff between 2 uploaded PDFs."""
  if len(files) < 2:
    return {
        "changes": [],
        "note": "Select exactly 2 PDFs (e.g., FY24 and FY25) to run Redline Diff.",
    }

  bytes_a = await _read_pdf(files[0])
  bytes_b = await _read_pdf(files[1])
  text_a = _pages_text(bytes_a, files[0].filename, 15)
  text_b = _pages_text(bytes_b, files[1].filename, 15)

  lines_a = [ln.strip() for ln in text_a.splitlines() if len(ln.strip()) > 35]
  lines_b = [ln.strip() for ln in text_b.splitlines() if len(ln.strip()) > 35]

  matcher = difflib.SequenceMatcher(None, lines_a, lines_b)
  changes = []
  for tag, i1, i2, j1, j2 in matcher.get_opcodes():
    if tag == "equal":
      continue
    if tag in ("delete", "replace"):
      for ln in lines_a[i1:i2]:
        changes.append({"type": "removed", "text": ln})
    if tag in ("insert", "replace"):
      for ln in lines_b[j1:j2]:
        changes.append({"type": "added", "text": ln})
    if len(changes) >= 200:
      break

  return {
      "file_a": files[0].filename,
      "file_b": files[1].filename,
      "changes": changes[:200],
  }


@app.post("/matrix")
async def peer_matrix(
    files: list[UploadFile] = File(...),
    questions: str = Form("Revenue growth, Operating margin, Key risk"),
):
  """Compare 2+ different companies across custom questions in a matrix table."""
  q_list = [q.strip() for q in questions.split(",") if q.strip()]
  if not q_list:
    q_list = ["Revenue & Growth", "Profitability / Margins", "Key Risk"]

  _check_count(files)
  rows = []
  for f in files:
    pdf_bytes = await _read_pdf(f)
    excerpt = _pages_text(pdf_bytes, f.filename, 18)
    prompt = f"""
Answer each question below concisely (max 15 words per answer) using ONLY the filing excerpt for {f.filename}.
Return ONLY a valid JSON object mapping each exact question string to its concise answer.
Questions: {json.dumps(q_list)}

EXCERPT:
{excerpt[:120000]}
"""
    answers = _ai_json([prompt])
    rows.append({"company": f.filename.replace(".pdf", ""), "answers": answers})

  return {"questions": q_list, "rows": rows}


@app.post("/chat")
async def chat_with_filing(req: ChatRequest, x_session_id: str = Header("")):
  context = FILING_CONTEXTS.get(x_session_id, "")
  if not context:
    return {"answer": "Upload and analyze at least one PDF first."}

  chat_prompt = f"""
You are a senior equity research analyst. Answer strictly from the excerpts below. Cite page numbers when possible.

FILING EXCERPTS:
{context[:400000]}

USER QUESTION:
{req.question[:2000]}
"""
  return {"answer": _ask_ai([chat_prompt], temperature=0.2)}
