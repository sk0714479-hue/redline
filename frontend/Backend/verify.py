"""Finds the report page and line behind each extracted number, and lists things to check.

Pure Python (no AI), so the result can be trusted more than the AI's own claim.
"""
import re

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def to_number(value):
  if isinstance(value, bool) or value is None:
    return None
  try:
    number = float(str(value).replace(",", ""))
  except ValueError:
    return None
  return number if number == number and abs(number) != float("inf") else None


def split_pages(text: str):
  """Turns the text sent to the AI back into (file, page, text) items."""
  pages, name = [], ""
  parts = re.split(r"(?m)^(=== FILE: .*? ===|--- PAGE \d+ ---)$", text)
  for i in range(1, len(parts) - 1, 2):
    marker, body = parts[i], parts[i + 1]
    if marker.startswith("==="):
      name = marker[10:-4]
    else:
      pages.append((name, int(marker.split()[2]), body))
  return pages


def _find_line(body: str, target: float):
  lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
  for i, line in enumerate(lines):
    joined = re.sub(r"(?<=\d),\s+(?=\d)", ",", line)
    for token in NUMBER.findall(joined):
      if abs(float(token.replace(",", "")) - target) < 0.005:
        # Some PDFs put the label on the line above the figures.
        if not re.search(r"[A-Za-z]{3}", line):
          j = i - 1
          while j >= 0 and not re.search(r"[A-Za-z]{3}", lines[j]):
            j -= 1
          if j >= 0:
            line = f"{lines[j]} … {line}"
        return line[:160]
  return None


def find_sources(raw: dict, ai_pages: dict, text: str) -> dict:
  """
  Returns {"current.revenue": {"status", "page", "file", "line"}}.
  status: "found"  - number is on the page the AI pointed to
          "search" - number found, but only by searching; check it is the right row
          "missing"- number is not in the text (calculated, converted or wrong)
  """
  pages = split_pages(text)
  ai_pages = ai_pages if isinstance(ai_pages, dict) else {}
  result = {}
  for period in ("current", "prior"):
    for field, value in (raw.get(period) or {}).items():
      number = to_number(value)
      if number is None or number == 0:
        continue
      key, target = f"{period}.{field}", abs(number)
      claimed = to_number(ai_pages.get(key))
      entry = {"status": "missing", "page": None, "file": "", "line": ""}
      # One- or two-digit figures match too many rows to be located by search.
      ordered = [p for p in pages if p[1] == claimed]
      if target >= 100 or target != int(target):
        ordered += [p for p in pages if p[1] != claimed]
      for name, page, body in ordered:
        line = _find_line(body, target)
        if line:
          entry = {"status": "found" if page == claimed else "search", "page": page, "file": name, "line": line}
          break
      result[key] = entry
  return result


def find_warnings(raw: dict, math_engine: dict) -> list:
  cur = raw.get("current") or {}
  notes = []
  labels = {
      "revenue": "Revenue", "net_profit": "Net profit", "total_assets": "Total assets",
      "total_equity": "Total equity", "current_assets": "Current assets",
      "current_liabilities": "Current liabilities", "operating_cash_flow": "Operating cash flow",
  }
  missing = [label for key, label in labels.items() if cur.get(key) is None]
  if missing:
    notes.append("Not found in the filing: " + ", ".join(missing) + ".")

  wacc = math_engine["valuation"]["wacc_pct"]
  if wacc is not None and not 6 <= wacc <= 25:
    notes.append(f"WACC of {wacc}% is outside the usual range. Check debt, interest and equity.")
  etr = math_engine["tax"]["effective_tax_rate_pct"]
  if etr is not None and not 0 <= etr <= 40:
    notes.append(f"Effective tax rate of {etr}% is unusual. Check tax expense and profit before tax.")

  assets, liabilities, equity = cur.get("total_assets"), cur.get("total_liabilities"), cur.get("total_equity")
  if None not in (assets, liabilities, equity) and assets and abs(assets - liabilities - equity) > abs(assets) * 0.01:
    notes.append("Balance sheet does not tally: assets differ from liabilities plus equity.")
  if assets is not None and cur.get("current_assets") is not None and cur["current_assets"] > assets:
    notes.append("Current assets are larger than total assets.")
  if math_engine["forensic"]["altman_z"] is not None and cur.get("retained_earnings") is None:
    notes.append("Retained earnings not found, so Altman Z uses total equity and may look safer than it is.")
  return notes
