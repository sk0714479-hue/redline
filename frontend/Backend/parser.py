import re

import fitz  # PyMuPDF

KEYWORDS = [
    "auditor",
    "emphasis of matter",
    "qualified opinion",
    "contingent liabilities",
    "related party",
    "litigation",
    "going concern",
    "default",
    "material uncertainty",
    "notes to accounts",
]

# Phrases that identify the pages of the three main statements.
# Spaces are removed before matching, because PDFs often split words ("EQ U ITY").
# A page matches if, for every group, it contains at least one phrase.
STATEMENT_RULES = {
    "balance_sheet": [
        [["totalassets"], ["equity"]],
        [["totalequityandliabilities", "totalliabilities"], ["currentliabilities"]],
    ],
    "profit_and_loss": [
        [["revenuefromoperations", "totalincome"], ["profitbeforetax", "profit/(loss)beforetax", "totalexpenses"]],
        [["profitfortheyear", "profit/(loss)fortheyear", "profitaftertax"], ["earningspershare", "earningsperequityshare", "earnings/(loss)perequityshare"]],
    ],
    "cash_flow": [
        [["operatingactivities"], ["adjustments", "investingactivities"]],
        [["financingactivities"], ["cashandcashequivalents"]],
        [["investingactivities"], ["purchaseof", "paymentfor", "capitalexpenditure"]],
    ],
}

MAX_STATEMENT_PAGES = 12
STATEMENT_PAGE_CHARS = 8000
OTHER_PAGE_CHARS = 4000
MIN_NUMBERS = 20  # statement pages are full of figures; contents pages are not


def _statement_type(text: str):
  if len(re.findall(r"\d[\d,]*(?:\.\d+)?", text)) < MIN_NUMBERS:
    return None
  squeezed = re.sub(r"\s+", "", text.lower())
  for name, variants in STATEMENT_RULES.items():
    for groups in variants:
      if all(any(phrase in squeezed for phrase in group) for group in groups):
        return name
  return None


def _is_consolidated(text: str) -> bool:
  return "consolidated" in re.sub(r"\s+", "", text.lower())


def _pick_statement_pages(pages):
  """pages: list of (page_number, text). Returns the chosen statement pages."""
  found = {}
  for page_num, text in pages:
    kind = _statement_type(text)
    if kind:
      found.setdefault(kind, []).append((page_num, text))

  chosen = []
  for kind in STATEMENT_RULES:
    candidates = found.get(kind, [])
    # Use consolidated statements when the report has them.
    consolidated = [p for p in candidates if _is_consolidated(p[1])]
    candidates = consolidated or candidates
    # Real statements have the most lines carrying figures.
    candidates = sorted(candidates, key=lambda p: _figure_lines(p[1]), reverse=True)
    chosen.extend(candidates[: MAX_STATEMENT_PAGES // len(STATEMENT_RULES)])
  return sorted(chosen)


def _figure_lines(text: str) -> int:
  """Counts table rows: lines that show two amounts (this year and last year)."""
  amount = r"\(?\d[\d, ]*(?:\.\d+)?\)?"
  return sum(1 for line in text.splitlines() if len(re.findall(amount, line)) >= 2)


def extract_key_pages(pdf_bytes: bytes, max_pages: int = 25) -> str:
  doc = fitz.open(stream=pdf_bytes, filetype="pdf")
  pages = [(i + 1, doc[i].get_text("text")) for i in range(len(doc))]

  statements = _pick_statement_pages(pages)[:max_pages]
  used = {page_num for page_num, _ in statements}

  matched_pages = []
  for page_num, text in pages:
    if page_num in used:
      continue
    text_lower = text.lower()
    score = sum(1 for kw in KEYWORDS if kw in text_lower)
    if score > 0:
      matched_pages.append((score, page_num, text))

  matched_pages.sort(key=lambda x: x[0], reverse=True)
  others = sorted(matched_pages[: max_pages - len(statements)], key=lambda x: x[1])

  # Statements go first, so they survive any later length limit.
  output = []
  for page_num, text in statements:
    output.append(f"--- PAGE {page_num} ---\n{text[:STATEMENT_PAGE_CHARS]}")
  for _, page_num, text in others:
    output.append(f"--- PAGE {page_num} ---\n{text[:OTHER_PAGE_CHARS]}")

  return "\n\n".join(output)
