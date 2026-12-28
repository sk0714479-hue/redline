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


def extract_key_pages(pdf_bytes: bytes, max_pages: int = 25) -> str:
  doc = fitz.open(stream=pdf_bytes, filetype="pdf")
  matched_pages = []

  for page_index in range(len(doc)):
    text = doc[page_index].get_text("text")
    text_lower = text.lower()

    score = sum(1 for kw in KEYWORDS if kw in text_lower)
    if score > 0:
      matched_pages.append((score, page_index + 1, text))

  matched_pages.sort(key=lambda x: x[0], reverse=True)
  selected = sorted(matched_pages[:max_pages], key=lambda x: x[1])

  output = []
  for _, page_num, text in selected:
    output.append(f"--- PAGE {page_num} ---\n{text[:4000]}")

  return "\n\n".join(output)