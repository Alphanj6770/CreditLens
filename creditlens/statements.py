"""Six statement cases read two ways: native PDF text, and OCR of a raster copy."""
import pymupdf

from . import ocr, parse
from .receipts import in_region, join

SIZE = (560, 340)
COLS = {"label": (40, 230), "credit": (230, 330), "debit": (330, 430), "balance": (430, 530)}
Y0, DY, NROWS = 110, 34, 5
CLEAN = [
    ("Opening", None, None, "10000.00"),
    ("Sale", "12000.00", None, "22000.00"),
    ("Rent", None, "3500.00", "18500.00"),
    ("Transfer to investigate", "8000.00", None, "26500.00"),
    ("Fee", None, "500.00", "26000.00"),
]
CLOSING = "26000.00"


def _sub(i, row):
    return [row if j == i else r for j, r in enumerate(CLEAN)]


CASES = {
    "clean": (CLEAN, CLOSING),
    "wrong_amount": (_sub(1, ("Sale", "72000.00", None, "22000.00")), CLOSING),
    "coherent_change": ([CLEAN[0], ("Sale", "72000.00", None, "82000.00"),
                         ("Rent", None, "3500.00", "78500.00"),
                         ("Transfer to investigate", "8000.00", None, "86500.00"),
                         ("Fee", None, "500.00", "86000.00")], "86000.00"),
    "transfer": (_sub(1, ("Own account transfer", "12000.00", None, "22000.00")), CLOSING),
    "unreadable": (_sub(2, ("Rent", None, "35?0", "18500.00")), CLOSING),
    "missing_row": (_sub(2, None), CLOSING),
}


def make_pdf(rows, closing) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=SIZE[0], height=SIZE[1])
    page.insert_text((40, 50), "FICTIONAL BANK STATEMENT", fontsize=15, fontname="hebo")
    def right(x, y, s, font="helv"):
        w = pymupdf.get_text_length(s, fontname=font, fontsize=11)
        page.insert_text((x - w - 6, y), s, fontsize=11, fontname=font)
    page.insert_text((40, 80), "Description", fontsize=11, fontname="hebo")
    for c in ("credit", "debit", "balance"):
        right(COLS[c][1], 80, c.title(), "hebo")
    for i, row in enumerate(rows):
        if row is None:
            continue
        y = Y0 + i * DY
        page.insert_text((40, y), row[0], fontsize=11, fontname="helv")
        for c, v in zip(("credit", "debit", "balance"), row[1:]):
            if v:
                right(COLS[c][1], y, v)
    y = Y0 + NROWS * DY + 10
    page.insert_text((40, y), "Closing balance", fontsize=11, fontname="hebo")
    right(COLS["balance"][1], y, closing, "hebo")
    return doc.tobytes(no_new_id=True)


def case_pdf(name):
    return make_pdf(*CASES[name])


def extract(words) -> dict:
    def cell(col, y):
        x0, x1 = COLS[col]
        raw, box, conf = join(in_region(words, (x0, y - 16, x1, y + 9)))
        return {"raw": raw, "box": box, "conf": conf}
    return {"rows": [{c: cell(c, Y0 + i * DY) for c in COLS} for i in range(NROWS)],
            "closing": cell("balance", Y0 + NROWS * DY + 10)}


def reconcile(ext: dict) -> dict:
    """Internal consistency only. BALANCED is not evidence that a sale happened."""
    issues, ledger = [], []

    def num(cell, where, required=False):
        if not cell["raw"]:
            if required:
                issues.append({"code": "MISSING_CELL", "where": where})
            return None if required else 0
        try:
            return parse.money(cell["raw"])
        except parse.ParseError:
            issues.append({"code": "UNREADABLE_CELL", "where": where, "raw": cell["raw"]})
            return None

    prev = None
    for i, row in enumerate(ext["rows"]):
        if not any(c["raw"] for c in row.values()):
            issues.append({"code": "MISSING_ROW", "where": f"row {i}"})
            ledger.append(None)
            prev = None
            continue
        credit, debit = num(row["credit"], f"row {i} credit"), num(row["debit"], f"row {i} debit")
        bal = num(row["balance"], f"row {i} balance", True)
        residual = None
        if i and None not in (prev, credit, debit, bal):
            residual = bal - prev - credit + debit
            if residual:
                issues.append({"code": "ROW_RESIDUAL", "where": f"row {i}", "paise": residual})
        ledger.append({"label": row["label"]["raw"], "credit": credit, "debit": debit,
                       "balance": bal, "residual": residual})
        prev = bal

    closing = num(ext["closing"], "closing", True)
    complete = all(r and None not in (r["credit"], r["debit"], r["balance"]) for r in ledger)
    credits = net = None
    if complete:
        credits = sum(r["credit"] for r in ledger)
        net = credits - sum(r["debit"] for r in ledger)
        if closing is not None and ledger[0]["balance"] + net != closing:
            issues.append({"code": "CLOSING_MISMATCH", "where": "closing",
                           "paise": closing - ledger[0]["balance"] - net})
    return {"route": "REVIEW" if issues else "BALANCED", "issues": issues, "ledger": ledger,
            "total_credits": credits, "net_movement": net, "independent_source": False}


def run(name, path: str) -> dict:
    pdf = case_pdf(name)
    words = ocr.native_words(pdf) if path == "native" else ocr.read(ocr.render(pdf, 2), 2)
    ext = extract(words)
    return {**reconcile(ext), "extraction": ext}
