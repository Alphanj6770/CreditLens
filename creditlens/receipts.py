"""The nine fixed-layout receipt cases and region-based extraction."""
import pymupdf

from . import ocr
from .score import observation

SIZE = (360, 420)
ORDER = {"id": "O17", "merchant": "Asha Stationery", "day": "2026-11-14",
         "reference": "004217", "total": 118000, "tax": 18000, "currency": "INR"}

ROWS = {"day": ("Date", 120), "reference": ("Order ref", 150),
        "base": ("Base", 220), "discount": ("Discount", 250), "tax": ("Tax", 280),
        "total": ("TOTAL", 330)}
REGIONS = {"merchant": (30, 48, 330, 82)}
REGIONS |= {f: (180, y - 16, 335, y + 8) for f, (_, y) in ROWS.items()}

CLEAN = {"merchant": "Asha Stationery", "day": "2026-11-14", "reference": "004217",
         "base": "1000.00", "tax": "180.00", "total": "1180.00"}
CASES = {
    "clean": {},
    "wrong_total": {"total": "1780.00"},
    "wrong_reference": {"reference": "004271"},
    "blank_tax": {"tax": None},
    "blank_reference": {"reference": None},
    "unreadable": {"total": "22?"},
    "bad_sum": {"base": "900.00"},
    "different_day": {"day": "2026-11-15"},
    "no_base": {"base": None},
}
POLICY = "base-tax/v1"

DISCOUNT_ORDER = {**ORDER, "id": "O18", "reference": "004218", "total": 106200, "tax": 16200}
_D = {**CLEAN, "reference": "004218", "discount": "100.00", "tax": "162.00", "total": "1062.00"}
DISCOUNT_CASES = {
    "discount": {},
    "discount_absent": {"discount": None},
    "discount_zero": {"discount": "0.00", "base": "900.00"},
    "discount_wrong_sign": {"discount": "-100.00"},
    "discount_twice": {"discount": ["100.00", "100.00"]},
}


def make_pdf(fields: dict) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=SIZE[0], height=SIZE[1])
    page.insert_text((40, 72), fields["merchant"], fontsize=17, fontname="hebo")
    page.insert_text((40, 94), "FICTIONAL RECEIPT / NOT A TAX INVOICE", fontsize=8, fontname="helv")
    for f, (label, y) in ROWS.items():
        value = fields.get(f)
        if f == "discount" and f not in fields:
            continue
        size, font = (14, "hebo") if f == "total" else (11, "helv")
        page.insert_text((40, y), label, fontsize=size, fontname=font)
        for i, v in enumerate(value if isinstance(value, list) else [value] if value else []):
            w = pymupdf.get_text_length(v, fontname=font, fontsize=size)
            page.insert_text((320 - w - 75 * i, y), v, fontsize=size, fontname=font)
    page.draw_line((40, 305), (320, 305))
    page.insert_text((40, 385), "Amounts in INR. Synthetic data.", fontsize=8, fontname="helv")
    return doc.tobytes(no_new_id=True)


def case_pdf(name: str) -> bytes:
    if name in DISCOUNT_CASES:
        return make_pdf({**_D, **DISCOUNT_CASES[name]})
    return make_pdf({**CLEAN, **CASES[name]})


def in_region(words, region):
    x0, y0, x1, y1 = region
    hit = [w for w in words if x0 <= (w["box"][0] + w["box"][2]) / 2 <= x1
           and y0 <= (w["box"][1] + w["box"][3]) / 2 <= y1]
    return sorted(hit, key=lambda w: w["box"][0])


def join(words):
    if not words:
        return None, None, None
    b = [w["box"] for w in words]
    box = [min(x[0] for x in b), min(x[1] for x in b), max(x[2] for x in b), max(x[3] for x in b)]
    return " ".join(w["text"] for w in words), box, min(w["conf"] for w in words)


def extract(words: list[dict], fields, method="ocr") -> dict:
    out = {}
    for f in fields:
        hit = in_region(words, REGIONS[f])
        raw, box, conf = join(hit)
        extra = {}
        if f == "discount" and len(hit) > 1:
            raw, box, conf = join(hit[:1])
            extra = {"candidates": [{"raw": w["text"], "box": w["box"], "conf": w["conf"],
                                     "kept": "printed twice"} for w in hit[1:]], "duplicate": True}
        out[f] = observation(f, raw, box, conf, method, **extra)
    return out


def retry_region(pdf: bytes, field: str, scale=4.0, psm=7, margin=0.0) -> dict:
    """Bounded recovery: re-read one known region. Never sees the expected value."""
    x0, y0, x1, y1 = REGIONS[field]
    img, origin = ocr.crop(ocr.render(pdf, scale), scale,
                           (x0 - margin, y0 - margin, x1 + margin, y1 + margin))
    raw, box, conf = join(ocr.read(img, scale, psm, origin))
    return observation(field, raw, box, conf, f"crop-{scale:g}x-psm{psm}", oid=f"obs-{field}-retry")
