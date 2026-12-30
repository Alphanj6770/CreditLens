"""Synthetic benchmark: 300 fictional orders, six layout families, four conditions.

Families are split whole (3 train, 1 calibration, 1 validation, 1 sealed test).
Case IDs are opaque; the condition lives only in the gold file.
"""
import hashlib
import io
import random
from datetime import date, timedelta

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

from .parse import rupees

GENERATOR_VERSION = "gen-1"
SCALE = 2.0
SPLIT = {"L1": "train", "L2": "train", "L3": "train", "L4": "calibration",
         "L5": "validation", "L6": "test"}
POLICY = {"L1": "base-tax/v1", "L2": "split-gst/v1", "L3": "discount/v1",
          "L4": "tax-inclusive/v1", "L5": "base-tax/v1", "L6": "round-off/v1"}
CONDITIONS = ("clean", "benign", "conflict", "insufficient")

# Merchant pools are disjoint across families.
_FIRST = {"L1": ["Asha", "Vihaan", "Meera"], "L2": ["Kaveri", "Lotus", "Neem"],
          "L3": ["Orchid", "Prism", "Quartz"], "L4": ["Saffron", "Tulsi", "Umber"],
          "L5": ["Malhar", "Narmada", "Palash"], "L6": ["Banyan", "Cobalt", "Dhruv"]}
_SECOND = ["Stationery", "Traders", "Kitchen", "Electricals", "Books", "Provisions"]


def indian(p: int) -> str:
    s, f = str(abs(p) // 100), f"{abs(p) % 100:02d}"
    head, tail = s[:-3], s[-3:]
    while len(head) > 2:
        head, tail = head[:-2], head[-2:] + "," + tail
    return ("-" if p < 0 else "") + (head + "," + tail if head else tail) + "." + f


def plain(p: int) -> str:
    return f"{'-' if p < 0 else ''}{abs(p) // 100}.{abs(p) % 100:02d}"


def make_facts(fam: str, rng: random.Random) -> dict:
    base = rng.randrange(20000, 9000000, 100) if rng.random() < .3 else rng.randrange(20000, 900000, 100)
    d = date(2026, 1, 1) + timedelta(days=rng.randrange(360))
    f = {"merchant": f"{rng.choice(_FIRST[fam])} {rng.choice(_SECOND)}", "day": d.isoformat(),
         "reference": f"{rng.randrange(10**6):06d}", "receipt_no": f"{rng.randrange(10**5):05d}",
         "payment_ref": f"{rng.randrange(10**8):08d}", "base": base}
    recompute(fam, f, rng)
    return f


def recompute(fam, f, rng=None):
    base = f["base"]
    if fam == "L2":
        f["cgst"] = f["sgst"] = round(base * .09)
        f["tax"] = f["cgst"] + f["sgst"]
        f["total"] = base + f["tax"]
    elif fam == "L3":
        f.setdefault("discount", rng.choice([0, 10]) * base // 100 if rng else 0)
        f["tax"] = round((base - f["discount"]) * .18)
        f["total"] = base - f["discount"] + f["tax"]
    elif fam == "L4":
        f["items"] = f["total"] = base
        f["tax"] = base - round(base / 1.18)
    else:
        f["tax"] = round(base * .18)
        f["total"] = base + f["tax"]
        if fam == "L6":
            f["roundoff"] = -(f["total"] % 100) if f["total"] % 100 < 50 else 100 - f["total"] % 100
            f["total"] += f["roundoff"]


def other_reference(ref: str, rng) -> str:
    i = rng.randrange(6)
    return ref[:i] + rng.choice([c for c in "0123456789" if c != ref[i]]) + ref[i + 1:]


# --- drawing -------------------------------------------------------------

class Canvas:
    def __init__(self, w, h):
        self.doc = pymupdf.open()
        self.page = self.doc.new_page(width=w, height=h)
        self.gold = {}

    def text(self, x, y, s, size=10, font="helv", right=False, field=None):
        w = pymupdf.get_text_length(s, fontname=font, fontsize=size)
        if right:
            x -= w
        self.page.insert_text((x, y), s, fontsize=size, fontname=font)
        if field:
            self.gold[field] = {"raw": s, "box": [round(v, 2) for v in
                                                (x, y - size * .8, x + w, y + size * .25)]}

    def line(self, y, x0, x1):
        self.page.draw_line((x0, y), (x1, y), width=.6)


def _rows(c, rows, f, x0, x1, y, dy, fmt, size=10, font="helv", bold="hebo", pre=""):
    for label, key in rows:
        big = key == "total"
        s, fn = (size + 2, bold) if big else (size, font)
        if big:
            c.line(y - dy * .62, x0, x1)
        c.text(x0, y, label, s, fn)
        if f.get(key) is not None:
            c.text(x1, y, (pre if big else "") + fmt(f[key]), s, fn, right=True, field=key)
        y += dy
    return y


def draw(fam: str, f: dict) -> Canvas:
    d = date.fromisoformat(f["day"]) if f.get("day") else None
    dmy = d.strftime("%d/%m/%Y") if d else None
    g = {**f, "tendered": None, "change": None}
    if fam == "L1":
        c = Canvas(340, 400)
        c.text(30, 45, f["merchant"], 16, "hebo", field="merchant")
        y = _rows(c, [("Receipt no", "receipt_no"), ("Date", "d"), ("Order ref", "reference")],
                  {**f, "d": f["day"]}, 30, 310, 85, 24, str)
        _rows(c, [("Base amount", "base"), ("Tax", "tax"), ("Total", "total")], f, 30, 310, y + 20, 30, plain)
    elif fam == "L2":
        c = Canvas(270, 430)
        c.text(20, 40, f["merchant"].upper(), 13, "cobo", field="merchant")
        y = _rows(c, [("DATE", "d"), ("BILL NO", "receipt_no"), ("ORDER ID", "reference")],
                  {**f, "d": dmy}, 20, 250, 75, 20, str, 9, "cour", "cobo")
        _rows(c, [("SUBTOTAL", "base"), ("CGST 9%", "cgst"), ("SGST 9%", "sgst"), ("GRAND TOTAL", "total")],
              f, 20, 250, y + 18, 24, plain, 9, "cour", "cobo", "Rs. ")
        c.text(20, 405, "CUSTOMER COPY", 8, "cour")
    elif fam == "L3":
        c = Canvas(460, 420)
        c.text(30, 45, f["merchant"], 17, "tibo", field="merchant")
        c.text(430, 45, "INVOICE", 12, "tiro", right=True)
        y = _rows(c, [("Invoice number", "receipt_no"), ("Invoice date", "d"), ("Order number", "reference")],
                  {**f, "d": d.strftime("%d %b %Y") if d else None}, 30, 260, 85, 22, str, 10, "tiro", "tibo")
        _rows(c, [("Taxable value before discount", "base"), ("Discount", "discount"), ("IGST", "tax"),
                  ("Invoice total", "total")], f, 180, 430, y + 30, 30, indian, 11, "tiro", "tibo", "INR ")
    elif fam == "L4":
        c = Canvas(330, 420)
        c.text(30, 42, f["merchant"], 15, "hebo", field="merchant")
        y = _rows(c, [("Order ID", "reference"), ("Payment ref", "payment_ref"), ("Date", "d")],
                  {**f, "d": dmy}, 30, 300, 80, 24, str)
        y = _rows(c, [("Item total (tax incl.)", "items"), ("GST included", "tax"), ("Amount payable", "total")],
                  f, 30, 300, y + 25, 32, rupees, 11)
        c.text(30, y + 20, "Prices include GST", 8, "helv")
    elif fam == "L5":
        c = Canvas(380, 470)
        c.text(35, 45, f["merchant"], 16, "tibo", field="merchant")
        y = _rows(c, [("Bill date", "d"), ("Bill no", "receipt_no"), ("Order no", "reference")],
                  {**f, "d": d.strftime("%d-%b-%Y") if d else None}, 35, 345, 85, 24, str, 10, "tiro", "tibo")
        shown = f.get("total") or f["base"]
        g["tendered"] = (shown // 50000 + 1) * 50000
        g["change"] = g["tendered"] - shown
        _rows(c, [("Taxable amount", "base"), ("GST 18%", "tax"), ("Total amount", "total"),
                  ("Cash tendered", "tendered"), ("Change due", "change")],
              g, 35, 345, y + 25, 30, indian, 11, "tiro", "tibo")
    else:   # L6, sealed: labels stacked above values in two columns
        c = Canvas(420, 440)
        c.text(30, 45, f["merchant"], 18, "hebo", field="merchant")
        def cell(x, y, label, key, val, size=12, font="helv"):
            c.text(x, y, label, 8.5, "helv")
            if val is not None:
                c.text(x, y + 17, val, size, font, field=key)
        m = lambda k: None if f.get(k) is None else indian(f[k])
        cell(30, 85, "Order reference", "reference", f.get("reference"))
        cell(230, 85, "Payment reference", "payment_ref", f["payment_ref"])
        cell(30, 135, "Issued on", "day", f.get("day"))
        cell(230, 135, "Document no", "receipt_no", f["receipt_no"])
        c.line(170, 30, 390)
        cell(30, 195, "Net amount", "base", m("base"))
        cell(230, 195, "Tax amount", "tax", m("tax"))
        cell(30, 245, "Round off", "roundoff", m("roundoff"))
        cell(230, 245, "Balance due", "balance", "0.00")
        c.line(285, 30, 390)
        cell(30, 312, "Total payable", "total", m("total"), 16, "hebo")
    if "d" in c.gold:
        c.gold["day"] = c.gold.pop("d")
    return c


def degrade(img: Image.Image, rng: random.Random, strength: float) -> Image.Image:
    """Capture quality only. Never touches the underlying facts."""
    w, h = img.size
    k = 1 - .45 * strength * rng.uniform(.6, 1)
    img = img.resize((int(w * k), int(h * k)), Image.BILINEAR).resize((w, h), Image.BICUBIC)
    img = img.rotate(rng.uniform(-1.6, 1.6) * strength, resample=Image.BICUBIC, fillcolor=(255,) * 3)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(.2, .9) * strength))
    a = np.asarray(img, float)
    a = 255 - (255 - a) * (1 - .55 * strength * rng.random())      # faint print
    a += np.random.default_rng(rng.randrange(2**31)).normal(0, 14 * strength, a.shape)
    return Image.fromarray(a.clip(0, 255).astype("uint8"))


def generate(per_family=50, seed=20261230):
    """Yield (case_id, png_bytes, public_case, gold)."""
    for fam in SPLIT:
        for i in range(per_family):
            rng = random.Random(f"{seed}/{fam}/{i}")
            facts = make_facts(fam, rng)
            for cond in CONDITIONS:
                printed = dict(facts)
                source = {k: facts[k] for k in ("merchant", "day", "reference", "total", "tax")}
                detail = None
                if cond == "conflict":
                    detail = ("reference", "day", "total", "total_and_parts")[i % 4]
                    if detail == "reference":
                        printed["reference"] = other_reference(facts["reference"], rng)
                    elif detail == "day":
                        printed["day"] = (date.fromisoformat(facts["day"]) + timedelta(rng.choice([-1, 1, 7]))).isoformat()
                    elif detail == "total":          # sum no longer works
                        printed["total"] += rng.choice([10000, 5000, 100, 60000])
                    else:                            # document is internally consistent
                        printed["base"] += rng.choice([10000, 5000, 60000])
                        printed.pop("discount", None) if fam == "L3" and not facts["discount"] else None
                        recompute(fam, printed)
                elif cond == "insufficient":
                    addend = "items" if fam == "L4" else "base"
                    detail = ("omit_reference", "omit_total", f"omit_{addend}", "withhold_order_total")[i % 4]
                    if detail.startswith("omit_"):
                        printed[detail[5:]] = None
                    else:
                        source["total"] = None
                c = draw(fam, printed)
                pix = c.page.get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), alpha=False)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                strength = rng.choice([.4, .7, 1.0]) if cond == "benign" else 0
                if strength:
                    img = degrade(img, rng, strength)
                buf = io.BytesIO()
                img.save(buf, "PNG", compress_level=6)    # every condition: same codec
                cid = hashlib.sha256(f"{seed}/{fam}/{i}/{cond}".encode()).hexdigest()[:12]
                public = {"case_id": cid, "policy_id": POLICY[fam], "source": source}
                gold = {"case_id": cid, "order": f"{fam}-{i:03d}", "family": fam, "split": SPLIT[fam],
                        "condition": cond, "detail": detail, "strength": strength,
                        "supported": cond in ("clean", "benign"), "fields": c.gold}
                yield cid, buf.getvalue(), public, gold
