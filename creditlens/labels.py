"""Label-based extraction for layouts whose field positions are unknown.

1 group words into lines, 2 find label phrases by semantic role, 3 take the
value to the right, else directly below, 4 keep every competing candidate.
Roles such as `tendered` exist so a wrong amount is recognised as something else.
"""
import re
from difflib import SequenceMatcher

from . import ocr, parse
from .policy import kind, needed_fields
from .receipts import join
from .score import observation

PHRASES = {
    "total": ["total", "grand total", "invoice total", "total amount", "amount payable",
              "total payable", "net payable", "bill total"],
    "base": ["base", "base amount", "subtotal", "sub total", "taxable value", "taxable amount",
             "taxable value before discount", "net amount"],
    "tax": ["tax", "gst", "igst", "tax amount", "gst included", "total tax", "gst 18%"],
    "cgst": ["cgst", "cgst 9%"], "sgst": ["sgst", "sgst 9%"],
    "discount": ["discount"], "roundoff": ["round off", "rounding"],
    "items": ["item total", "item total tax incl", "items total"],
    "reference": ["order ref", "order reference", "order id", "order no", "order number"],
    "day": ["date", "bill date", "invoice date", "issued on", "order date"],
    # distractors: recognised so they are never mistaken for the fields above
    "receipt_no": ["receipt no", "bill no", "invoice number", "invoice no", "document no"],
    "payment_ref": ["payment ref", "payment reference", "payment id", "refund reference"],
    "tendered": ["cash tendered", "amount tendered", "amount paid"],
    "change": ["change", "change due"], "balance": ["balance due"],
}
_INDEX = {re.sub(r"[^a-z0-9%]", "", p): role for role, ps in PHRASES.items() for p in ps}
MIN_SIM = 0.84
DOC_WORDS = {"INVOICE", "RECEIPT", "BILL"}   # document type, not a merchant
SHAPE = {"money": re.compile(r"\d.*\d|\d"), "reference": re.compile(r"\d{3,}"), "day": re.compile(r"\d")}


def lines(words):
    out = []
    for w in sorted(words, key=lambda w: (w["box"][1] + w["box"][3]) / 2):
        cy, h = (w["box"][1] + w["box"][3]) / 2, w["box"][3] - w["box"][1]
        for ln in reversed(out[-3:]):
            if abs(ln["cy"] - cy) < .5 * max(min(h, ln["h"]), 5):
                ln["words"].append(w)
                n = len(ln["words"])
                ln["cy"] += (cy - ln["cy"]) / n
                ln["h"] = max(ln["h"], h)
                break
        else:
            out.append({"cy": cy, "h": h, "words": [w]})
    for ln in out:
        ln["words"].sort(key=lambda w: w["box"][0])
    return out


def _role(text):
    key = re.sub(r"[^a-z0-9%]", "", text.lower())
    if key in _INDEX:
        return _INDEX[key], 1.0
    if len(key) < 4 or key.upper() in DOC_WORDS:     # "INVOICE" is not "invoice no"
        return None, 0
    p = max(_INDEX, key=lambda p: SequenceMatcher(None, key, p).ratio())
    s = SequenceMatcher(None, key, p).ratio()
    return (_INDEX[p], s) if s >= MIN_SIM and len(p) >= 4 else (None, 0)


def find_labels(lns):
    """Longest phrase wins, scanning left to right."""
    found = []
    for li, ln in enumerate(lns):
        ws, i = ln["words"], 0
        while i < len(ws):
            best = None
            for n in range(min(4, len(ws) - i), 0, -1):
                span = ws[i:i + n]
                if any(b["box"][0] - a["box"][2] > 18 for a, b in zip(span, span[1:])):
                    continue
                role, s = _role(" ".join(w["text"] for w in span))
                if role and (best is None or s > best[1] + .05):
                    best = (role, s, n)
            if best:
                role, s, n = best
                box = join(ws[i:i + n])[1]
                found.append({"role": role, "sim": s, "line": li, "start": i, "end": i + n, "box": box})
                i += n
            else:
                i += 1
    return found


def _value_words(ws, k):
    """Leading run of value-looking words (allows 'Rs. 1,180.00', '14 Nov 2026')."""
    out = []
    for w in ws:
        if out and w["box"][0] - out[-1]["box"][2] > 14:
            break
        out.append(w)
    text = " ".join(w["text"] for w in out)
    return out if out and SHAPE[k].search(text) else []


def _candidates(lns, labels, role):
    k, out = kind(role), []
    for lb in (l for l in labels if l["role"] == role):
        ln = lns[lb["line"]]
        stop = min([l["start"] for l in labels if l["line"] == lb["line"] and l["start"] >= lb["end"]],
                   default=len(ln["words"]))
        right = ln["words"][lb["end"]:stop]
        # Tolerate stray label residue such as '%' or ')' before the value.
        for skip in range(min(4, len(right))):
            hit = _value_words(right[skip:], k)
            if hit and (skip == 0 or right[skip]["box"][0] - right[skip - 1]["box"][2] > 14):
                break
        else:
            hit = []
        if not hit and lb["line"] + 1 < len(lns):
            nxt = lns[lb["line"] + 1]
            x0, x1 = lb["box"][0] - 6, lb["box"][2] + 40
            if nxt["cy"] - ln["cy"] < 30:
                below = [w for w in nxt["words"] if x0 <= w["box"][0] <= x1]
                if not any(l["line"] == lb["line"] + 1 and l["box"][0] < x1 and l["box"][2] > x0 for l in labels):
                    hit = _value_words(below, k)
        raw, box, conf = join(hit)
        out.append({"raw": raw, "box": box, "conf": conf, "label": lb["box"], "sim": lb["sim"]})
    return out


def _strip(raw):
    return re.sub(r"^[^\w₹+\-]+|[|_:]+$", "", raw).strip() if raw else raw


def extract(words, policy, method="ocr") -> tuple[dict, dict]:
    """-> (observations, label boxes per field)."""
    lns = lines(words)
    labels = find_labels(lns)
    obs, where = {}, {}
    first = min((l["line"] for l in labels), default=len(lns))
    for f in needed_fields(policy):
        if f == "merchant":
            heads = [[w for w in ln["words"] if w["text"].upper() not in DOC_WORDS] for ln in lns[:first]]
            heads = [ws for ws in heads if ws and re.search(r"[A-Za-z]{3}", join(ws)[0])]
            ws = max(heads, key=lambda ws: max(w["box"][3] - w["box"][1] for w in ws), default=[])
            raw, box, conf = join(ws)
            obs[f] = observation(f, raw, box, conf, method)
            continue
        cands = _candidates(lns, labels, f)
        if cands:
            where[f] = cands[0]["label"]
        got = [{**c, "raw": _strip(c["raw"])} for c in cands if c["raw"]]
        got = [c for c in got if c["raw"]]
        if not got:
            obs[f] = observation(f, method=method)
            continue
        h = got[0]
        obs[f] = observation(f, h["raw"], h["box"], h["conf"], method, sim=h["sim"], candidates=[
            {"raw": c["raw"], "box": c["box"], "conf": c["conf"], "kept": "same label role"} for c in got[1:]])
    return obs, where


def unusable(o, policy) -> bool:
    """Empty or malformed: decided from the document alone, never from the order."""
    if not o or not o["raw"]:
        return True
    try:
        v = parse.PARSERS[kind(o["field"])](o["raw"])
    except parse.ParseError:
        return True
    return kind(o["field"]) == "money" and v < 0 and o["field"] not in policy["signed"]


def add_reading(obs, field, new):
    """Attach a retry. A valid old value is never overwritten; both are kept."""
    old = obs.get(field) or observation(field)
    if not new or not new["raw"]:
        return
    prior = [{"raw": old["raw"], "box": old["box"], "conf": old["conf"], "kept": "first read, unusable"}] \
        if old["raw"] else []
    obs[field] = {**new, "parent": old["id"], "history": old.get("history", []) + prior}


def retry(img, scale, obs, where, policy, limit=6) -> int:
    """Bounded targeted re-reads for unusable fields. Returns OCR calls spent."""
    bad = [f for f in needed_fields(policy) if unusable(obs.get(f), policy)]
    if not bad:
        return 0
    calls = 0
    big = None
    # No label found: one second full-page pass at another scale to locate it.
    if any(f not in where and f != "merchant" for f in bad):
        big = img.resize((img.width * 2, img.height * 2), 3)
        o2, w2 = extract(ocr.read(big, scale * 2, 4), policy, "retry-page")
        calls += 1
        for f in bad:
            if f not in where and f in w2:
                where[f] = w2[f]
                if not unusable(o2[f], policy):
                    add_reading(obs, f, {**o2[f], "id": f"obs-{f}-retry"})
    for f in bad:
        if calls >= limit or f not in where or not unusable(obs[f], policy):
            continue
        x0, y0, x1, y1 = where[f]
        h = max(y1 - y0, 8)
        W = img.width / scale
        for region in ((x1 + 2, y0 - h * .5, W - 8, y1 + h * .5), (x0 - 4, y1 + 1, x1 + 90, y1 + h * 2.6)):
            if calls >= limit:
                break
            try:
                big = big or img.resize((img.width * 2, img.height * 2), 3)
                piece, origin = ocr.crop(big, scale * 2, region)
            except ValueError:
                continue
            raw, box, conf = join(ocr.read(piece, scale * 2, 7, origin))
            calls += 1
            new = observation(f, _strip(raw), box, conf, "retry-crop", oid=f"obs-{f}-retry", sim=1.0)
            if not unusable(new, policy):
                add_reading(obs, f, new)
                break
    return calls
