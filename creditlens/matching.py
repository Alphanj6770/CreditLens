"""Link receipts to transactions: one-to-one min-cost assignment with an
unmatched option, plus an ambiguity margin from re-solving without each winner."""
from datetime import datetime

import numpy as np
from scipy.optimize import linear_sum_assignment

UNMATCHED = 5.0     # cost of leaving one receipt unmatched
MARGIN = 1.0        # smaller second-best gaps are ambiguous
WINDOW_H = 72
_BIG = 1e6


def edge_cost(r: dict, t: dict) -> float | None:
    """None means ineligible. Records use tz-aware ISO timestamps."""
    if r["tenant"] != t["tenant"] or r["currency"] != t["currency"]:
        return None
    if r["merchant"] not in (t["merchant"], *t.get("aliases", [])):
        return None
    if r["paise"] != t["paise"]:        # signed, so a refund never matches a sale
        return None
    a, b = datetime.fromisoformat(r["at"]), datetime.fromisoformat(t["at"])
    if a.tzinfo is None or b.tzinfo is None:
        raise ValueError("timestamps need a timezone")
    hours = abs((a - b).total_seconds()) / 3600
    if hours > WINDOW_H:
        return None
    if r.get("ref") and t.get("ref"):
        # Identifiers only compare inside one scope (order id vs payment ref).
        if r.get("ref_scope") == t.get("ref_scope"):
            return hours / 72 if r["ref"] == t["ref"] else None
    return 2.0 + hours / 24


def _solve(C, n):
    rows, cols = linear_sum_assignment(C)
    return C[rows, cols].sum(), dict(zip(rows[:n], cols[:n]))


def assign(receipts: list[dict], txns: list[dict]) -> list[dict]:
    n, m = len(receipts), len(txns)
    if not n:
        return []
    C = np.full((n, m + n), _BIG)
    for i, r in enumerate(receipts):
        C[i, m + i] = UNMATCHED
        for j, t in enumerate(txns):
            c = edge_cost(r, t)
            if c is not None:
                C[i, j] = c
    best, sol = _solve(C, n)
    out = []
    for i, r in enumerate(receipts):
        j = sol[i]
        if j >= m:
            out.append({"receipt": r["id"], "txn": None, "status": "UNMATCHED", "margin": None})
            continue
        D = C.copy()
        D[i, j] = _BIG
        margin = float(_solve(D, n)[0] - best)
        ok = margin >= MARGIN
        out.append({"receipt": r["id"], "txn": txns[j]["id"] if ok else None,
                    "status": "LINKED" if ok else "AMBIGUOUS", "margin": round(margin, 3),
                    "candidates": [txns[k]["id"] for k in range(m) if C[i, k] < _BIG]})
    return out


def greedy(receipts, txns) -> list[dict]:
    """Baseline: closest eligible record first, no notion of ambiguity."""
    edges = sorted((c, i, j) for i, r in enumerate(receipts) for j, t in enumerate(txns)
                   if (c := edge_cost(r, t)) is not None)
    got, used = {}, set()
    for _, i, j in edges:
        if i not in got and j not in used:
            got[i] = j
            used.add(j)
    return [{"receipt": r["id"], "txn": txns[got[i]]["id"] if i in got else None}
            for i, r in enumerate(receipts)]


def split_payment(invoice: dict, payments: list[dict]) -> dict:
    """Split tenders need explicit invoice links. A sum match alone stays weak."""
    linked = [p for p in payments if p.get("invoice") == invoice["id"]]
    if linked:
        total = sum(p["paise"] for p in linked)
        ok = total == invoice["paise"]
        return {"status": "LINKED" if ok else "INCOMPLETE", "payments": [p["id"] for p in linked],
                "difference": total - invoice["paise"]}
    weak = sum(p["paise"] for p in payments) == invoice["paise"]
    return {"status": "WEAK_SUM_MATCH" if weak else "UNLINKED", "payments": [], "difference": None}
