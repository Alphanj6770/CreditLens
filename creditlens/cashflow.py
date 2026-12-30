"""Three numbers that must not be conflated: credits, net movement, supported sales.

Also reconciles processor payouts (gross - refunds - fees - chargebacks) to
deposits, holding timing differences in a clearing account.
"""


def supported_inflow(credits: list[dict], links: dict[str, str]) -> dict:
    """credits: [{id, paise}]; links: credit id -> 'sale' | 'non_sale', set only from
    independent records. A bank label is not a link."""
    ids = [c["id"] for c in credits]
    if len(set(ids)) != len(ids):
        raise ValueError("credit ids must be unique")
    if set(links) - set(ids) or set(links.values()) - {"sale", "non_sale"}:
        raise ValueError("link refers to an unknown credit or class")
    s = {"sale": 0, "non_sale": 0, None: 0}
    for c in credits:
        s[links.get(c["id"])] += c["paise"]
    return {"total_credits": sum(s.values()), "supported_sales": s["sale"],
            "confirmed_non_sales": s["non_sale"], "unresolved": s[None],
            "sales_range": [s["sale"], s["sale"] + s[None]],
            "range_meaning": "scenario range under stated links, not a confidence interval",
            "unresolved_ids": [i for i in ids if i not in links]}


PAYOUT_EVENTS = [
    {"id": "S1", "payout": "P1", "type": "sale", "paise": 500000},
    {"id": "S2", "payout": "P1", "type": "sale", "paise": 300000},
    {"id": "F1", "payout": "P1", "type": "fee", "paise": 16000},
    {"id": "S3", "payout": "P2", "type": "sale", "paise": 450000},
    {"id": "R1", "payout": "P2", "type": "refund", "paise": 30000},
    {"id": "F2", "payout": "P2", "type": "fee", "paise": 9000},
    {"id": "S4", "payout": "P3", "type": "sale", "paise": 200000},
    {"id": "C1", "payout": "P3", "type": "chargeback", "paise": 50000},
    {"id": "F3", "payout": "P3", "type": "fee", "paise": 4000},
    {"id": "S5", "payout": "P4", "type": "sale", "paise": 120000},
]
PAYOUT_DEPOSITS = [
    {"id": "D1", "payout": "P1", "paise": 784000},
    {"id": "D2", "payout": "P2", "paise": 411000},
    {"id": "D3", "payout": "P3", "paise": 141000},   # INR 50.00 short, not explained
    {"id": "D4", "payout": None, "paise": 800000},   # no payout reference
]
_SIGN = {"sale": 1, "refund": -1, "fee": -1, "chargeback": -1}


def reconcile_payouts(events, deposits) -> dict:
    for rows in (events, deposits):
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("duplicate record id")
    out, clearing = [], 0
    for p in sorted({e["payout"] for e in events}):
        parts = dict.fromkeys(_SIGN, 0)
        for e in events:
            if e["payout"] == p:
                parts[e["type"]] += e["paise"]
        expected = sum(_SIGN[k] * v for k, v in parts.items())
        got = [d for d in deposits if d["payout"] == p]
        if not got:
            clearing += expected
            status, diff = "IN_CLEARING", None
        else:
            diff = sum(d["paise"] for d in got) - expected
            status = "RECONCILED" if diff == 0 else "UNEXPLAINED_DIFFERENCE"
        out.append({"payout": p, **parts, "expected": expected,
                    "deposits": [d["id"] for d in got], "difference": diff, "status": status})
    known = {e["payout"] for e in events}
    return {"payouts": out, "clearing_balance": clearing,
            "unlinked_deposits": [d for d in deposits if d["payout"] not in known]}
