"""Versioned, invented research policies. None of this is a payment-network rule.

A template states which printed fields exist and how they add up. It is declared
with the case, never picked because its equation happens to balance.
"""
import hashlib
import json

_WEIGHTS = {"merchant": 15, "day": 15, "reference": 30, "total": 30, "tax": 10}
_BASE = {
    "weights": _WEIGHTS,
    "critical": ["reference", "total"],
    "threshold": 90,
    "signed": [],
    "derive": {},
    "excluded": {},
}


def _p(pid, equation, **kw):
    return {**_BASE, "id": pid, "equation": equation, **kw}


POLICIES = {p["id"]: p for p in [
    # equation: signed terms that must sum to exactly zero paise
    _p("base-tax/v1", {"total": 1, "base": -1, "tax": -1}),
    _p("discount/v1", {"total": 1, "base": -1, "discount": 1, "tax": -1}),
    _p("split-gst/v1", {"total": 1, "base": -1, "cgst": -1, "sgst": -1},
       derive={"tax": ["cgst", "sgst"]}),
    # Tax is a disclosure inside the item total; adding it again would be wrong.
    _p("tax-inclusive/v1", {"total": 1, "items": -1}),
    _p("round-off/v1", {"total": 1, "base": -1, "tax": -1, "roundoff": -1}, signed=["roundoff"]),
    # Same evidence, different policy: tax is excluded and says why.
    _p("no-tax-check/v1", {"total": 1, "base": -1, "tax": -1},
       weights={k: v for k, v in _WEIGHTS.items() if k != "tax"},
       excluded={"tax": "order system does not record tax"}),
]}

KINDS = {"merchant": "name", "day": "day", "reference": "reference"}


def kind(field: str) -> str:
    return KINDS.get(field, "money")


def policy_hash(policy: dict) -> str:
    return hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()[:16]


def needed_fields(policy: dict) -> list[str]:
    """Every field that must be read from the page."""
    out = [f for f in policy["weights"] if f not in policy["derive"]]
    for f in policy["equation"]:
        if f not in out:
            out.append(f)
    return out
