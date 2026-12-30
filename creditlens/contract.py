"""Evidence contracts: which independent roles each dispute question needs.

Assertions are modelled, not documents. Copies of one document (same content
hash) and assertions sharing an observation are not independent confirmation.
All scenarios are invented for research.
"""

CONTRACTS = {
    "amount_differs/v1": {
        "A1": {"claim": "receipt total equals order total", "roles": ["receipt", "order"]},
        "A2": {"claim": "receipt is linked to the disputed transaction", "roles": ["transaction_link"]},
    },
    "possible_duplicate/v1": {
        "A1": {"claim": "two distinct payment records exist", "roles": ["payment"], "distinct": 2},
        "A2": {"claim": "order history and reversals were checked", "roles": ["order", "reversal_history"]},
    },
    "refund_pending/v1": {
        "A1": {"claim": "a refund event references the original payment", "roles": ["payment", "refund_event"]},
    },
    "delivery_disputed/v1": {
        "A1": {"claim": "the linked order was fulfilled", "roles": ["order", "fulfilment"]},
    },
    "recurring_charge/v1": {
        "A1": {"claim": "an agreement covers this charge", "roles": ["agreement", "event_timeline"]},
        "A2": {"claim": "cancellation status is known", "roles": ["cancellation_evidence"]},
    },
}


def check(contract_id: str | None, evidence: list[dict]) -> dict:
    """evidence: [{id, role, sha, applicable?}]. Reports what is missing, never a verdict."""
    if contract_id not in CONTRACTS:
        return {"status": "BLOCKED", "reason": "scenario unknown: ask for classification", "assertions": []}
    distinct = {(e["role"], e["sha"]): e for e in evidence}.values()
    out = []
    for aid, a in CONTRACTS[contract_id].items():
        need = a.get("distinct", 1)
        have = {r: [e["id"] for e in distinct if e["role"] == r] for r in a["roles"]}
        missing = [r for r, ids in have.items() if len(ids) < need]
        out.append({"id": aid, "claim": a["claim"], "evidence": have, "missing": missing,
                    "state": "EVIDENCE_MISSING" if missing else "READY_TO_COMPARE"})
    uses = {}
    for a in out:
        for ids in a["evidence"].values():
            for i in ids:
                uses.setdefault(i, []).append(a["id"])
    return {
        "status": "INCOMPLETE" if any(a["missing"] for a in out) else "COMPLETE",
        "assertions": out,
        "shared_observations": {k: v for k, v in uses.items() if len(v) > 1},
        "copies_ignored": len(evidence) - len(distinct),
    }
