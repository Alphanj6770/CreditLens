"""Score support, then apply gates. Presence (P) and verified support (V) are
policy points, not probabilities of anything."""
from . import parse
from .policy import kind, policy_hash

MATCH, CONFLICT, UNRESOLVED, NO_READ, NO_SOURCE = (
    "match", "conflict", "unresolved", "no_read", "no_source")


class PolicyError(ValueError):
    pass


def observation(field, raw=None, box=None, conf=None, method="", oid=None,
                candidates=None, parent=None, **extra):
    """What the document appeared to say. `candidates` keeps competing readings."""
    return {"id": oid or f"obs-{field}", "field": field, "raw": raw, "box": box,
            "conf": conf, "method": method, "candidates": candidates or [],
            "parent": parent, **extra}


def _read(obs, field, policy):
    """-> (value, problem). Two different valid readings are never collapsed."""
    if not obs or not (obs["raw"] or "").strip():
        return None, "no text detected"
    fn = parse.PARSERS[kind(field)]
    raws = [obs["raw"]] + [c["raw"] for c in obs["candidates"]]
    values, error = [], None
    for raw in raws:
        try:
            v = fn(raw)
            if v not in values:
                values.append(v)
        except parse.ParseError as e:
            error = error or str(e)
    if not values:
        return None, error
    if len(values) > 1:
        return None, "competing values: " + ", ".join(dict.fromkeys(raws))
    if obs.get("duplicate"):
        return None, "field is printed more than once"
    value = values[0]
    if kind(field) == "money" and value < 0 and field not in policy["signed"]:
        return None, f"unexpected sign: {obs['raw']!r}"
    return value, None


def evaluate(observations: dict, source: dict, policy: dict) -> dict:
    weights = policy["weights"]
    W = sum(weights.values())
    if W <= 0:
        raise PolicyError("policy has no applicable weight")

    values, problems, seen = {}, {}, {}
    for f in set(weights) | set(policy["equation"]):
        parts = policy["derive"].get(f)
        if parts:
            got = [_read(observations.get(p), p, policy) for p in parts]
            seen[f] = all((observations.get(p) or {}).get("raw") for p in parts)
            bad = next((e for _, e in got if e), None)
            values[f], problems[f] = (None, bad) if bad else (sum(v for v, _ in got), None)
        else:
            values[f], problems[f] = _read(observations.get(f), f, policy)
            seen[f] = bool(((observations.get(f) or {}).get("raw") or "").strip())

    checks, present, verified = [], 0, 0
    for f, w in weights.items():
        expected = source.get(f)
        if not seen[f]:
            state = NO_READ
        elif values[f] is None:
            state = UNRESOLVED
        elif expected is None:
            state = NO_SOURCE
        else:
            aliases = source.get("merchant_aliases", []) if f == "merchant" else []
            accepted = [expected, *aliases]
            if f == "merchant":
                accepted = [parse.name(a) for a in accepted]
            state = MATCH if values[f] in accepted else CONFLICT
        present += w if seen[f] else 0
        verified += w if state == MATCH else 0
        checks.append({"field": f, "state": state, "weight": w, "value": values[f],
                       "expected": expected, "critical": f in policy["critical"],
                       "problem": problems[f]})

    missing = [f for f in policy["equation"] if values[f] is None]
    residual = None if missing else sum(s * values[f] for f, s in policy["equation"].items())
    P, V = 100 * present / W, 100 * verified / W

    # Ordered so the first blocker is the one a reviewer should open first.
    blockers = []
    def block(code, field, msg):
        blockers.append({"code": code, "field": field, "message": msg})
    for c in sorted(checks, key=lambda c: (c["state"] != CONFLICT, not c["critical"], -c["weight"])):
        f = c["field"]
        if c["state"] == CONFLICT:
            block("CONFLICT", f, f"{f} on the document disagrees with the order record")
        elif c["state"] != MATCH and (c["critical"] or c["state"] in (NO_READ, UNRESOLVED)):
            why = "no independent record to compare" if c["state"] == NO_SOURCE else c["problem"]
            block(c["state"].upper(), f, f"{f}: {why}")
    if missing:
        for f in missing:
            block("EQUATION_UNRESOLVED", f, f"cannot check the sum: {f}: {problems[f]}")
    elif residual:
        block("SUM_MISMATCH", "total", f"unexplained difference of INR {parse.rupees(residual)}")
    if V < policy["threshold"]:
        block("BELOW_THRESHOLD", None, f"verified support {V:g} is below {policy['threshold']}")

    return {
        "route": "REVIEW" if blockers else "PREPARED",
        "presence": round(P, 2), "verified": round(V, 2),
        "residual_paise": residual,
        "equation": {f: {"sign": s, "value": values[f]} for f, s in policy["equation"].items()},
        "checks": checks, "blockers": blockers,
        "excluded": policy["excluded"],
        "policy_id": policy["id"], "policy_hash": policy_hash(policy),
        "parser": parse.PARSER_VERSION,
    }
