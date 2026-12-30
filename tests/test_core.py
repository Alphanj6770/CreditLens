import pytest

from creditlens import cashflow, contract, matching, parse, receipts as R, statements as S
from creditlens.ocr import native_words
from creditlens.policy import POLICIES, needed_fields
from creditlens.score import PolicyError, evaluate, observation


def run(name, policy=None, source=None):
    disc = name in R.DISCOUNT_CASES
    p = POLICIES[policy or ("discount/v1" if disc else R.POLICY)]
    obs = R.extract(native_words(R.case_pdf(name)), needed_fields(p), "native")
    return evaluate(obs, source or (R.DISCOUNT_ORDER if disc else R.ORDER), p)


# Page 6 of the guide.
@pytest.mark.parametrize("name,P,V,route,code", [
    ("clean", 100, 100, "PREPARED", None),
    ("wrong_total", 100, 70, "REVIEW", "CONFLICT"),
    ("wrong_reference", 100, 70, "REVIEW", "CONFLICT"),
    ("blank_tax", 90, 90, "REVIEW", "EQUATION_UNRESOLVED"),
    ("blank_reference", 70, 70, "REVIEW", "NO_READ"),
    ("unreadable", 100, 70, "REVIEW", "UNRESOLVED"),
    ("bad_sum", 100, 100, "REVIEW", "SUM_MISMATCH"),
    ("different_day", 100, 85, "REVIEW", "CONFLICT"),
    ("no_base", 100, 100, "REVIEW", "EQUATION_UNRESOLVED"),
])
def test_nine_receipts(name, P, V, route, code):
    e = run(name)
    assert (e["presence"], e["verified"], e["route"]) == (P, V, route)
    assert code is None or code in [b["code"] for b in e["blockers"]]


def test_threshold_counts_from_the_guide():
    es = [run(n) for n in R.CASES]
    assert sum(e["presence"] >= 90 for e in es) == 8
    assert sum(e["verified"] >= 90 for e in es) == 4
    assert sum(e["route"] == "PREPARED" for e in es) == 1
    assert run("bad_sum")["residual_paise"] == 10000


@pytest.mark.parametrize("name,route,text", [
    ("discount", "PREPARED", None), ("discount_zero", "PREPARED", None),
    ("discount_absent", "REVIEW", "no text"), ("discount_wrong_sign", "REVIEW", "unexpected sign"),
    ("discount_twice", "REVIEW", "more than once")])
def test_discount_ticket(name, route, text):
    e = run(name)
    assert e["route"] == route
    assert text is None or any(text in b["message"] for b in e["blockers"])


def test_hidden_discount_stays_unresolved_under_base_policy():
    e = run("discount", policy="base-tax/v1")
    assert e["route"] == "REVIEW" and e["residual_paise"] == -10000


def test_policy_change_reevaluates_same_evidence():
    src = {**R.ORDER, "tax": None}
    old, new = run("clean", source=src), run("clean", "no-tax-check/v1", src)
    assert old["verified"] == 90 and new["verified"] == 100
    assert "tax" in new["excluded"] and old["policy_hash"] != new["policy_hash"]


def test_missing_comparator_is_not_a_match():
    e = run("clean", source={**R.ORDER, "total": None})
    assert e["route"] == "REVIEW" and e["blockers"][0]["code"] == "NO_SOURCE"
    assert e["presence"] == 100


def test_competing_values_are_never_collapsed():
    obs = R.extract(native_words(R.case_pdf("clean")), needed_fields(POLICIES[R.POLICY]))
    obs["total"]["candidates"] = [{"raw": "1780.00", "box": None, "conf": 90}]
    e = evaluate(obs, R.ORDER, POLICIES[R.POLICY])
    assert e["route"] == "REVIEW" and "1180.00, 1780.00" in e["blockers"][0]["message"]


def test_zero_weight_is_a_policy_error():
    with pytest.raises(PolicyError):
        evaluate({}, {}, {**POLICIES[R.POLICY], "weights": {}})


@pytest.mark.parametrize("raw,paise", [
    ("1,23,456.78", 12345678), ("123,456.78", 12345678), ("₹1,180", 118000), ("Rs. 0.05", 5),
    ("INR 12,34,56,789.00", 12345678900), ("-0.40", -40), ("\u22120.40", -40)])
def test_money(raw, paise):
    assert parse.money(raw) == paise


@pytest.mark.parametrize("raw", ["22?", "1,18.00", "1180.0", "1.180,00", "", "%1,180", "12,3456", "--5", "1 180"])
def test_money_rejects(raw):
    with pytest.raises(parse.ParseError):
        parse.money(raw)


def test_dates_and_references():
    assert parse.day("14/11/2026") == parse.day("14 Nov 2026") == parse.day("2026-11-14") == "2026-11-14"
    with pytest.raises(parse.ParseError):
        parse.day("04/05/2026", dayfirst=None)
    with pytest.raises(parse.ParseError):
        parse.day("31/02/2026")
    assert parse.reference("004217") == "004217"


# Page 16 of the guide, native path.
@pytest.mark.parametrize("name,route,net", [
    ("clean", "BALANCED", 1600000), ("wrong_amount", "REVIEW", 7600000),
    ("coherent_change", "BALANCED", 7600000), ("transfer", "BALANCED", 1600000),
    ("unreadable", "REVIEW", None), ("missing_row", "REVIEW", None)])
def test_statements(name, route, net):
    r = S.run(name, "native")
    assert (r["route"], r["net_movement"], r["independent_source"]) == (route, net, False)


def test_wrong_amount_residual():
    assert S.run("wrong_amount", "native")["issues"][0]["paise"] == -6000000


def test_cashflow_three_numbers():
    c = [{"id": "a", "paise": 1200000}, {"id": "b", "paise": 800000}]
    r = cashflow.supported_inflow(c, {"a": "sale"})
    assert (r["total_credits"], r["supported_sales"], r["unresolved"]) == (2000000, 1200000, 800000)
    assert r["sales_range"] == [1200000, 2000000]
    with pytest.raises(ValueError):
        cashflow.supported_inflow(c, {"zzz": "sale"})


def test_payouts_keep_differences_visible():
    r = cashflow.reconcile_payouts(cashflow.PAYOUT_EVENTS, cashflow.PAYOUT_DEPOSITS)
    assert [p["status"] for p in r["payouts"]] == ["RECONCILED", "RECONCILED", "UNEXPLAINED_DIFFERENCE", "IN_CLEARING"]
    assert r["payouts"][2]["difference"] == -5000 and r["clearing_balance"] == 120000
    assert [d["id"] for d in r["unlinked_deposits"]] == ["D4"]


def rec(i, paise=49900, at="2026-11-14T10:00:00+05:30", **k):
    return {"id": i, "tenant": "t", "currency": "INR", "merchant": "m", "paise": paise, "at": at, **k}


def test_identical_purchases_are_ambiguous_until_referenced():
    tx = [rec("t1"), rec("t2")]
    assert [x["status"] for x in matching.assign([rec("r1"), rec("r2")], tx)] == ["AMBIGUOUS"] * 2
    assert all(x["txn"] for x in matching.greedy([rec("r1"), rec("r2")], tx))   # greedy forces a link
    k = dict(ref_scope="order")
    out = matching.assign([rec("r1", ref="A", **k), rec("r2", ref="B", **k)],
                          [rec("t1", ref="B", **k), rec("t2", ref="A", **k)])
    assert [(x["txn"], x["status"]) for x in out] == [("t2", "LINKED"), ("t1", "LINKED")]


def test_matching_never_forces_or_crosses_scopes():
    r = rec("r")
    for t in (rec("t", tenant="other"), rec("t", currency="USD"), rec("t", paise=-49900), rec("t", merchant="x"),
              rec("t", at="2026-11-30T10:00:00+05:30")):
        assert matching.assign([r], [{**rec("t"), **t}])[0]["status"] == "UNMATCHED"
    # midnight: 18:35 UTC on the 14th is 00:05 IST on the 15th
    assert matching.assign([rec("r", at="2026-11-15T00:05:00+05:30")], [rec("t", at="2026-11-14T18:35:00+00:00")])[0]["txn"] == "t"
    assert matching.assign([r], []) [0]["status"] == "UNMATCHED"


def test_split_payment_needs_links():
    inv = {"id": "I", "paise": 118000}
    pay = [{"id": "a", "paise": 80000}, {"id": "b", "paise": 38000}]
    assert matching.split_payment(inv, pay)["status"] == "WEAK_SUM_MATCH"
    assert matching.split_payment(inv, [{**p, "invoice": "I"} for p in pay])["status"] == "LINKED"


def test_contract_ignores_copies_and_unknown_scenarios():
    two = [{"id": "p1", "role": "payment", "sha": "x"}, {"id": "p2", "role": "payment", "sha": "x"}]
    r = contract.check("possible_duplicate/v1", two)
    assert r["assertions"][0]["missing"] == ["payment"] and r["copies_ignored"] == 1
    two[1]["sha"] = "y"
    assert contract.check("possible_duplicate/v1", two)["assertions"][0]["state"] == "READY_TO_COMPARE"
    assert contract.check(None, two)["status"] == "BLOCKED"


def test_observation_keeps_parent():
    assert observation("total", "1", parent="obs-total")["parent"] == "obs-total"
