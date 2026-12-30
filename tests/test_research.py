import io
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from creditlens import experiment as X, labels, layouts, ocr, uncertainty, vlm
from creditlens.policy import POLICIES, needed_fields
from creditlens.score import evaluate, observation


@pytest.fixture(scope="module")
def bench():
    return list(layouts.generate(per_family=4))


def _words(canvas):
    import pymupdf
    pdf = canvas.doc.tobytes()
    return ocr.native_words(pdf)


def test_benchmark_shape_and_splits(bench):
    assert len(bench) == 6 * 4 * 4
    assert set(Counter(g["condition"] for *_, g in bench).values()) == {24}
    by = {}
    for *_, g in bench:
        by.setdefault(g["order"], set()).add(g["split"])
    assert all(len(s) == 1 for s in by.values())        # no order crosses splits
    pools = [set(v) for v in layouts._FIRST.values()]
    assert len(set().union(*pools)) == sum(map(len, pools))


def test_public_case_leaks_nothing(bench):
    for cid, _, pub, g in bench:
        assert set(pub) == {"case_id", "policy_id", "source"}
        assert g["condition"] not in str(pub) and g["family"] not in cid


def test_generation_is_deterministic(bench):
    again = list(layouts.generate(per_family=4))
    assert [b[1] for b in bench] == [b[1] for b in again]


@pytest.mark.parametrize("fam", list(layouts.SPLIT))
def test_label_extraction_on_perfect_text(fam):
    """With perfect recognition, clean facts must verify on every family."""
    import random
    f = layouts.make_facts(fam, random.Random(3))
    p = POLICIES[layouts.POLICY[fam]]
    obs, _ = labels.extract(_words(layouts.draw(fam, f)), p)
    e = evaluate(obs, {k: f[k] for k in ("merchant", "day", "reference", "total", "tax")}, p)
    assert e["route"] == "PREPARED", e["blockers"]
    f["total"] += 100
    obs, _ = labels.extract(_words(layouts.draw(fam, f)), p)
    assert evaluate(obs, {**f, "total": f["total"]}, p)["residual_paise"] == 100


def test_retry_keeps_history_and_ignores_empty():
    obs = {"total": observation("total", "22?", [0, 0, 1, 1], 40)}
    labels.add_reading(obs, "total", observation("total", None))
    assert obs["total"]["raw"] == "22?"
    labels.add_reading(obs, "total", observation("total", "220.00", oid="n"))
    assert obs["total"]["history"][0]["raw"] == "22?" and obs["total"]["parent"] == "obs-total"


def test_vlm_output_contract():
    f = ["total", "base"]
    assert vlm.parse_output('```json\n{"total":"1180.00","base":null,"evil":"x"}\n```', f) == {"total": "1180.00", "base": None}
    assert vlm.parse_output("not json", f) == {"total": None, "base": None}
    assert vlm.parse_output('{"total": {"a": 1}, "base": true}', f) == {"total": None, "base": None}
    for p in POLICIES.values():
        text = vlm.page_prompt(needed_fields(p))
        assert "expected" not in text.lower() and not any(ch.isdigit() for ch in text)


def test_metrics_denominators():
    rows = [dict(prepared=p, supported=s, seconds=1.0) for p, s in [(1, 1), (1, 0), (0, 0), (0, 1)]]
    m = X.packet_metrics(rows)
    assert (m["coverage"], m["selective_error"], m["escape_rate"], m["avoidable_reviews"]) == (.5, .5, .5, 1)
    assert X.packet_metrics([dict(prepared=0, supported=1, seconds=1.0)])["selective_error"] is None
    assert X.cer("1180", "1780") == .25 and X.cer("", "12") == 1


def test_uncertainty_numbers():
    assert uncertainty.upper_bound(0, 100) == pytest.approx(1 - .05 ** .01, abs=1e-9)
    assert uncertainty.cheapest(.039) == "PREPARE" and uncertainty.cheapest(.04) == "REVIEW"
    assert uncertainty.cheapest(0.0, blocked=True) == "REVIEW"
    assert sum(b[2] for b in uncertainty.reliability(np.array([0, .5, 1.0]), np.array([0, 1, 1]))) == 3


@pytest.mark.ocr
def test_ocr_reads_a_clean_benchmark_page(bench):
    _, png, pub, _ = next(b for b in bench if b[3]["condition"] == "clean" and b[3]["family"] == "L1")
    p = POLICIES[pub["policy_id"]]
    img = Image.open(io.BytesIO(png)).convert("RGB")
    obs, _ = labels.extract(ocr.read(img, 2), p)
    assert evaluate(obs, pub["source"], p)["route"] == "PREPARED"


@pytest.mark.ocr
def test_ocr_statement_routes_match_native():
    from creditlens import statements as S
    for n in S.CASES:
        assert S.run(n, "native")["route"] == S.run(n, "ocr")["route"]
