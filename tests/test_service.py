import base64
import time

import pytest
from fastapi.testclient import TestClient

from creditlens import ocr, pipeline, receipts as R
from creditlens.policy import POLICIES, needed_fields
from creditlens.service import Worker, create_app
from creditlens.store import Store

SRC = {k: R.ORDER[k] for k in ("merchant", "day", "reference", "total", "tax")}
A, B = {"Authorization": "Bearer aaa"}, {"Authorization": "Bearer bbb"}


def native_extract(doc, policy_id):
    """Same contract as pipeline.extract, reading PDF text so CI needs no OCR."""
    pipeline.load(doc)
    obs = R.extract(ocr.native_words(doc), needed_fields(POLICIES[policy_id]), "native")
    return {"observations": obs, "page_png": b"\x89PNG", "page_size": list(R.SIZE), "meta": {}}


def make(store=None, extract=native_extract, **kw):
    store = store or Store()
    return store, TestClient(create_app(store, {"aaa": "A", "bbb": "B"}, Worker(store, extract, isolated=False, **kw)))


@pytest.fixture
def api():
    store, c = make()
    with c:
        c.store = store
        yield c


def body(case="clean", **kw):
    return {"source": SRC, "policy_id": R.POLICY, "consent_scope": "synthetic",
            "document_b64": base64.b64encode(R.case_pdf(case)).decode(), **kw}


def submit(c, case="clean", key="key-00001", h=A, **kw):
    return c.post("/cases", json=body(case, **kw), headers={**h, "Idempotency-Key": key})


def finish(c, rid, h=A):
    for _ in range(400):
        r = c.get(f"/runs/{rid}", headers=h).json()
        if r["status"] in ("DONE", "FAILED"):
            return r
        time.sleep(.02)
    raise AssertionError("run did not finish")


def run_case(c, case="clean", key="key-00001", **kw):
    cid = submit(c, case, key).json()["case_id"]
    return cid, finish(c, c.post(f"/cases/{cid}/runs", json=kw, headers=A).json()["run_id"])


def review(c, rid, rev=1, **kw):
    b = {"reviewer": "R", "expected_revision": rev, "reason": "OCR_ERROR", "conclusion": "needs_more_evidence", **kw}
    return c.post(f"/runs/{rid}/reviews", json=b, headers=A)


def test_duplicate_submission(api):
    a, b = submit(api), submit(api)
    assert (a.status_code, b.status_code) == (201, 200) and a.json()["case_id"] == b.json()["case_id"]
    assert submit(api, "bad_sum").status_code == 409


def test_run_and_result(api):
    _, r = run_case(api, "bad_sum")
    assert r["result"]["evaluation"]["blockers"][0]["code"] == "SUM_MISMATCH"
    assert api.get(r["page_url"]).status_code == 200


def test_cross_tenant_and_auth(api):
    cid, r = run_case(api)
    for resp in (api.get(f"/runs/{r['run_id']}", headers=B), api.post(f"/cases/{cid}/runs", headers=B),
                 api.delete(f"/cases/{cid}", headers=B),
                 api.post(f"/runs/{r['run_id']}/reviews", headers=B, json={"reviewer": "x", "expected_revision": 1,
                          "reason": "OCR_ERROR", "conclusion": "supported"})):
        assert resp.status_code == 404
    assert api.get("/cases", headers=B).json() == []
    assert api.get("/cases").status_code == 401
    assert api.get("/cases", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_expired_and_forged_links(api, monkeypatch):
    _, r = run_case(api)
    url = r["page_url"]
    assert api.get(url.replace("t=A", "t=B")).status_code == 403
    assert api.get(url[:-1] + ("0" if url[-1] != "0" else "1")).status_code == 403
    now = time.time()
    monkeypatch.setattr("creditlens.service.time.time", lambda: now + 3600)
    assert api.get(url).status_code == 410


def test_corrections_version_and_preserve_original(api):
    _, r = run_case(api, "unreadable")
    rid = r["run_id"]
    x = review(api, rid, corrections=[{"field": "total", "raw": "1180.00"}], conclusion="supported")
    assert x.status_code == 201 and x.json()["evaluation"]["route"] == "PREPARED"
    h = api.get(f"/runs/{rid}", headers=A).json()["history"]
    assert h[0]["observations"]["total"]["raw"] == "22?" and h[0]["evaluation"]["route"] == "REVIEW"
    new = h[1]["observations"]["total"]
    assert new["parent"] == h[0]["observations"]["total"]["id"] and new["actor"] == "R" and new["at"]
    assert review(api, rid, rev=1).status_code == 409      # simultaneous correction loses


def test_store_rejects_racing_revision(api):
    from creditlens.store import Conflict
    _, r = run_case(api)
    api.store.add_revision("A", r["run_id"], 1, {}, {}, {})
    with pytest.raises(Conflict):
        api.store.add_revision("A", r["run_id"], 1, {}, {}, {})


def test_review_validation(api):
    _, r = run_case(api, "bad_sum")
    assert review(api, r["run_id"], conclusion="supported").status_code == 422
    assert review(api, r["run_id"], corrections=[{"field": "total", "raw": "22?"}]).status_code == 422
    assert review(api, r["run_id"], corrections=[{"field": "nope", "raw": "1"}]).status_code == 422
    assert review(api, r["run_id"], reviewer="").status_code == 422


def test_policy_rollback_replays(api):
    cid, first = run_case(api)
    new = finish(api, api.post(f"/cases/{cid}/runs", json={"policy_id": "no-tax-check/v1"}, headers=A).json()["run_id"])
    back = finish(api, api.post(f"/cases/{cid}/runs", json={"policy_id": R.POLICY}, headers=A).json()["run_id"])
    ev = lambda r: r["result"]["evaluation"]
    assert ev(new)["policy_hash"] != ev(first)["policy_hash"] and ev(back) == ev(first)


def test_restart_after_partial_write():
    store = Store()
    cid, _ = store.create_case("A", "k" * 8, SRC, R.POLICY, {"id": None, "evidence": []}, R.case_pdf("clean"))
    rid = store.create_run("A", cid, POLICIES[R.POLICY])
    assert store.start(rid)         # worker died here
    _, c = make(store)
    with c:
        r = finish(c, rid)
    assert r["status"] == "DONE" and r["attempts"] == 2 and len(r["history"]) == 1


def test_failures_never_look_like_evidence():
    def boom(*_):
        raise RuntimeError("secret text")
    _, c = make(extract=boom)
    with c:
        _, r = run_case(c)
    assert (r["status"], r["infrastructure_error"], r["result"]) == ("FAILED", "WORKER_ERROR", None)


def test_timeout_retries_once_with_same_run():
    calls = []
    def slow(*_):
        calls.append(1)
        raise TimeoutError
    _, c = make(extract=slow)
    with c:
        _, r = run_case(c)
    assert (r["infrastructure_error"], r["attempts"], len(calls)) == ("TIMEOUT", 2, 2)


def test_bad_documents(api):
    for i, (doc, code) in enumerate([(b"MZ\x90", "UNSUPPORTED_TYPE"), (b"%PDF-1.7 junk", "CORRUPT_PDF"),
                                     (b"\x89PNG\r\n\x1a\nxx", "CORRUPT_IMAGE")]):
        b = body(document_b64=base64.b64encode(doc).decode())
        cid = api.post("/cases", json=b, headers={**A, "Idempotency-Key": f"bad-{i}-0000"}).json()["case_id"]
        r = finish(api, api.post(f"/cases/{cid}/runs", headers=A).json()["run_id"])
        assert (r["status"], r["infrastructure_error"]) == ("FAILED", code)


def test_delete_removes_every_derivative(tmp_path):
    db = tmp_path / "x.db"
    store, c = make(Store(str(db)))
    with c:
        cid, r = run_case(c)
        assert c.delete(f"/cases/{cid}", headers=A).status_code == 204
        assert c.get(f"/runs/{r['run_id']}", headers=A).status_code == 404
        assert c.get(r["page_url"]).status_code == 404
        for t in ("cases", "runs", "revisions"):
            assert store.db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] == 0
        raw = b"".join(p.read_bytes() for p in tmp_path.iterdir())
        assert b"Asha Stationery" not in raw and b"%PDF-" not in raw


def test_logs_exclude_document_text(api, caplog):
    caplog.set_level("INFO", "creditlens")
    run_case(api)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "run=" in text and "Asha" not in text and "004217" not in text


def test_contract_and_consent(api):
    assert submit(api, consent_scope="whatever").status_code == 422
    cid = submit(api, contract_id="delivery_disputed/v1",
                 evidence=[{"id": "o", "role": "order", "sha": "1"}]).json()["case_id"]
    r = finish(api, api.post(f"/cases/{cid}/runs", headers=A).json()["run_id"])
    assert r["evidence_contract"]["assertions"][0]["missing"] == ["fulfilment"]


@pytest.mark.ocr
def test_isolated_worker_end_to_end():
    store = Store()
    with TestClient(create_app(store, {"aaa": "A"}, Worker(store))) as c:
        _, r = run_case(c, "bad_sum")
        assert r["status"] == "DONE", r
        assert r["result"]["evaluation"]["residual_paise"] == 10000


@pytest.mark.ocr
def test_isolated_worker_hard_timeout():
    store = Store()
    with TestClient(create_app(store, {"aaa": "A"}, Worker(store, timeout=.01))) as c:
        _, r = run_case(c)
        assert r["infrastructure_error"] == "TIMEOUT" and r["attempts"] == 2
