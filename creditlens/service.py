"""Local pilot API: extraction, comparison and routing stay separate functions.

Bearer tokens map to tenants. Logs carry run IDs, timing and error categories
only, never OCR text or identifiers from a document.
"""
import base64
import binascii
import hashlib
import hmac
import json
import logging
import queue
import secrets
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from importlib.resources import files
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from . import contract, parse, pipeline
from .policy import POLICIES, kind, needed_fields
from .score import evaluate, observation
from .store import Conflict, NotFound, Store

log = logging.getLogger("creditlens")
REASONS = ("OCR_ERROR", "WRONG_LAYOUT", "MISSING_PAGE", "UNRESOLVED_CONFLICT")
TIMEOUT_S = 90
LINK_TTL_S = 300


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(Strict):
    """Independent order record. Amounts are integer paise; null means not recorded."""
    merchant: str | None = Field(None, max_length=200)
    merchant_aliases: list[str] = Field([], max_length=20)
    day: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    reference: str | None = Field(None, max_length=40)
    total: int | None = None
    tax: int | None = None


class Evidence(Strict):
    id: str = Field(max_length=64)
    role: str = Field(max_length=64)
    sha: str = Field(max_length=64)


class CaseIn(Strict):
    source: Source
    policy_id: str
    document_b64: str = Field(max_length=7_000_000)
    consent_scope: Literal["synthetic", "authorized_study"]
    contract_id: str | None = None
    evidence: list[Evidence] = Field([], max_length=50)


class RunIn(Strict):
    policy_id: str | None = None


class Correction(Strict):
    field: str
    raw: str | None = Field(max_length=200)


class ReviewIn(Strict):
    reviewer: str = Field(min_length=1, max_length=100)
    expected_revision: int = Field(ge=1)
    reason: Literal[REASONS]
    note: str = Field("", max_length=1000)
    conclusion: Literal["needs_more_evidence", "supported", "discrepancy_confirmed"]
    corrections: list[Correction] = Field([], max_length=20)


class Worker:
    """One queue thread feeding one isolated process with a hard timeout."""

    def __init__(self, store, extract=pipeline.extract, timeout=TIMEOUT_S, isolated=True):
        self.store, self.extract, self.timeout, self.isolated = store, extract, timeout, isolated
        self.q, self.pool = queue.Queue(), None
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        for item in self.store.recover():
            self.q.put(item)
        self.thread.start()

    def stop(self):
        self.q.put(None)
        self.thread.join(5)
        self._kill()

    def _kill(self):
        pool, self.pool = self.pool, None
        if pool:
            for p in list((getattr(pool, "_processes", None) or {}).values()):
                p.kill()
            pool.shutdown(wait=False, cancel_futures=True)

    def _call(self, doc, policy_id):
        if not self.isolated:
            return self.extract(doc, policy_id)
        self.pool = self.pool or ProcessPoolExecutor(1)
        try:
            return self.pool.submit(self.extract, doc, policy_id).result(self.timeout)
        except (TimeoutError, BrokenProcessPool):
            self._kill()
            raise

    def _loop(self):
        while (item := self.q.get()) is not None:
            try:
                self.process(*item)
            except Exception as e:      # keep serving; the run stays visible as unfinished
                log.error("run=%s worker_error=%s", item[1], type(e).__name__)

    def process(self, tenant, rid):
        if not self.store.start(rid):
            return
        t = time.perf_counter()
        try:
            run = self.store.run(tenant, rid)
            policy = json.loads(run["policy"])
            doc = self.store.case(tenant, run["case_id"])["doc"]
            result = self._call(doc, policy["id"])
            self.store.finish(tenant, rid, result, evaluate(result["observations"], json.loads(run["source"]), policy))
            code = "DONE"
        except NotFound:
            return      # deleted while running
        except pipeline.BadDocument as e:
            code = str(e)
            self.store.fail(rid, code)
        except TimeoutError:
            if self.store.run(tenant, rid)["attempts"] < 2:
                self.store.requeue(rid)     # one retry, same run identity
                self.q.put((tenant, rid))
                code = "TIMEOUT_RETRY"
            else:
                code = "TIMEOUT"
                self.store.fail(rid, code)
        except Exception as e:
            code = "WORKER_ERROR"
            self.store.fail(rid, code)
            log.error("run=%s exception=%s", rid, type(e).__name__)
        log.info("run=%s status=%s seconds=%.2f", rid, code, time.perf_counter() - t)


def create_app(store: Store, tokens: dict[str, str], worker: Worker | None = None) -> FastAPI:
    worker = worker or Worker(store)
    link_key = secrets.token_bytes(32)

    @asynccontextmanager
    async def life(_):
        worker.start()
        yield
        worker.stop()

    app = FastAPI(title="CreditLens", lifespan=life, docs_url=None, redoc_url=None)

    @app.exception_handler(NotFound)
    async def _nf(*_):      # same answer for absent and other-tenant objects
        return Response('{"detail":"not found"}', 404, media_type="application/json")

    @app.exception_handler(Conflict)
    async def _cf(_, e):
        return Response(json.dumps({"detail": str(e)}), 409, media_type="application/json")

    def tenant(authorization: str = Header("")) -> str:
        given = authorization.removeprefix("Bearer ").encode()
        for tok, name in tokens.items():
            if hmac.compare_digest(given, tok.encode()):
                return name
        raise HTTPException(401, "invalid token")

    def sign(t, rid, exp):
        return hmac.new(link_key, f"{t}|{rid}|{exp}".encode(), hashlib.sha256).hexdigest()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse(files("creditlens").joinpath("web/index.html").read_text("utf8"), headers={
            "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                                       "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            "Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff"})

    @app.get("/policies")
    def policies(_: str = Depends(tenant)):
        return {"policies": list(POLICIES), "contracts": list(contract.CONTRACTS), "reasons": REASONS}

    @app.get("/cases")
    def list_cases(t: str = Depends(tenant)):
        return store.cases(t)

    @app.post("/cases", status_code=201)
    def create_case(body: CaseIn, response: Response, t: str = Depends(tenant),
                    idempotency_key: str = Header(min_length=8, max_length=100)):
        if body.policy_id not in POLICIES:
            raise HTTPException(422, "unknown policy")
        try:
            doc = base64.b64decode(body.document_b64, validate=True)
        except binascii.Error:
            raise HTTPException(422, "document is not base64") from None
        if not doc or len(doc) > pipeline.MAX_BYTES:
            raise HTTPException(413 if doc else 422, "document size")
        c = {"id": body.contract_id, "evidence": [e.model_dump() for e in body.evidence],
             "consent_scope": body.consent_scope}
        cid, new = store.create_case(t, idempotency_key, body.source.model_dump(), body.policy_id, c, doc)
        if not new:
            response.status_code = 200
        return {"case_id": cid, "created": new}

    @app.delete("/cases/{cid}", status_code=204)
    def delete_case(cid: str, t: str = Depends(tenant)):
        store.delete_case(t, cid)

    @app.post("/cases/{cid}/runs", status_code=202)
    def create_run(cid: str, body: RunIn = RunIn(), t: str = Depends(tenant)):
        pid = body.policy_id or store.case(t, cid)["policy_id"]
        if pid not in POLICIES:
            raise HTTPException(422, "unknown policy")
        rid = store.create_run(t, cid, POLICIES[pid])
        worker.q.put((t, rid))
        return {"run_id": rid, "status": "QUEUED"}

    @app.get("/runs/{rid}")
    def get_run(rid: str, t: str = Depends(tenant)):
        r = store.run(t, rid)
        out = {"run_id": rid, "case_id": r["case_id"], "status": r["status"], "attempts": r["attempts"],
               "infrastructure_error": r["error"], "source": json.loads(r["source"]),
               "document_sha": r["doc_sha"], "result": None}
        if r["status"] == "DONE":
            c = json.loads(store.case(t, r["case_id"])["contract"])
            exp = int(time.time()) + LINK_TTL_S
            out |= {"meta": json.loads(r["meta"]), "page_size": json.loads(r["page_size"]),
                    "page_url": f"/pages/{rid}?t={t}&exp={exp}&sig={sign(t, rid, exp)}",
                    "result": (revs := store.revisions(t, rid))[-1], "history": revs,
                    "evidence_contract": contract.check(c["id"], c["evidence"]) if c["id"] else None}
        return out

    @app.get("/pages/{rid}")
    def page(rid: str, t: str, exp: int, sig: str = Query(max_length=64)):
        """Signed, short-lived link so an <img> needs no token."""
        if not hmac.compare_digest(sig.encode(), sign(t, rid, exp).encode()):
            raise HTTPException(403, "bad link")
        if time.time() > exp:
            raise HTTPException(410, "link expired")
        return Response(store.run(t, rid)["page"], media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/runs/{rid}/reviews", status_code=201)
    def review(rid: str, body: ReviewIn, t: str = Depends(tenant)):
        run = store.run(t, rid)
        if run["status"] != "DONE":
            raise HTTPException(409, "run is not finished")
        policy, revs = json.loads(run["policy"]), store.revisions(t, rid)
        if body.expected_revision != revs[-1]["revision"]:
            raise Conflict(f"stale revision: current is {revs[-1]['revision']}")
        obs, n = dict(revs[-1]["observations"]), body.expected_revision + 1
        for c in body.corrections:
            if c.field not in needed_fields(policy):
                raise HTTPException(422, f"field not in policy: {c.field}")
            if c.raw:
                try:
                    parse.PARSERS[kind(c.field)](c.raw)
                except parse.ParseError as e:
                    raise HTTPException(422, str(e)) from None
            old = obs[c.field]
            obs[c.field] = observation(c.field, c.raw or None, old["box"], None, "reviewer",
                                       oid=f"obs-{c.field}-r{n}", parent=old["id"],
                                       actor=body.reviewer, at=time.time(), reason=body.reason)
        ev = evaluate(obs, json.loads(run["source"]), policy)
        if body.conclusion == "supported" and ev["route"] != "PREPARED":
            raise HTTPException(422, "blockers remain, so the packet cannot be concluded as supported")
        rec = body.model_dump(exclude={"expected_revision"})
        rev = store.add_revision(t, rid, body.expected_revision, obs, ev, rec)
        return {"revision": rev, "evaluation": ev}

    return app
