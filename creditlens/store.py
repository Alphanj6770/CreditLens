"""SQLite store. Every query is scoped by tenant; runs and revisions are append-only."""
import hashlib
import json
import sqlite3
import threading
import time
import uuid

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases(id TEXT PRIMARY KEY, tenant TEXT, idem TEXT, payload_sha TEXT,
  source TEXT, policy_id TEXT, contract TEXT, doc BLOB, doc_sha TEXT, created REAL, UNIQUE(tenant, idem));
CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, tenant TEXT, case_id TEXT, status TEXT, error TEXT,
  attempts INT DEFAULT 0, doc_sha TEXT, source TEXT, policy TEXT, meta TEXT, page BLOB, page_size TEXT, created REAL);
CREATE TABLE IF NOT EXISTS revisions(run_id TEXT, tenant TEXT, rev INT, observations TEXT, evaluation TEXT,
  review TEXT, created REAL, PRIMARY KEY(run_id, rev));
CREATE TABLE IF NOT EXISTS audit(at REAL, tenant TEXT, action TEXT, object TEXT);
"""


class Conflict(Exception):
    pass


class NotFound(Exception):
    pass


class Store:
    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA secure_delete=ON")
        self.db.executescript(SCHEMA)

    def _tx(self):
        store = self

        class Tx:
            def __enter__(self):
                store.lock.acquire()
                store.db.execute("BEGIN IMMEDIATE")
                return store.db

            def __exit__(self, exc, *_):
                store.db.execute("ROLLBACK" if exc else "COMMIT")
                store.lock.release()
        return Tx()

    def _one(self, sql, args):
        with self.lock:
            row = self.db.execute(sql, args).fetchone()
        if row is None:
            raise NotFound
        return row

    def create_case(self, tenant, idem, source, policy_id, contract, doc):
        payload = json.dumps([source, policy_id, contract], sort_keys=True).encode() + doc
        sha = hashlib.sha256(payload).hexdigest()
        with self._tx() as db:
            old = db.execute("SELECT id, payload_sha FROM cases WHERE tenant=? AND idem=?", (tenant, idem)).fetchone()
            if old:
                if old["payload_sha"] != sha:
                    raise Conflict("idempotency key reused with a different payload")
                return old["id"], False
            cid = "case_" + uuid.uuid4().hex[:16]
            db.execute("INSERT INTO cases VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (cid, tenant, idem, sha, json.dumps(source), policy_id, json.dumps(contract), doc,
                        hashlib.sha256(doc).hexdigest(), time.time()))
            db.execute("INSERT INTO audit VALUES(?,?,?,?)", (time.time(), tenant, "case.create", cid))
        return cid, True

    def case(self, tenant, cid):
        return self._one("SELECT * FROM cases WHERE id=? AND tenant=?", (cid, tenant))

    def cases(self, tenant):
        with self.lock:
            rows = self.db.execute(
                "SELECT c.id, c.policy_id, c.created, (SELECT id FROM runs r WHERE r.case_id=c.id "
                "ORDER BY created DESC, rowid DESC LIMIT 1) run_id FROM cases c WHERE tenant=? ORDER BY created DESC, rowid DESC",
                (tenant,)).fetchall()
        return [dict(r) for r in rows]

    def create_run(self, tenant, cid, policy):
        c = self.case(tenant, cid)
        rid = "run_" + uuid.uuid4().hex[:16]
        with self._tx() as db:      # snapshot everything needed for replay
            db.execute("INSERT INTO runs(id,tenant,case_id,status,doc_sha,source,policy,created) VALUES(?,?,?,?,?,?,?,?)",
                       (rid, tenant, cid, "QUEUED", c["doc_sha"], c["source"], json.dumps(policy), time.time()))
            db.execute("INSERT INTO audit VALUES(?,?,?,?)", (time.time(), tenant, "run.create", rid))
        return rid

    def run(self, tenant, rid):
        return self._one("SELECT * FROM runs WHERE id=? AND tenant=?", (rid, tenant))

    def start(self, rid) -> bool:
        with self._tx() as db:
            return db.execute("UPDATE runs SET status='RUNNING', attempts=attempts+1 "
                              "WHERE id=? AND status='QUEUED'", (rid,)).rowcount == 1

    def finish(self, tenant, rid, result, evaluation):
        """Result, first revision and status land together or not at all."""
        with self._tx() as db:
            n = db.execute("UPDATE runs SET status='DONE', error=NULL, meta=?, page=?, page_size=? WHERE id=? AND status='RUNNING'",
                           (json.dumps(result["meta"]), result["page_png"], json.dumps(result["page_size"]), rid)).rowcount
            if n:
                db.execute("INSERT INTO revisions VALUES(?,?,?,?,?,?,?)",
                           (rid, tenant, 1, json.dumps(result["observations"]), json.dumps(evaluation), None, time.time()))

    def fail(self, rid, code):
        with self._tx() as db:
            db.execute("UPDATE runs SET status='FAILED', error=? WHERE id=? AND status='RUNNING'", (code, rid))

    def requeue(self, rid):
        with self._tx() as db:
            db.execute("UPDATE runs SET status='QUEUED' WHERE id=? AND status='RUNNING'", (rid,))

    def recover(self):
        """After a crash: anything not finished goes back to the queue."""
        with self._tx() as db:
            db.execute("UPDATE runs SET status='QUEUED' WHERE status='RUNNING'")
            return [(r["tenant"], r["id"]) for r in db.execute("SELECT tenant, id FROM runs WHERE status='QUEUED'")]

    def revisions(self, tenant, rid):
        self.run(tenant, rid)
        with self.lock:
            rows = self.db.execute("SELECT * FROM revisions WHERE run_id=? AND tenant=? ORDER BY rev", (rid, tenant)).fetchall()
        return [{"revision": r["rev"], "observations": json.loads(r["observations"]),
                 "evaluation": json.loads(r["evaluation"]), "review": json.loads(r["review"] or "null"),
                 "created": r["created"]} for r in rows]

    def add_revision(self, tenant, rid, expected, observations, evaluation, review):
        with self._tx() as db:
            cur = db.execute("SELECT max(rev) m FROM revisions WHERE run_id=? AND tenant=?", (rid, tenant)).fetchone()["m"]
            if cur != expected:
                raise Conflict(f"stale revision: current is {cur}")
            db.execute("INSERT INTO revisions VALUES(?,?,?,?,?,?,?)",
                       (rid, tenant, cur + 1, json.dumps(observations), json.dumps(evaluation), json.dumps(review), time.time()))
            db.execute("INSERT INTO audit VALUES(?,?,?,?)", (time.time(), tenant, "review.add", rid))
        return cur + 1

    def delete_case(self, tenant, cid):
        """Removes the original and every derivative: runs, page images, revisions."""
        self.case(tenant, cid)
        with self._tx() as db:
            db.execute("DELETE FROM revisions WHERE run_id IN (SELECT id FROM runs WHERE case_id=? AND tenant=?)", (cid, tenant))
            db.execute("DELETE FROM runs WHERE case_id=? AND tenant=?", (cid, tenant))
            db.execute("DELETE FROM cases WHERE id=? AND tenant=?", (cid, tenant))
            db.execute("INSERT INTO audit VALUES(?,?,?,?)", (time.time(), tenant, "case.delete", cid))
        with self.lock:
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
