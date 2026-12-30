"""creditlens demo   - rebuild receipts/ and statements/ (static, no server)
creditlens serve  - run the local API and reviewer screen"""
import argparse
import json
import logging
import os
import secrets
from pathlib import Path

from . import cashflow, ocr, receipts as R, statements as S
from .policy import POLICIES, needed_fields
from .score import evaluate


def receipt_case(name):
    disc = name in R.DISCOUNT_CASES
    policy = POLICIES["discount/v1" if disc else R.POLICY]
    source = R.DISCOUNT_ORDER if disc else R.ORDER
    pdf = R.case_pdf(name)
    obs = R.extract(ocr.read(ocr.render(pdf, 2), 2), needed_fields(policy))
    return pdf, {"name": name, "source": source, "observations": obs,
                 "evaluation": evaluate(obs, source, policy), "page_size": R.SIZE}


def demo(root: Path):
    out = root / "receipts"
    out.mkdir(parents=True, exist_ok=True)
    data = {"receipts": [], "statements": [], "ocr": ocr.version()}
    for name in [*R.CASES, *R.DISCOUNT_CASES]:
        pdf, case = receipt_case(name)
        (out / f"{name}.pdf").write_bytes(pdf)
        ocr.render(pdf, 2).save(out / f"{name}.png", optimize=True)
        (out / f"{name}.json").write_text(json.dumps(case, indent=1), "utf8")
        data["receipts"].append({**case, "image": f"{name}.png"})
        e = case["evaluation"]
        print(f"{name:20} P={e['presence']:g} V={e['verified']:g} {e['route']}")
    st = root / "statements"
    st.mkdir(exist_ok=True)
    for name in S.CASES:
        pdf = S.case_pdf(name)
        (st / f"{name}.pdf").write_bytes(pdf)
        both = {p: S.run(name, p) for p in ("native", "ocr")}
        (st / f"{name}.json").write_text(json.dumps(both, indent=1), "utf8")
        data["statements"].append({"name": name, **both})
        print(f"{name:20} native={both['native']['route']} ocr={both['ocr']['route']}")
    credits = [{"id": "row1", "paise": 1200000}, {"id": "row3", "paise": 800000}]
    data["cashflow"] = cashflow.supported_inflow(credits, {"row1": "sale"})
    data["payouts"] = cashflow.reconcile_payouts(cashflow.PAYOUT_EVENTS, cashflow.PAYOUT_DEPOSITS)
    html = (Path(__file__).parent / "web" / "index.html").read_text("utf8")
    blob = json.dumps(data).replace("<", "\\u003c")
    (out / "index.html").write_text(html.replace("/*STATIC*/null", blob), "utf8", newline="\n")
    print("open", out / "index.html")


def seed(store):
    """Load the fictional receipts for the local demo tenant."""
    out = []
    for name in reversed([*R.CASES, *R.DISCOUNT_CASES]):
        disc = name in R.DISCOUNT_CASES
        src = R.DISCOUNT_ORDER if disc else R.ORDER
        source = {k: src[k] for k in ("merchant", "day", "reference", "total", "tax")} | {"merchant_aliases": []}
        pid = "discount/v1" if disc else R.POLICY
        cid, new = store.create_case("demo", f"seed-{name}", source, pid, {"id": None, "evidence": []}, R.case_pdf(name))
        if new:
            store.create_run("demo", cid, POLICIES[pid])
            out.append(cid)
    return out


def main():
    ap = argparse.ArgumentParser(prog="creditlens", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--out", type=Path, default=Path.cwd())
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--db", default="creditlens.db")
    s.add_argument("--seed", action="store_true", help="load the fictional receipts")
    a = ap.parse_args()
    if a.cmd == "demo":
        return demo(a.out)
    import uvicorn
    from .service import create_app
    from .store import Store
    logging.basicConfig(level=logging.INFO)
    ocr.version()       # fail early if Tesseract is absent
    env = os.environ.get("CREDITLENS_TOKENS")       # "token:tenant,token:tenant"
    tokens = dict(p.split(":", 1) for p in env.split(",")) if env else {secrets.token_urlsafe(24): "demo"}
    store = Store(a.db)
    if a.seed:
        seed(store)
    if not env:
        print(f"\n  Reviewer screen: http://127.0.0.1:{a.port}/#token={next(iter(tokens))}\n", flush=True)
    uvicorn.run(create_app(store, tokens), host="127.0.0.1", port=a.port, access_log=False)


if __name__ == "__main__":
    main()
