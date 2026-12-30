"""Five frozen arms on the synthetic benchmark.

A OCR + presence   B A's OCR + verifier   C B + targeted OCR retry
D full-page VLM + verifier   E C + VLM on fields still unusable
"""
import io
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from . import labels, layouts, ocr, parse
from .policy import POLICIES, kind, needed_fields
from .score import evaluate

ARMS = "ABCDE"


def write_benchmark(out: Path, per_family=50):
    (out / "images").mkdir(parents=True, exist_ok=True)
    public, gold = [], []
    for cid, png, p, g in layouts.generate(per_family):
        (out / "images" / f"{cid}.png").write_bytes(png)
        public.append(p)
        gold.append(g)
    public.sort(key=lambda p: p["case_id"])          # opaque order
    (out / "cases.json").write_text(json.dumps(public), "utf8")
    (out / "gold.json").write_text(json.dumps(gold), "utf8")


def load(out: Path, split=None):
    gold = {g["case_id"]: g for g in json.loads((out / "gold.json").read_text("utf8"))}
    cases = json.loads((out / "cases.json").read_text("utf8"))
    return [(c, gold[c["case_id"]]) for c in cases
            if split is None or gold[c["case_id"]]["split"] in split]


def _img(out, cid):
    return Image.open(out / "images" / f"{cid}.png").convert("RGB")


def run_ocr(out, case):
    """Arms A, B and C share the first OCR pass, so paired differences are real."""
    policy = POLICIES[case["policy_id"]]
    img = _img(out, case["case_id"])
    t = time.perf_counter()
    obs, where = labels.extract(ocr.read(img, layouts.SCALE), policy)
    t1 = time.perf_counter() - t
    first = deepcopy(obs)
    calls = labels.retry(img, layouts.SCALE, obs, where, policy)
    t2 = time.perf_counter() - t
    return {"case_id": case["case_id"], "first": first, "retried": obs, "where": where,
            "t_first": t1, "t_retry": t2, "retry_calls": calls}


def run_ocr_all(out, workers=None):
    path = out / "ocr.json"
    if path.exists():
        return json.loads(path.read_text("utf8"))
    cases = [c for c, _ in load(out)]
    with ThreadPoolExecutor(workers or max(1, (os.cpu_count() or 4) - 4)) as ex:
        res = {r["case_id"]: r for r in ex.map(lambda c: run_ocr(out, c), cases)}
    path.write_text(json.dumps(res), "utf8")
    return res


def run_vlm(out, reader, cases, ocr_res, log=print):
    res = {}
    for i, c in enumerate(cases):
        cid, policy = c["case_id"], POLICIES[c["policy_id"]]
        img = _img(out, cid)
        page, sec = reader.page(img, policy)
        obs, extra, n = deepcopy(ocr_res[cid]["retried"]), 0.0, 0
        for f in needed_fields(policy):
            if labels.unusable(obs.get(f), policy):
                new, s = reader.field(img, layouts.SCALE, f, ocr_res[cid]["where"].get(f))
                extra, n = extra + s, n + 1
                if not labels.unusable(new, policy):
                    labels.add_reading(obs, f, new)
        res[cid] = {"D": page, "t_D": sec, "E": obs, "t_E": extra, "calls_E": n}
        if i % 25 == 0:
            log(f"vlm {i}/{len(cases)}", flush=True)
    return res


def decide(case, arm, o, v):
    policy = POLICIES[case["policy_id"]]
    obs = {"A": o["first"], "B": o["first"], "C": o["retried"],
           "D": v and v["D"], "E": v and v["E"]}[arm]
    e = evaluate(obs, case["source"], policy)
    prepared = e["presence"] >= 90 if arm == "A" else e["route"] == "PREPARED"
    t = {"A": o["t_first"], "B": o["t_first"], "C": o["t_retry"],
         "D": v and v["t_D"], "E": v and o["t_retry"] + v["t_E"]}[arm]
    return {"prepared": prepared, "eval": e, "obs": obs, "seconds": t}


def norm(field, raw):
    try:
        return parse.PARSERS[kind(field)](raw) if raw else None
    except parse.ParseError:
        return "malformed"


def cer(a, b):
    a, b = a or "", b or ""
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1] / max(len(b), 1)


def _iou_hit(box, gold):
    """Gold value centre lies inside the predicted box (2 pt slack)."""
    if not box:
        return False
    cx, cy = (gold[0] + gold[2]) / 2, (gold[1] + gold[3]) / 2
    return box[0] - 2 <= cx <= box[2] + 2 and box[1] - 2 <= cy <= box[3] + 2


def packet_metrics(rows):
    n, prep = len(rows), [r for r in rows if r["prepared"]]
    bad = [r for r in rows if not r["supported"]]
    unsup = [r for r in prep if not r["supported"]]
    good = [r for r in rows if r["supported"]]
    ratio = lambda a, b: a / b if b else None
    sec = [r["seconds"] for r in rows]
    return {"n": n, "prepared": len(prep), "coverage": ratio(len(prep), n),
            "unsupported_prepared": len(unsup), "selective_error": ratio(len(unsup), len(prep)),
            "unsupported": len(bad), "escape_rate": ratio(len(unsup), len(bad)),
            "supported": len(good), "avoidable_reviews": sum(not r["prepared"] for r in good),
            "p50_s": float(np.percentile(sec, 50)), "p95_s": float(np.percentile(sec, 95))}


def field_metrics(pairs):
    """pairs: [(field, observation, gold or None)] with separate error classes."""
    k, errs, hits, n_box, crop_err = defaultdict(int), [], 0, 0, []
    for f, o, g in pairs:
        got = norm(f, o["raw"]) if o else None
        if g is None:
            k["absent"] += 1
            k["absent_flagged"] += got in (None, "malformed")
            continue
        k["visible"] += 1
        want = norm(f, g["raw"])
        k["correct"] += got == want
        k["empty"] += got is None
        k["malformed"] += got == "malformed" and want != "malformed"
        k["confident_wrong"] += got not in (None, "malformed", want)
        errs.append(cer(o["raw"] if o else "", g["raw"]))
        if o and (o["box"] or o["method"].startswith(("ocr", "retry"))):
            n_box += 1
            hit = _iou_hit(o["box"], g["box"])
            hits += hit
            if hit:
                crop_err.append(errs[-1])
    flagged = k["absent_flagged"] + k["empty"] + k["malformed"]
    return {**k, "exact": k["correct"] / k["visible"], "cer": float(np.mean(errs)),
            "region_recall": hits / n_box if n_box else None,
            "cer_given_region": float(np.mean(crop_err)) if crop_err else None,
            "missing_recall": k["absent_flagged"] / k["absent"] if k["absent"] else None,
            "missing_precision": k["absent_flagged"] / flagged if flagged else None}


def rank_score(d):
    """Confidence used only to trim an arm to a common coverage. VLM text has none."""
    cs = [d["obs"][f]["conf"] for f in ("reference", "total") if d["obs"].get(f)]
    return min((c for c in cs if c is not None), default=50.0)


def analyse(cases, ocr_res, vlm_res, arms, boots=2000, seed=0):
    rows, pairs = defaultdict(list), defaultdict(list)
    for c, g in cases:
        for a in arms:
            v = vlm_res.get(c["case_id"]) if vlm_res else None
            d = decide(c, a, ocr_res[c["case_id"]], v)
            rows[a].append({"case_id": c["case_id"], "order": g["order"], "condition": g["condition"],
                            "detail": g["detail"], "strength": g["strength"], "family": g["family"],
                            "supported": g["supported"], "prepared": d["prepared"], "seconds": d["seconds"],
                            "conf": rank_score(d), "blockers": d["eval"]["blockers"]})
            for f in needed_fields(POLICIES[c["policy_id"]]):
                pairs[a].append((f, d["obs"].get(f), g["fields"].get(f)))
    out = {"arms": {}, "paired": {}}
    for a in arms:
        by = {c: packet_metrics([r for r in rows[a] if r["condition"] == c]) for c in layouts.CONDITIONS}
        out["arms"][a] = {"packet": packet_metrics(rows[a]), "field": field_metrics(pairs[a]),
                          "by_condition": by}

    # error at the largest coverage every arm can reach
    common = min(sum(r["prepared"] for r in rows[a]) for a in arms)
    for a in arms:
        top = sorted((r for r in rows[a] if r["prepared"]), key=lambda r: (-r["conf"], r["case_id"]))[:common]
        bad = sum(not r["supported"] for r in top)
        out["arms"][a]["matched"] = {"prepared": common, "unsupported": bad,
                                     "selective_error": bad / common if common else None}
        curve, n_bad = [], 0
        for i, r in enumerate(sorted((r for r in rows[a] if r["prepared"]), key=lambda r: (-r["conf"], r["case_id"])), 1):
            n_bad += not r["supported"]
            curve.append([i / len(rows[a]), n_bad / i])
        out["arms"][a]["curve"] = curve

    # bootstrap whole orders, carrying their four variants together
    orders = sorted({g["order"] for _, g in cases})
    idx = {o: i for i, o in enumerate(orders)}
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(orders), [1 / len(orders)] * len(orders), size=boots)
    def per_order(a, test):
        v = np.zeros(len(orders))
        for r in rows[a]:
            v[idx[r["order"]]] += test(r)
        return v
    tests = {"coverage": (lambda r: r["prepared"], lambda r: 1),
             "escape_rate": (lambda r: r["prepared"] and not r["supported"], lambda r: not r["supported"]),
             "avoidable_review_rate": (lambda r: r["supported"] and not r["prepared"], lambda r: r["supported"])}
    for a, b in [("A", "B"), ("B", "C"), ("C", "D"), ("C", "E")]:
        if a not in arms or b not in arms:
            continue
        for name, (num, den) in tests.items():
            D = per_order(a, den)
            diff = (W @ per_order(b, num) - W @ per_order(a, num)) / (W @ D)
            point = (per_order(b, num).sum() - per_order(a, num).sum()) / D.sum()
            out["paired"][f"{b}-{a} {name}"] = [float(point), *map(float, np.percentile(diff, [2.5, 97.5]))]
    return out, rows


def shortcut_check(cases, out):
    """Could image statistics alone predict the condition? Should be near chance
    for clean/conflict; degradation is visible by design."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y, grp = [], [], []
    for c, g in cases:
        if g["condition"] not in ("clean", "conflict"):
            continue
        p = out / "images" / f"{c['case_id']}.png"
        a = np.asarray(Image.open(p).convert("L"), float)
        X.append([p.stat().st_size, a.mean(), a.std(), np.abs(np.diff(a)).mean()])
        y.append(g["condition"] == "conflict")
        grp.append(g["order"])
    m = make_pipeline(StandardScaler(), LogisticRegression())
    return float(cross_val_score(m, np.array(X), np.array(y), groups=grp, cv=GroupKFold(5)).mean())
