"""Generate the benchmark, run the arms, write docs/results.json and figures.

python scripts/run_experiment.py [--vlm] [--per-family 50] [--split test]
Each stage is cached under data/; delete a file there to recompute it.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from creditlens import experiment as X, layouts, ocr, uncertainty  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--vlm", action="store_true", help="also run arms D and E")
ap.add_argument("--vlm-orders", type=int, default=50, help="orders per split sent to the VLM")
ap.add_argument("--per-family", type=int, default=50)
ap.add_argument("--split", default="test", choices=["test", "validation"])
ap.add_argument("--out", type=Path, default=ROOT / "data" / "bench")
a = ap.parse_args()

if not (a.out / "gold.json").exists():
    X.write_benchmark(a.out, a.per_family)
ocr_res = X.run_ocr_all(a.out)
cases = X.load(a.out)
ev = [cg for cg in cases if cg[1]["split"] == a.split]
res = {"generator": layouts.GENERATOR_VERSION, "ocr": ocr.version(), "split": a.split, "n_cases": len(ev)}
res["ocr_arms"], rows = X.analyse(ev, ocr_res, None, "ABC")
res["by_family"] = {}
for fam in layouts.SPLIT:
    r, _ = X.analyse([cg for cg in cases if cg[1]["family"] == fam], ocr_res, None, "ABC", boots=10)
    res["by_family"][fam] = {k: r["arms"][k]["packet"] for k in "ABC"}
if a.vlm:
    from creditlens import vlm
    sub = [cg for cg in ev if int(cg[1]["order"].split("-")[1]) < a.vlm_orders]
    v = X.run_vlm(a.out, vlm.Reader(ROOT / "data" / "vlm-cache"), [c for c, _ in sub], ocr_res)
    res["vlm_n_cases"], res["vlm_model"] = len(sub), vlm.MODEL
    res["all_arms"], rows = X.analyse(sub, ocr_res, v, "ABCDE")
res["uncertainty"] = uncertainty.fit(cases, ocr_res)
res["shortcut_accuracy_clean_vs_conflict"] = X.shortcut_check(cases, a.out)
res["zero_of_100_bound"] = uncertainty.upper_bound(0, 100)

gold = {g["case_id"]: g for _, g in cases}
fails = []
for arm, rs in rows.items():
    for r in rs:
        if arm != "A" and r["prepared"] != r["supported"]:
            fails.append({"arm": arm, **{k: r[k] for k in ("case_id", "order", "condition", "detail", "strength", "prepared")},
                          "blockers": [b["message"] for b in r["blockers"]][:3]})
res["failures"] = fails
name = "results.json" if a.split == "test" else f"results-{a.split}.json"
(ROOT / "docs" / name).write_text(json.dumps(res, indent=1), "utf8")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
best = res.get("all_arms") or res["ocr_arms"]
if a.split == "test":
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    colors = dict(zip("ABCDE", ["#8a8a8a", "#2a78d6", "#1baf7a", "#eda100", "#4a3aa7"]))
    for i, (k, d) in enumerate(best["arms"].items()):
        if d["curve"]:
            ax.plot(*zip(*d["curve"]), color=colors[k], lw=2, label=f"Arm {k}", ls=["-", "-", "--", "-", ":"][i])
    ax.set(xlabel="Coverage (prepared / all)", ylabel="Selective error", title="Error against coverage, sealed layout")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(ROOT / "docs" / "error_coverage.png", dpi=150)
    fig, ax = plt.subplots(figsize=(4.4, 4))
    for s, c in (("validation", "#2a78d6"), ("test", "#1baf7a")):
        r = res["uncertainty"][s]["reliability"]
        ax.plot([p[0] for p in r], [p[1] for p in r], "o-", color=c, label=s)
    ax.plot([0, 1], [0, 1], color="#bbb", lw=1)
    ax.set(xlabel="Estimated P(inadequate)", ylabel="Observed rate", title="Reliability")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(ROOT / "docs" / "reliability.png", dpi=150)
for k, d in best["arms"].items():
    p = d["packet"]
    print(k, f"prepared {p['prepared']}/{p['n']} unsupported {p['unsupported_prepared']}/{p['unsupported']} "
             f"avoidable {p['avoidable_reviews']}/{p['supported']} exact {d['field']['exact']:.3f} p95 {p['p95_s']:.2f}s")
