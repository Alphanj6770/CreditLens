"""Factorial OCR experiment on the nine totals: scale x extent x segmentation x margin.

Prints empty / wrong / correct separately and saves docs/sensitivity.json.
"""
import itertools
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from creditlens import ocr, receipts as R  # noqa: E402

truth = {n: ({**R.CLEAN, **c}["total"]) for n, c in R.CASES.items()}


def cell(scale, extent, psm, margin):
    k = {"correct": 0, "wrong": 0, "empty": 0}
    reads = {}
    for n in R.CASES:
        pdf = R.case_pdf(n)
        if extent == "page":
            raw = R.extract(ocr.read(ocr.render(pdf, scale), scale, psm), ["total"])["total"]["raw"]
        else:
            raw = R.retry_region(pdf, "total", scale, psm, margin)["raw"]
        reads[n] = raw
        k["empty" if not raw else "correct" if raw == truth[n] else "wrong"] += 1
    return {"scale": scale, "extent": extent, "psm": psm, "margin": margin, **k, "reads": reads}


grid = [(s, "page", p, 0) for s, p in itertools.product((1, 2, 3, 4, 6), (6, 7))]
grid += [(s, "crop", p, m) for s, p, m in itertools.product((1, 2, 3, 4, 6), (6, 7), (0, 8))]
with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(lambda g: cell(*g), grid))
(ROOT / "docs" / "sensitivity.json").write_text(json.dumps({"ocr": ocr.version(), "cells": res}, indent=1), "utf8")
print("scale extent psm margin  correct wrong empty")
for r in res:
    print(f"{r['scale']:>4}x {r['extent']:6} {r['psm']:>3} {r['margin']:>5}  {r['correct']:>7} {r['wrong']:>5} {r['empty']:>5}")
