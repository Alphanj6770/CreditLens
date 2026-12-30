"""Exploratory probe, chosen after seeing the sealed results: when a needed field is
missing, does the vision model copy a neighbour that satisfies the equation?
Runs arms C, D and E on every calibration (L4) receipt whose item total is omitted."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from creditlens import experiment as X, vlm  # noqa: E402

out = ROOT / "data" / "bench"
ocr_res = X.run_ocr_all(out)
cases = [cg for cg in X.load(out, ["calibration"]) if cg[1]["detail"] == "omit_items"]
v = X.run_vlm(out, vlm.Reader(ROOT / "data" / "vlm-cache"), [c for c, _ in cases], ocr_res)
rows = []
for c, g in cases:
    for arm in "CDE":
        d = X.decide(c, arm, ocr_res[c["case_id"]], v[c["case_id"]])
        rows.append({"order": g["order"], "arm": arm, "items_read": d["obs"]["items"]["raw"],
                     "printed_total": g["fields"]["total"]["raw"], "wrongly_prepared": d["prepared"]})
res = {arm: {"n": len(cases), "wrongly_prepared": sum(r["wrongly_prepared"] for r in rows if r["arm"] == arm)}
       for arm in "CDE"}
(ROOT / "docs" / "absent_field_probe.json").write_text(json.dumps({"summary": res, "rows": rows}, indent=1), "utf8")
print(res)
