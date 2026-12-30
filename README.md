# CreditLens

Can a system tell a reviewer exactly which financial claim a document supports, which claim it
contradicts, and when it cannot read enough to say?

CreditLens reads a receipt, compares it with an independent order record, and prepares a review
packet. It keeps three things apart that are easy to blur: whether a field was **present**, whether
it **agreed** with an independent source, and whether the **arithmetic** works. The same idea is then
applied to bank statements and reported inflow.

Everything here is synthetic. The policies, weights and costs are invented for research. Nothing
in this repository is a payment-network rule, a fraud detector or lending advice.

## Results

1,200 generated receipts, six layout families. Numbers below are from the sealed family
(50 orders, 200 images), using Tesseract 5.5.0.

| Arm | Marked prepared | Unsupported packets that got through | Good packets sent to review |
|---|---|---|---|
| A: OCR and field presence only | 166 / 200 | **74 / 100** | 8 / 100 |
| B: A plus matching and arithmetic | 85 / 200 | 0 / 100 | 15 / 100 |
| C: B plus a targeted OCR retry | 93 / 200 | 0 / 100 | 7 / 100 |
| D: vision model reads the full page, same verifier | 92 / 200 | 0 / 100 | 8 / 100 |
| E: C plus the vision model on unreadable fields | 94 / 200 | 0 / 100 | 6 / 100 |

Checking against the order did the safety work, not better reading. The vision model
(Qwen2.5-VL-3B-Instruct, 4-bit) was no better than a cheap OCR retry: one extra good packet, which is
within noise. It also never admitted that a field was missing. For all 38 absent fields, the
full-page arm returned some other number from the page, and the verifier had to catch each one.

One author wrote both the layouts and the reader, so treat this as a regression benchmark and not
as an estimate of real-world accuracy. The [technical report](docs/REPORT.md) covers methods,
failures and limits.

## Open the demo

Open `receipts/index.html` in a browser. It needs no server. Compare **clean** with **bad sum**:
all five fields match the order in both, but one is INR 100 out.

## Run it

Needs Python 3.11 or later and [Tesseract 5](https://github.com/tesseract-ocr/tesseract).
Set `TESSERACT_CMD` if it is not on your PATH.

```
pip install -e ".[dev]"
pytest                          # add  -m "not ocr"  if Tesseract is missing
creditlens demo                 # rebuild receipts/ and statements/
creditlens serve --seed         # reviewer screen and API on 127.0.0.1
python scripts/sensitivity.py   # OCR scale, crop, segmentation and margin study
python scripts/run_experiment.py  # add --vlm for arms D and E
```

For arms D and E, install `pip install -e ".[vlm]"` on a machine with an NVIDIA GPU and add `--vlm`.
This downloads Qwen2.5-VL-3B-Instruct (about 7.5 GB), whose licence limits it to research use.

## How it is laid out

| Module | Job |
|---|---|
| `parse.py` | Strict amounts, dates and references. Ambiguous input is rejected, never guessed |
| `policy.py`, `score.py` | Versioned policies, field states, scores and routing gates |
| `contract.py` | Which independent evidence each kind of dispute needs |
| `ocr.py`, `labels.py`, `vlm.py` | Reading: Tesseract, label-based extraction and retry, optional vision model |
| `receipts.py`, `statements.py` | The fixed demo cases |
| `layouts.py`, `experiment.py`, `uncertainty.py` | Benchmark, experiment arms, review-risk model |
| `matching.py`, `cashflow.py` | Linking records, payout reconciliation, supported inflow |
| `store.py`, `service.py`, `web/` | SQLite store, API and reviewer screen |

Set `CREDITLENS_TOKENS="token:tenant,token:tenant"` for more than one tenant. Without it, `serve`
prints a link holding a one-time token.

## Rules the code keeps

- A missing field is never treated as zero, and never shrinks the total weight.
- An equation is declared by the policy, never picked because it balances.
- Retries never see the expected value. If two valid readings differ, both are kept.
- A reviewer's correction is a new record. The original reading stays, and the screen says so.
- A crashed or timed-out worker is reported as a failure, not as missing evidence.
- Even a `PREPARED` packet goes to a person.

## Not ready for real documents

The database is not encrypted, retention is manual (`DELETE /cases/{id}`), and the API speaks plain
HTTP on localhost. Do not load real customer records.

## Contribution statement

Project design: Nigam Jee's CreditLens engineering and research plan (December 2026). The code,
tests and report were written with Claude Code, an AI assistant, following that plan.
