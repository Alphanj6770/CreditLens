# CreditLens technical report

31 December 2026. Synthetic data only.

## Question

At comparable coverage, does targeted re-reading reduce the number of unsupported packets marked
prepared? And how much of the benefit comes from verification rather than better reading?

## Setup

300 fictional orders, 50 in each of six layout families, each rendered in four conditions.

| Condition | Meaning | Correct route |
|---|---|---|
| Clean | Order and receipt agree | Prepared |
| Benign | Same facts, degraded capture (resolution, skew, blur, faint print, noise) | Prepared |
| Conflict | Reference, date or total differs from the order. In a quarter of these the document still adds up | Review |
| Insufficient | A field is missing, or the order total is withheld | Review |

Three families were used to build the reader, one for recalibration, one for validation, and one
(L6, labels stacked above values) was sealed. Merchant names and orders never cross families. Case
IDs are opaque.

The policy (base plus tax, tax-inclusive, split GST and so on) is declared with each case.

Seven points of care:

1. The code was committed before L6 was opened. Afterwards a bug was found on **training** family
   L3: the heading "INVOICE" was read as the label "invoice no", which hid the merchant name. It was
   fixed and everything re-run. Packet and field results on L6 were identical before and after.
2. L6 is one family, by the same author as the reader. That is weak evidence of generalisation.
3. Intervals come from 2,000 bootstrap resamples of whole orders, keeping an order's four images
   together.
4. No threshold was tuned. The gates come from the policy.
5. Image statistics alone separated clean from conflict images at 50% accuracy, which is chance.
6. Conflicts are always rendered cleanly. A conflict on a badly degraded page was not tested.
7. The layouts contain no Devanagari and no rupee glyph. The parser accepts the glyph, but reading
   it was not tested.

## Results on the sealed family

| | A: presence | B: verifier | C: verifier and retry |
|---|---|---|---|
| Coverage | 166/200 | 85/200 | 93/200 |
| Unsupported and prepared | 74/100 | 0/100 | 0/100 |
| Selective error | 74/166 (45%) | 0/85 | 0/93 |
| Good packets sent to review | 8/100 | 15/100 | 7/100 |
| Fields read exactly | 96.8% | 96.8% | 98.2% |
| Fields confidently wrong | 3/1,362 | 3/1,362 | 4/1,362 |
| Seconds per page, p50 / p95 | 0.55 / 1.01 | 0.55 / 1.01 | 0.65 / 1.62 |

Latency was measured separately on 60 of the pages, one at a time, on a laptop that was also
downloading files and running other heavy software, so expect lower on an idle machine. The OCR
timings inside `results.json` come from parallel runs and are higher.

Paired differences, 95% interval:

| Comparison | Escape rate | Good packets sent to review |
|---|---|---|
| B minus A | -74 points (-81 to -67) | +7 points (+2 to +12) |
| C minus B | 0 | -8 points (-13 to -3) |

**Verification did the safety work.** OCR is identical in A and B, so the whole difference in escapes
comes from comparing with the order and checking the sum.

**Retry bought coverage, not safety.** B already let nothing through, so there was no error left to
reduce, and the answer to the primary question on this benchmark is no. At a matched coverage of 85
packets, B and C both have zero errors. What retry did was halve avoidable reviews, for about 0.1
extra seconds on a typical page.

**Zero is not zero risk.** The prepared packets come from only 50 orders, so they are not
independent. Even 100 independent packets with no errors would only bound the error rate below 2.95%
(95%, one-sided).

![Error against coverage](error_coverage.png)

The same pattern holds in every family (prepared / unsupported prepared / good packets reviewed):

| Family | Split | A | B | C |
|---|---|---|---|---|
| L1 | train | 164 / 74 / 10 | 89 / 0 / 11 | 94 / 0 / 6 |
| L2 | train | 164 / 74 / 10 | 78 / 0 / 22 | 80 / 0 / 20 |
| L3 | train | 168 / 74 / 6 | 85 / 0 / 15 | 89 / 0 / 11 |
| L4 | calibration | 162 / 74 / 12 | 86 / 0 / 14 | 93 / 0 / 7 |
| L5 | validation | 158 / 73 / 15 | 81 / 0 / 19 | 86 / 0 / 14 |
| L6 | sealed | 166 / 74 / 8 | 85 / 0 / 15 | 93 / 0 / 7 |

## Vision-language arms

Qwen2.5-VL-3B-Instruct, 4-bit, greedy decoding, on a 6 GB RTX 3050 laptop GPU. The prompt was
committed before any output was seen and was not tuned. It never contains the order record.

| | C: OCR and retry | D: full-page model | E: C, then model on unreadable fields |
|---|---|---|---|
| Coverage | 93/200 | 92/200 | 94/200 |
| Unsupported and prepared | 0/100 | 0/100 | 0/100 |
| Good packets sent to review | 7/100 | 8/100 | 6/100 |
| Visible fields read exactly | 98.2% | 99.1% | 99.3% |
| Visible fields confidently wrong | 4/1,362 | 12/1,362 | 5/1,362 |
| **Absent fields reported as absent** | **38/38** | **0/38** | **13/38** |

| Comparison | Escape rate | Good packets sent to review |
|---|---|---|
| D minus C | 0 | +1 point (-6 to +9) |
| E minus C | 0 | -1 point (-3 to 0) |

D took 5.8 seconds per page at the median and 10.2 at p95. E called the model 59 times across 44
packets, about 1.9 seconds per call.

**The model does not earn its place here.** At a matched 85 prepared packets, B, C, D and E all have
zero errors. E gains one packet over C, and that interval includes zero. By the plan's own stop
condition, OCR with retry is the simpler choice.

**Reading accuracy hides the real problem.** D reads visible fields better than OCR, but when a field
was not on the page it always answered anyway, although the prompt says to return null:

| Missing field | What D returned | What stopped it |
|---|---|---|
| Order reference (13) | The payment reference, every time | Conflict with the order |
| Total (13) | The "0.00" balance due, every time | Conflict with the order |
| Base amount (12) | The printed total (9), a number not on the page (3) | The sum did not work |

D's other 12 errors were all one mistake: a minus sign added to a positive round-off. The prompt asks
for the round-off "with its sign", which may encourage it. Models that fail this way look excellent
if only visible fields are scored.

**Was the zero escape rate luck?** Partly. Each substitute happened to clash with something. A
substitute equal to the right-hand side of an equation would not. L4 has the weakest check (item total
equals total), so after seeing these results we probed all 12 L4 receipts with a missing item total,
expecting the model to copy the total. **It did not:** it never copied the total, and nothing was
wrongly prepared. The gap remains possible in principle, and 12 cases cannot rule it out. This probe
was exploratory. Data: [absent_field_probe.json](absent_field_probe.json).

On the validation layout, a spot check of eight pages showed another substitution: D often gave the
bill number as the order reference.

Not done: model bounding boxes were not requested, so grounding was not measured. The code instead
records which crop E read.


## Failures reviewed

All seven of arm C's errors on L6 are good packets sent to review, and all are degraded images.

| Order | What happened |
|---|---|
| L6-004 | Round-off of -0.20 was read as 0.20. The lost minus sign left INR -0.40 unexplained |
| L6-006 | Total 9,877.00 was read as 9,077.00: a valid, confident, wrong amount. The order comparison caught it |
| L6-021 | "Cobalt Kitchen" was read as "cone", and two fields were lost |
| L6-005 | "Cobalt Kitchen" was read as "cokes", and five fields were lost |
| L6-011 | Base and round-off lost at medium degradation |
| L6-003 | Four fields lost |
| L6-044 | Reference, base and round-off lost |

The common cause is whole lines disappearing, not digits being misread. Given a box over the right
text, character error is 0.1%. Overall it is 1.7%. Better line finding would help more than a better
recogniser.

## Damaged text can come back clean

In the statement case `unreadable`, the cell prints `35?0`. OCR returned `3570`, a valid number. The
parser had nothing to reject; only the running balance exposed it, INR 70 out. PDF text extraction
kept the `?`. In the receipt study, `22?` came back as `222` from 1x crops with an 8-point margin.

So "it parsed" is not evidence that "it was legible". This is why the arithmetic gate exists, and why
a value with neither a comparator nor an equation should not be trusted.

## OCR sensitivity

The original plan describes full-page OCR at 4x losing the total line on all eight readable
receipts. **That did not reproduce here.** The receipts were redrawn from the plan's description, so
the page is not pixel-identical. Full-page block mode (mode 6) read every total at 1x to 4x.

The factorial study varied scale, crop, segmentation mode and margin. Segmentation mode mattered on
full pages: single-line mode (7) returned nothing at every scale, as expected for that control.
On crops, both modes worked. Data: [sensitivity.json](sensitivity.json).

## Estimating review risk

A logistic model predicts whether a packet is inadequately supported, from reading-quality signals
only. It never sees the scores or the comparison with the order.

| | Brier, as fitted | Brier, recalibrated | Always guess 50% |
|---|---|---|---|
| Validation | 0.209 | 0.218 | 0.250 |
| Sealed | 0.194 | 0.197 | 0.250 |

It is only slightly better than guessing, and recalibration made it worse. That is what should
happen: a cleanly printed wrong amount looks exactly like a right one. Some coefficients also have
the wrong sign, because every poorly read page in this benchmark is a benign one. The model is kept
as a negative result and does **not** affect routing.

![Reliability](reliability.png)

## Statements and cash flow

Six statement cases gave the same route through PDF text and OCR. The important one is
`coherent_change`: a credit raised by INR 60,000, with every later balance adjusted to match, is
`BALANCED` both ways. Internal consistency carries no outside information.

For the demo ledger, credits are INR 20,000, net movement is INR 16,000 and supported sales are
INR 12,000. The other INR 8,000 stays unresolved, giving a scenario range of 12,000 to 20,000.

## What this does not show

- Accuracy on photographs, real merchants or Indian-language receipts. SROIE and real documents were
  not used.
- Reviewer time saved. No person was timed.
- Fraud, authenticity, repayment ability or the outcome of a dispute.
- A label check by a second annotator. Labels come from the generator.
