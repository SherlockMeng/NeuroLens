# Context, OCR, and panel enrichment

## What was added

- JATS paragraph context: figure-referencing Results paragraphs plus neighbors.
- Full caption limit raised from 900 to 2,600 characters.
- OCR: RapidOCR over all 34 figures; top-to-bottom text plus bounding boxes.
- Panel crops: OCR-detected A/B/C labels; only regular grids with one label
  per cell are cropped.

Coverage:

| Item | Coverage |
| --- | ---: |
| Figures with non-empty context | 34/34 |
| Figures with OCR text | 34/34 |
| Figures with panel crops | 5/34 |
| Panel image files | 12 |

## Retrieval

BM25 over title + caption + context + OCR + paper ID:

| Metric | Before | After |
| --- | ---: | ---: |
| Recall@1 | 0.583 | 0.583 |
| Recall@5 | 0.917 | 0.917 |
| Recall@10 | 1.000 | 1.000 |

Enrichment did not improve BM25 retrieval on this pilot, but it changes what
the answer model sees.

## Answer run

15 questions, V3 + guardrail, hybrid top-5:

| Metric | V3 guardrail | V3 + context/OCR |
| --- | ---: | ---: |
| Citation precision | 0.722 | 0.728 |
| Citation recall | 0.792 | **0.833** |
| Abstention accuracy | 0.933 | 0.933 |
| Refused answerable | 0/12 | 0/12 |
| Guardrail rewrites | 8 | 41 |
| Answers with guardrail rewrite | 5/15 | 11/15 |
| Mean latency | 5.2 s | 7.2 s |

Files:

- `eval/answers.qwen3vl_plus.v3_context_ocr.jsonl`
- `eval/results.answer_eval.v3_context_ocr.json`

## Panel smoke test

`scripts/ask_one.py --qid er_008 --use-panels` replaced full figures with:

- 2 panel crops from `PMC13421894_fig_3`
- 2 panel crops from `PMC13421894_fig_4`
- 1 full image

The answer still cited the correct figures, but this is a single smoke test, not
a controlled panel-vs-full comparison.

## Limitations

- OCR is noisy on dense brain maps and connectograms.
- JATS context can include unrelated paragraphs.
- Only 5/34 figures pass the conservative panel-grid check.
- Full answer correctness and citation support still need human review.
- Panel-aware mode is optional (`--use-panels`), not the default.
