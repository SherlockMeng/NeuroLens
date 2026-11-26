# Lobe-level guardrail

## What it does

`src/neurolens/guardrail.py` post-processes every VLM answer before citation
parsing.

- Fine-grained labels are replaced with parent regions.
- Examples:
  - hippocampus / amygdala / PHG -> medial temporal lobe
  - dlPFC / vmPFC / LPFC / IFG / SFG / MFG / FP -> frontal lobe
  - MTG / STG -> temporal lobe
  - IPL / SPL -> parietal lobe
  - ACC / PCC -> cingulate cortex
  - thalamus / basal ganglia / striatum -> subcortical structures
- A rewrite is recorded in `AnswerResult.guardrail_flags`.
- `caption_supported` records whether the original term was also present in
  the supplied caption/context.
- The guardrail is strict: output stays at lobe level even when the caption
  names a finer structure.

## Test run

15 questions, hybrid retrieval, alpha=0.1, top-5, prompt v3:

| Metric | Value |
| --- | ---: |
| Retrieval Recall@5 | 0.917 |
| Citation precision | 0.722 |
| Citation recall | 0.792 |
| Abstention accuracy | 0.933 |
| Refused answerable | 0/12 |
| Refused unanswerable | 2/3 |
| Answers with guardrail rewrite | 5/15 |
| Fine-grained rewrites | 8 |

Files:

- `eval/answers.qwen3vl_plus.v3_guardrail_final.jsonl`
- `eval/results.answer_eval.v3_guardrail_final.json`
- `tests/test_guardrail.py`: 29 tests total in the project

## Example

`er_005` originally named `PHG`; after guardrail:

> ... labeled brain regions (e.g., frontal lobe, cingulate cortex, parietal
> lobe, temporal lobe, medial temporal lobe, subcortical structures,
> cerebellum) ...

`er_007` originally named `LPFC`, `FP`, and `ACC`; after guardrail:

> ... nodes labeled as frontal lobe and cingulate cortex ...

## Remaining limitations

- Guardrail is deterministic and dictionary-based; unknown abbreviations can
  still escape.
- It rewrites text after generation, so it cannot repair a wrong causal claim.
- `er_014` gives related evidence and ends with `Not supported...`; automatic
  refusal detection still counts it as answered.
- Answer correctness and citation support still need independent human review.
