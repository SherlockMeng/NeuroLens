# Prompt v3 result

Model: `qwen3-vl-plus`  
Retrieval: hybrid SigLIP + BM25, alpha=0.1, top-5  
Pilot: 15 questions (12 answerable, 3 unanswerable)

| Metric | v1 | v2 | v3 |
| --- | ---: | ---: | ---: |
| Retrieval Recall@5 | 0.917 | 0.917 | 0.917 |
| Citation precision | 0.722 | 0.764 | 0.722 |
| Citation recall | 0.792 | 0.792 | 0.792 |
| Abstention accuracy | 0.867 | 0.667 | **0.933** |
| Refused answerable | 2/12 | 5/12 | **0/12** |
| Refused unanswerable | 3/3 | 3/3 | 2/3 |
| Oracle refusals | 1/12 | 4/12 | **0/12** |
| Mean latency | 6.2 s | 3.5 s | 5.7 s |

## What v3 changed

- Color/location may support **broad regions only**: frontal/parietal/temporal/
  occipital lobe, insula, cingulate cortex, subcortical structures, cerebellum,
  brainstem.
- Fine structures (hippocampus, amygdala, dlPFC, ACC, MTG, etc.) are allowed
  only when they appear in the caption/context.
- Image-based claims must be marked as visual inference.
- Partial support is allowed: answer the supported part, then add a separate
  `Not supported by the supplied evidence: ...` sentence.
- Exact refusal is reserved for the case where nothing is supported.

## Findings

v3 fixes the v2 over-refusal problem: 0/12 answerable questions were refused,
and the oracle run refused 0/12. This is a clear improvement in coverage.

But v3 still has instruction-following failures:

- `er_002` uses visual inference but then lists specific gyri (superior/middle
  frontal, inferior/superior parietal, middle/superior temporal). That violates
  the lobe-level rule.
- `er_005` and `er_007` quote fine node labels from the image (`SFG.L`,
  `IFGorb.R`, `ACC`) instead of staying at lobe level.
- `er_014` is an unanswerable question, but the answer gives related evidence
  and ends with a `Not supported...` sentence. The automatic refusal detector
  treats it as answered, so `2/3` unanswerable refusals understates the actual
  behavior.
- Answer correctness is still pending independent human review.

## Conclusion

v3 is the best of the three on abstention, but it does **not** fully obey the
lobe-level rule. The next step should be a guardrail/post-processor, not a
larger model:

1. Detect banned fine-grained region names in image-inference sentences.
2. If found, rewrite to the parent lobe or mark the sentence unsupported.
3. Add a `partial_support` field to the answer record.
4. Human-review `er_002`, `er_005`, `er_007`, `er_009`, `er_014`.
