# Qwen3-VL answer evaluation

- Model: `qwen3-vl-plus`
- Retrieval: hybrid SigLIP + BM25 (alpha=0.1, k=5)
- Questions: 15 (12 answerable, 3 unanswerable)

| Metric | Value |
| --- | ---: |
| Retrieval Recall@5 | 0.917 |
| Citation precision (gold) | 0.728 |
| Citation recall (gold) | 0.833 |
| Abstention accuracy | 0.933 |
| Refused answerable | 0/12 |
| Refused unanswerable | 2/3 |
| Guardrail rewrites | 41 |
| Answers with guardrail rewrite | 11/15 |
| Mean latency | 7167 ms |

Answer correctness and citation support still require human/expert review.