# Qwen3-VL answer evaluation

- Model: `qwen3-vl-plus`
- Retrieval: hybrid SigLIP + BM25 (alpha=0.1, k=5)
- Questions: 15 (12 answerable, 3 unanswerable)

| Metric | Value |
| --- | ---: |
| Retrieval Recall@5 | 0.917 |
| Citation precision (gold) | 0.764 |
| Citation recall (gold) | 0.792 |
| Abstention accuracy | 0.667 |
| Refused answerable | 5/12 |
| Refused unanswerable | 3/3 |
| Mean latency | 3546 ms |

Answer correctness and citation support still require human/expert review.