# Qwen3-VL answer evaluation

- Model: `qwen3-vl-plus`
- Retrieval: hybrid SigLIP + BM25 (alpha=0.1, k=5)
- Questions: 15 (12 answerable, 3 unanswerable)

| Metric | Value |
| --- | ---: |
| Retrieval Recall@5 | 0.917 |
| Citation precision (gold) | 0.722 |
| Citation recall (gold) | 0.792 |
| Abstention accuracy | 0.867 |
| Refused answerable | 2/12 |
| Refused unanswerable | 3/3 |
| Mean latency | 6184 ms |

Answer correctness and citation support still require human/expert review.