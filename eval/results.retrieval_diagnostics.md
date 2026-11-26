# Retrieval diagnostics

12 answerable pilot questions, 34 figures.

## Paper-scoped candidates

Offline check: restrict candidates to figures from the paper named in the
question (all 12 questions contain a PMC ID).

| Method | Recall@1 | Recall@5 |
| --- | ---: | ---: |
| BM25, no paper filter | 0.583 | 0.917 |
| BM25, paper-scoped | 0.667 | 1.000 |
| SigLIP+BM25, paper-scoped | 0.583 | 1.000 |

`er_004` moves from rank 6 (no filter) to rank 2 (paper-scoped BM25).

Caveat: this is a candidate-routing gain, not a better embedding. Questions
without an explicit paper ID need entity linking or title/abstract routing.

## Evidence-text gaps

- `context` is empty for 34/34 figure records.
- 10/34 captions are longer than the 900-character prompt limit.
- Longest caption: 2,563 characters.

These are likely larger bottlenecks for answer quality than changing the image
embedding, because the model is currently answering mostly from truncated
captions with no results-section context.
