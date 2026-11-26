# Visual retrieval baseline

Images: 34; answerable questions: 12

| Method | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| clip_image | 0.167 | 0.583 | 0.750 |
| clip_caption | 0.000 | 0.333 | 0.417 |
| clip_image_bm25 | 0.500 | 0.917 | 1.000 |

SigLIP/CLIP image retrieval is a generic zero-shot baseline; it is not expected to read scientific labels reliably. The hybrid column combines normalized image score with normalized BM25 caption score.