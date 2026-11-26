# Prompt v1 vs v2

Model: `qwen3-vl-plus`  
Retrieval: hybrid SigLIP + BM25, alpha=0.1, top-5  
Pilot: 15 questions (12 answerable, 3 unanswerable)

| Metric | v1 | v2 |
| --- | ---: | ---: |
| Retrieval Recall@5 | 0.917 | 0.917 |
| Citation precision vs gold | 0.722 | 0.764 |
| Citation recall vs gold | 0.792 | 0.792 |
| Abstention accuracy | 0.867 | 0.667 |
| Refused answerable | 2/12 | 5/12 |
| Refused unanswerable | 3/3 | 3/3 |
| Mean latency | 6.2 s | 3.5 s |
| Oracle refusals (12 answerable) | 1/12 | 4/12 |

## What v2 changed

- Caption/context are explicitly marked authoritative.
- Brain regions and contrasts may only be named if they appear in the supplied text.
- Region names must not be inferred from colors, blobs, or coordinates.
- Partial answer followed by a refusal is prohibited.
- Citations must be exact, separate, and figure-level.

Files:

- `src/neurolens/prompts.py`: `SYSTEM_PROMPT_V1`, `SYSTEM_PROMPT_V2`, `PROMPT_VERSION`
- `src/neurolens/answer/vlm.py`: uses the active prompt and records `prompt_version`
- `src/neurolens/schema.py`: `AnswerResult.prompt_version`

## Conclusion

v2 is **stricter but not better overall**. Citation precision rises slightly, but abstention accuracy falls from 0.867 to 0.667 because v2 refuses too many answerable questions. The oracle run also refuses 4/12, so this is not only a retrieval problem.

The next iteration should be **v2.1**:

- Keep the caption-authority rule.
- If no part is supported: exact refusal.
- If part is supported: answer only that part, and explicitly mark the unsupported sub-question instead of refusing the whole answer.
- Keep exact figure citations and no panel letters.
