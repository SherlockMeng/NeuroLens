#!/usr/bin/env python3
"""Compare CLIP image retrieval, caption CLIP, and image+BM25 hybrid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from neurolens.metrics import mean_recall_at_k, recall_at_k
from neurolens.retrieve.bm25 import BM25
from neurolens.retrieve.clip import CLIPEmbedder


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def minmax(values: np.ndarray) -> np.ndarray:
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/figures.jsonl")
    parser.add_argument("--questions", default="eval/questions.pilot.jsonl")
    parser.add_argument("--index", default="data/index/clip_pilot.npz")
    parser.add_argument("--out", default="eval/results.visual_baseline.json")
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--alpha", type=float, default=0.1, help="image weight in image+BM25 hybrid")
    args = parser.parse_args()

    figures = load_jsonl(Path(args.manifest))
    questions = load_jsonl(Path(args.questions))
    data = np.load(args.index, allow_pickle=True)
    ids = list(data["ids"])
    image_emb = data["image_embeddings"]
    caption_emb = data["caption_embeddings"]
    if ids != [item["figure_id"] for item in figures]:
        raise SystemExit("Index order does not match manifest")

    embedder = CLIPEmbedder(args.model)
    documents = [
        " ".join(
            [
                item.get("title", ""),
                item.get("caption", ""),
                item.get("context", ""),
                item.get("paper_id", ""),
            ]
        )
        for item in figures
    ]
    bm25 = BM25(documents, ids)

    answerable = [q for q in questions if q["answerable"]]
    query_emb = embedder.embed_texts([q["question"] for q in questions])

    methods = {"clip_image": [], "clip_caption": [], "clip_image_bm25": []}
    rows = []
    for question, q_emb in zip(questions, query_emb):
        image_scores = image_emb @ q_emb
        caption_scores = caption_emb @ q_emb
        bm25_scores = np.array(
            [dict(bm25.search(question["question"], k=len(ids))).get(figure_id, 0.0) for figure_id in ids]
        )
        hybrid = args.alpha * minmax(image_scores) + (1 - args.alpha) * minmax(bm25_scores)

        rankings = {
            "clip_image": [ids[i] for i in np.argsort(-image_scores)],
            "clip_caption": [ids[i] for i in np.argsort(-caption_scores)],
            "clip_image_bm25": [ids[i] for i in np.argsort(-hybrid)],
        }
        row = {"qid": question["qid"], "gold": question["gold_figure_ids"], "answerable": question["answerable"]}
        for method, ranking in rankings.items():
            row[method] = ranking[:10]
            if question["answerable"]:
                methods[method].append(ranking)
        rows.append(row)

    gold = [q["gold_figure_ids"] for q in answerable]
    summary = {}
    for method, rankings in methods.items():
        summary[method] = {
            "recall_at_1": mean_recall_at_k(rankings, gold, 1),
            "recall_at_5": mean_recall_at_k(rankings, gold, 5),
            "recall_at_10": mean_recall_at_k(rankings, gold, 10),
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "alpha": args.alpha, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Visual retrieval baseline", "", f"Images: {len(figures)}; answerable questions: {len(answerable)}", "", "| Method | Recall@1 | Recall@5 | Recall@10 |", "| --- | ---: | ---: | ---: |"]
    for method, metrics in summary.items():
        lines.append(f"| {method} | {metrics['recall_at_1']:.3f} | {metrics['recall_at_5']:.3f} | {metrics['recall_at_10']:.3f} |")
    lines.append("")
    lines.append("SigLIP/CLIP image retrieval is a generic zero-shot baseline; it is not expected to read scientific labels reliably. The hybrid column combines normalized image score with normalized BM25 caption score.")
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({"summary": summary, "alpha": args.alpha}, ensure_ascii=False, indent=2))
    print(f"Wrote {out} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
