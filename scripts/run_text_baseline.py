#!/usr/bin/env python3
"""Run the text-only BM25 baseline over pilot figure captions.

No model download, no API key. This is a lower bound before image embeddings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from neurolens.metrics import mean_recall_at_k, recall_at_k
from neurolens.retrieve.bm25 import BM25


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures", default="data/processed/figures.jsonl")
    parser.add_argument("--questions", default="eval/questions.pilot.jsonl")
    parser.add_argument("--out", default="eval/results.text_baseline.json")
    args = parser.parse_args()

    figures = load_jsonl(Path(args.figures))
    questions = load_jsonl(Path(args.questions))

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
    ids = [item["figure_id"] for item in figures]
    retriever = BM25(documents, ids)

    answerable = [q for q in questions if q["answerable"]]
    retrieved = []
    results = []
    for question in questions:
        hits = retriever.search(question["question"], k=10)
        hit_ids = [figure_id for figure_id, _ in hits]
        row = {
            "qid": question["qid"],
            "question": question["question"],
            "answerable": question["answerable"],
            "gold_figure_ids": question["gold_figure_ids"],
            "top10": [{"figure_id": figure_id, "score": score} for figure_id, score in hits],
            "recall_at_1": recall_at_k(hit_ids, question["gold_figure_ids"], 1)
            if question["answerable"]
            else None,
            "recall_at_5": recall_at_k(hit_ids, question["gold_figure_ids"], 5)
            if question["answerable"]
            else None,
            "recall_at_10": recall_at_k(hit_ids, question["gold_figure_ids"], 10)
            if question["answerable"]
            else None,
        }
        results.append(row)
        if question["answerable"]:
            retrieved.append(hit_ids)

    gold = [q["gold_figure_ids"] for q in answerable]
    summary = {
        "retriever": "bm25_text_only",
        "figures": len(figures),
        "questions": len(questions),
        "answerable": len(answerable),
        "recall_at_1": mean_recall_at_k(retrieved, gold, 1),
        "recall_at_5": mean_recall_at_k(retrieved, gold, 5),
        "recall_at_10": mean_recall_at_k(retrieved, gold, 10),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Text-only BM25 baseline",
        "",
        f"- Figures: {summary['figures']}",
        f"- Answerable questions: {summary['answerable']}",
        f"- Recall@1: {summary['recall_at_1']:.3f}",
        f"- Recall@5: {summary['recall_at_5']:.3f}",
        f"- Recall@10: {summary['recall_at_10']:.3f}",
        "",
        "| QID | Recall@5 | First gold rank | Top-5 figures |",
        "| --- | ---: | ---: | --- |",
    ]
    for row in results:
        if not row["answerable"]:
            continue
        top_ids = [item["figure_id"] for item in row["top10"]]
        first_rank = next((i + 1 for i, figure_id in enumerate(top_ids) if figure_id in row["gold_figure_ids"]), None)
        lines.append(
            f"| {row['qid']} | {row['recall_at_5']:.0f} | {first_rank or '—'} | {', '.join(top_ids[:5])} |"
        )
    lines.append("")
    out_path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {out_path} and {out_path.with_suffix('.md')}")


if __name__ == "__main__":
    main()
