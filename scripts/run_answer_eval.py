#!/usr/bin/env python3
"""Run the pilot answer evaluation with hybrid retrieval + Qwen3-VL.

This produces machine-checkable metrics (retrieval, citation IDs, refusal,
latency). Answer correctness still needs human/expert review.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

import yaml

from neurolens.answer.vlm import build_vlm
from neurolens.metrics import (
    abstention_accuracy,
    citation_precision,
    citation_recall,
    mean_recall_at_k,
)
from neurolens.retrieve.hybrid import HybridRetriever


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--out", default="eval/answers.qwen3vl_plus.jsonl")
    parser.add_argument("--summary", default="eval/results.answer_eval.json")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    figures = load_jsonl(Path("data/processed/figures.jsonl"))
    questions = load_jsonl(Path("eval/questions.pilot.jsonl"))
    by_id = {item["figure_id"]: item for item in figures}

    retriever = HybridRetriever(
        figures,
        index_path="data/index/siglip_pilot.npz",
        embed_model="models/siglip-base-patch16-224",
        alpha=args.alpha,
    )
    models = config["models"]
    vlm = build_vlm(models["vlm_provider"], models["vlm_model"], models.get("vlm_base_url"))

    outputs = []
    for index, question in enumerate(questions, start=1):
        started = time.perf_counter()
        hits = retriever.search(question["question"], k=args.k)
        evidence = [by_id[figure_id] for figure_id, _ in hits]
        image_paths = [item["image_path"] for item in evidence]
        result = vlm.answer(
            question=question["question"],
            evidence=evidence,
            image_paths=image_paths,
            question_id=question["qid"],
        )
        outputs.append(
            {
                "qid": question["qid"],
                "question": question["question"],
                "gold_figure_ids": question["gold_figure_ids"],
                "answerable": question["answerable"],
                "retrieved": [figure_id for figure_id, _ in hits],
                "answer": result.to_dict(),
            }
        )
        print(f"[{index}/{len(questions)}] {question['qid']} refused={result.refused} latency={result.latency_ms:.0f}ms")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in outputs) + "\n", encoding="utf-8")

    answerable = [row for row in outputs if row["answerable"]]
    unanswerable = [row for row in outputs if not row["answerable"]]
    retrieved = [row["retrieved"] for row in answerable]
    gold = [row["gold_figure_ids"] for row in answerable]
    cited = [row["answer"]["cited_figure_ids"] for row in answerable]
    pred_refused = [row["answer"]["refused"] for row in outputs]
    gold_unanswerable = [not row["answerable"] for row in outputs]
    latencies = [row["answer"]["latency_ms"] for row in outputs if row["answer"].get("latency_ms")]

    summary = {
        "model": models["vlm_model"],
        "prompt_version": outputs[0]["answer"].get("prompt_version", "") if outputs else "",
        "retriever": "hybrid_siglip_bm25",
        "alpha": args.alpha,
        "k": args.k,
        "questions": len(outputs),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "recall_at_5": mean_recall_at_k(retrieved, gold, 5) if answerable else 0.0,
        "citation_precision": statistics.mean(
            [citation_precision(c, g) for c, g in zip(cited, gold)]
        ) if cited else 0.0,
        "citation_recall": statistics.mean(
            [citation_recall(c, g) for c, g in zip(cited, gold)]
        ) if cited else 0.0,
        "abstention_accuracy": abstention_accuracy(pred_refused, gold_unanswerable),
        "refused_answerable": sum(1 for row in answerable if row["answer"]["refused"]),
        "refused_unanswerable": sum(1 for row in unanswerable if row["answer"]["refused"]),
        "guardrail_rewrites": sum(
            len(row["answer"].get("guardrail_flags", [])) for row in outputs
        ),
        "answers_with_guardrail": sum(
            1 for row in outputs if row["answer"].get("guardrail_flags")
        ),
        "mean_latency_ms": statistics.mean(latencies) if latencies else None,
        "answer_correctness": "pending human/expert review",
    }

    summary_path = Path(args.summary)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Qwen3-VL answer evaluation",
        "",
        f"- Model: `{summary['model']}`",
        f"- Retrieval: hybrid SigLIP + BM25 (alpha={args.alpha}, k={args.k})",
        f"- Questions: {summary['questions']} ({summary['answerable']} answerable, {summary['unanswerable']} unanswerable)",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Retrieval Recall@5 | {summary['recall_at_5']:.3f} |",
        f"| Citation precision (gold) | {summary['citation_precision']:.3f} |",
        f"| Citation recall (gold) | {summary['citation_recall']:.3f} |",
        f"| Abstention accuracy | {summary['abstention_accuracy']:.3f} |",
        f"| Refused answerable | {summary['refused_answerable']}/{summary['answerable']} |",
        f"| Refused unanswerable | {summary['refused_unanswerable']}/{summary['unanswerable']} |",
        f"| Guardrail rewrites | {summary['guardrail_rewrites']} |",
        f"| Answers with guardrail rewrite | {summary['answers_with_guardrail']}/{summary['questions']} |",
        f"| Mean latency | {summary['mean_latency_ms']:.0f} ms |",
        "",
        "Answer correctness and citation support still require human/expert review.",
    ]
    summary_path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {out} and {summary_path}")


if __name__ == "__main__":
    main()
