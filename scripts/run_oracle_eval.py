#!/usr/bin/env python3
"""Oracle-retrieval evaluation: give Qwen the gold figures directly.

This separates visual reasoning / instruction-following errors from retrieval
errors. Only answerable pilot questions are included.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List

import yaml

from neurolens.answer.vlm import build_vlm


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", default="eval/answers.oracle_qwen3vl_plus.jsonl")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    figures = load_jsonl(Path("data/processed/figures.jsonl"))
    questions = [q for q in load_jsonl(Path("eval/questions.pilot.jsonl")) if q["answerable"]]
    by_id = {item["figure_id"]: item for item in figures}
    models = config["models"]
    vlm = build_vlm(models["vlm_provider"], models["vlm_model"], models.get("vlm_base_url"))

    outputs = []
    for index, question in enumerate(questions, start=1):
        evidence = [by_id[figure_id] for figure_id in question["gold_figure_ids"] if figure_id in by_id]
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
                "answer": result.to_dict(),
            }
        )
        print(f"[{index}/{len(questions)}] {question['qid']} refused={result.refused} latency={result.latency_ms:.0f}ms")

    out = Path(args.out)
    out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in outputs) + "\n", encoding="utf-8")
    latencies = [row["answer"]["latency_ms"] for row in outputs if row["answer"].get("latency_ms")]
    summary = {
        "model": models["vlm_model"],
        "prompt_version": outputs[0]["answer"].get("prompt_version", "") if outputs else "",
        "retriever": "oracle_gold_figures",
        "questions": len(outputs),
        "refused": sum(1 for row in outputs if row["answer"]["refused"]),
        "guardrail_rewrites": sum(
            len(row["answer"].get("guardrail_flags", [])) for row in outputs
        ),
        "answers_with_guardrail": sum(
            1 for row in outputs if row["answer"].get("guardrail_flags")
        ),
        "mean_latency_ms": statistics.mean(latencies) if latencies else None,
        "answer_correctness": "pending human/expert review",
    }
    Path("eval/results.oracle_eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
