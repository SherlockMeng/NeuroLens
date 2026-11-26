#!/usr/bin/env python3
"""Run one question end-to-end through retrieval + Qwen-VL.

Example:
    PYTHONPATH=src python scripts/ask_one.py --qid er_001 --k 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

from neurolens.answer.vlm import build_vlm
from neurolens.retrieve.bm25 import BM25
from neurolens.retrieve.hybrid import HybridRetriever


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qid", default="er_001")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--retriever", choices=["hybrid", "bm25"], default="hybrid")
    parser.add_argument("--index", default="data/index/siglip_pilot.npz")
    parser.add_argument("--embed-model", default="models/siglip-base-patch16-224")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--use-panels", action="store_true", help="Send detected panel crops for figures that have them")
    parser.add_argument("--out", default="eval/answers.smoke.json")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    figures = load_jsonl(Path("data/processed/figures.jsonl"))
    questions = {row["qid"]: row for row in load_jsonl(Path("eval/questions.pilot.jsonl"))}
    if args.qid not in questions:
        raise SystemExit(f"Unknown qid: {args.qid}")

    documents = [
        " ".join(
            [
                item.get("title", ""),
                item.get("caption", ""),
                item.get("context", ""),
                item.get("ocr_text", ""),
                item.get("paper_id", ""),
            ]
        )
        for item in figures
    ]
    ids = [item["figure_id"] for item in figures]
    by_id = {item["figure_id"]: item for item in figures}
    question = questions[args.qid]
    if args.retriever == "hybrid" and Path(args.index).exists() and Path(args.embed_model).exists():
        retriever = HybridRetriever(
            figures, args.index, args.embed_model, alpha=args.alpha
        )
        hits = retriever.search(question["question"], k=args.k)
    else:
        retriever = BM25(documents, ids)
        hits = retriever.search(question["question"], k=args.k)
    evidence = [by_id[figure_id] for figure_id, _ in hits]
    image_paths = [item["image_path"] for item in evidence if item.get("image_path")]
    if args.use_panels:
        panel_paths = []
        for item in evidence:
            panels = item.get("panels") or []
            if panels:
                panel_paths.extend(panel["path"] for panel in panels[:2])
            else:
                panel_paths.append(item["image_path"])
            if len(panel_paths) >= 5:
                break
        image_paths = panel_paths[:5]

    models = config["models"]
    vlm = build_vlm(
        models["vlm_provider"],
        args.model or models["vlm_model"],
        args.base_url or models.get("vlm_base_url"),
    )
    result = vlm.answer(
        question=question["question"],
        evidence=evidence,
        image_paths=image_paths,
        question_id=question["qid"],
    )

    output = {
        "qid": question["qid"],
        "question": question["question"],
        "gold_figure_ids": question["gold_figure_ids"],
        "retrieved": [figure_id for figure_id, _ in hits],
        "images_sent": image_paths,
        "answer": result.to_dict(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
