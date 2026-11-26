#!/usr/bin/env python3
"""Extract figure text with RapidOCR and enrich figures.jsonl.

Usage:
    PYTHONPATH=src python scripts/extract_ocr.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from rapidocr_onnxruntime import RapidOCR


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/figures.jsonl")
    parser.add_argument("--out", default="data/processed/ocr.jsonl")
    parser.add_argument("--min-score", type=float, default=0.5)
    args = parser.parse_args()

    figures = load_jsonl(Path(args.manifest))
    engine = RapidOCR()
    cache: Dict[str, Dict[str, Any]] = {}

    for index, figure in enumerate(figures, start=1):
        path = Path(figure["image_path"])
        if not path.exists():
            print(f"[{index}/{len(figures)}] missing {path}")
            continue
        result, _ = engine(str(path))
        blocks = []
        for item in result or []:
            box, text, score = item
            text = " ".join(str(text).split())
            if not text or float(score) < args.min_score:
                continue
            blocks.append(
                {
                    "text": text,
                    "score": round(float(score), 4),
                    "box": [[round(float(x), 1), round(float(y), 1)] for x, y in box],
                }
            )
        # Read top-to-bottom, left-to-right so OCR text is stable.
        blocks.sort(key=lambda block: (min(point[1] for point in block["box"]), min(point[0] for point in block["box"])))
        lines: List[str] = []
        seen = set()
        for block in blocks:
            if block["text"] not in seen:
                seen.add(block["text"])
                lines.append(block["text"])
        cache[figure["figure_id"]] = {
            "figure_id": figure["figure_id"],
            "ocr_text": "\n".join(lines),
            "ocr_blocks": blocks,
        }
        print(f"[{index}/{len(figures)}] {figure['figure_id']}: {len(lines)} lines")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in cache.values()) + "\n",
        encoding="utf-8",
    )

    for figure in figures:
        item = cache.get(figure["figure_id"], {})
        figure["ocr_text"] = item.get("ocr_text", "")
        figure["ocr_blocks"] = item.get("ocr_blocks", [])
    Path(args.manifest).write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in figures) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {out} and enriched {args.manifest}")


if __name__ == "__main__":
    main()
