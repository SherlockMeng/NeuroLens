#!/usr/bin/env python3
"""Create panel crops from OCR-detected A/B/C labels.

This is deliberately conservative: a figure gets panels only when at least two
single-letter panel labels are detected. Cells are equal-sized; OCR labels are
used for naming and the bbox is stored for audit.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image


LABEL_RE = re.compile(r"^[\(\[]?([A-H])[\)\].:]?$")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def cluster(values: List[float], tolerance: float) -> List[float]:
    if not values:
        return []
    values = sorted(values)
    groups = [[values[0]]]
    for value in values[1:]:
        if value - groups[-1][-1] <= tolerance:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [sum(group) / len(group) for group in groups]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/figures.jsonl")
    parser.add_argument("--out-dir", default="data/raw/panels")
    parser.add_argument("--min-score", type=float, default=0.8)
    args = parser.parse_args()

    figures = load_jsonl(Path(args.manifest))
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    for figure in figures:
        figure["panels"] = []
        image_path = Path(figure["image_path"])
        if not image_path.exists():
            continue
        labels: List[Tuple[str, float, float, float]] = []
        for block in figure.get("ocr_blocks", []):
            match = LABEL_RE.fullmatch(block.get("text", "").strip())
            if not match or float(block.get("score", 0)) < args.min_score:
                continue
            box = block.get("box", [])
            if len(box) != 4:
                continue
            x = sum(point[0] for point in box) / 4
            y = sum(point[1] for point in box) / 4
            labels.append((match.group(1), float(x), float(y), float(block.get("score", 0))))
        # One detection per letter; keep the highest-confidence one.
        best: Dict[str, Tuple[str, float, float, float]] = {}
        for item in labels:
            if item[0] not in best or item[3] > best[item[0]][3]:
                best[item[0]] = item
        labels = sorted(best.values(), key=lambda item: (item[2], item[1]))
        if len(labels) < 2:
            continue

        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        width, height = image.size
        xs = cluster([item[1] for item in labels], tolerance=width * 0.12)
        ys = cluster([item[2] for item in labels], tolerance=height * 0.12)
        cols = min(max(len(xs), 1), 4)
        rows = min(max(len(ys), 1), 4)
        # Row-major order, using cluster membership rather than raw y, which
        # can differ by a few pixels within the same panel row.
        labels.sort(
            key=lambda item: (
                min(range(len(ys)), key=lambda i: abs(item[2] - ys[i])),
                min(range(len(xs)), key=lambda i: abs(item[1] - xs[i])),
            )
        )
        if cols == 1 and rows == 1:
            continue
        # Conservative: only crop a regular grid with one label per cell.
        if cols * rows != len(labels):
            continue

        figure_dir = out_root / figure["figure_id"]
        figure_dir.mkdir(parents=True, exist_ok=True)
        cells: List[Dict[str, Any]] = []
        for row in range(rows):
            for col in range(cols):
                x0 = round(width * col / cols)
                x1 = round(width * (col + 1) / cols)
                y0 = round(height * row / rows)
                y1 = round(height * (row + 1) / rows)
                pad_x = max(4, round(width * 0.01))
                pad_y = max(4, round(height * 0.01))
                x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
                x1, y1 = min(width, x1 + pad_x), min(height, y1 + pad_y)
                if x1 - x0 < 40 or y1 - y0 < 40:
                    continue
                cell = image.crop((x0, y0, x1, y1))
                if max(cell.size) < 500:
                    cell = cell.resize((cell.width * 2, cell.height * 2), Image.LANCZOS)
                label = labels[len(cells)][0] if len(labels) == rows * cols else f"r{row + 1}c{col + 1}"
                path = figure_dir / f"{figure['figure_id']}_{label}.png"
                cell.save(path)
                cells.append(
                    {
                        "label": label,
                        "path": str(path),
                        "bbox": [x0, y0, x1, y1],
                        "width": cell.width,
                        "height": cell.height,
                    }
                )
        figure["panels"] = cells
        print(f"{figure['figure_id']}: {len(cells)} panels ({rows}x{cols})")

    Path(args.manifest).write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in figures) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote panel metadata to {args.manifest}")


if __name__ == "__main__":
    main()
