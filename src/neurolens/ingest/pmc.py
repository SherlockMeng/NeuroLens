"""Minimal PMC JATS parser for figure + caption extraction.

This is intentionally small and dependency-free. JATS files vary, so test on
10 papers first; do not assume every <fig> has a <graphic> or a caption.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional

from neurolens.schema import FigureRecord, PaperRecord

XLink = "{http://www.w3.org/1999/xlink}href"


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _text(element: Optional[ET.Element]) -> str:
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def _first(root: ET.Element, name: str) -> Optional[ET.Element]:
    for element in root.iter():
        if _local_name(element.tag) == name:
            return element
    return None


def _all(root: ET.Element, name: str) -> List[ET.Element]:
    return [element for element in root.iter() if _local_name(element.tag) == name]


def _child(element: ET.Element, name: str) -> Optional[ET.Element]:
    for child in list(element):
        if _local_name(child.tag) == name:
            return child
    return None


def _clean_id(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return value or "unknown"


def _ancestor(element: ET.Element, parent_map: Dict[ET.Element, ET.Element], name: str) -> Optional[ET.Element]:
    current = parent_map.get(element)
    while current is not None:
        if _local_name(current.tag) == name:
            return current
        current = parent_map.get(current)
    return None


def _figure_context(
    root: ET.Element,
    fig: ET.Element,
    label: str,
    parent_map: Dict[ET.Element, ET.Element],
    max_chars: int = 3000,
) -> str:
    """Extract Results-like paragraphs that reference or surround a figure."""
    paragraphs = [element for element in root.iter() if _local_name(element.tag) == "p"]
    rid = fig.attrib.get("id", "")
    referenced: List[ET.Element] = []
    if rid:
        for paragraph in paragraphs:
            for xref in paragraph.iter():
                if _local_name(xref.tag) == "xref" and xref.attrib.get("rid") == rid:
                    referenced.append(paragraph)
                    break
    if not referenced:
        number = re.search(r"(\d+)", label or "")
        if number:
            pattern = re.compile(rf"Fig(?:ure)?\.?\s*{number.group(1)}\b", re.I)
            referenced = [paragraph for paragraph in paragraphs if pattern.search(_text(paragraph))]

    pieces: List[str] = []
    seen: set[str] = set()
    if referenced:
        for paragraph in referenced:
            try:
                index = paragraphs.index(paragraph)
            except ValueError:
                index = -1
            for neighbor in (paragraphs[index - 1 : index], [paragraph], paragraphs[index + 1 : index + 2]):
                for item in neighbor:
                    text = _text(item)
                    if text and text not in seen:
                        seen.add(text)
                        pieces.append(text)

    if not pieces:
        section = _ancestor(fig, parent_map, "sec")
        if section is not None:
            for paragraph in section.iter():
                if _local_name(paragraph.tag) != "p":
                    continue
                text = _text(paragraph)
                if text and text not in seen:
                    seen.add(text)
                    pieces.append(text)

    context = "\n\n".join(pieces).strip()
    if len(context) > max_chars:
        context = context[: max_chars - 1].rstrip() + "…"
    return context


def _figure_id(paper_id: str, label: str, index: int) -> str:
    """Stable, readable ID derived from the figure label when possible.

    Examples: "Fig. 2" -> PMC123_fig_2; "Extended Data Fig. 1" ->
    PMC123_ext_fig_1; empty label -> PMC123_fig_unlabeled_3.
    """
    raw = (label or "").strip()
    match = re.search(r"(?:Extended\s+Data\s+)?Fig(?:ure)?\.?\s*(\d+)", raw, re.I)
    if match:
        prefix = "ext_fig" if "extended" in raw.lower() else "fig"
        return f"{paper_id}_{prefix}_{match.group(1)}"
    if re.fullmatch(r"\d+", raw):
        return f"{paper_id}_fig_{raw}"
    return f"{paper_id}_fig_unlabeled_{index}"


def _paper_id(root: ET.Element, fallback: str) -> str:
    for article_id in _all(root, "article-id"):
        kind = article_id.attrib.get("pub-id-type", "").lower()
        if kind in {"pmc", "pmcid"} and article_id.text:
            return _clean_id(article_id.text)
    return _clean_id(fallback)


def _year(root: ET.Element) -> Optional[int]:
    for element in root.iter():
        if _local_name(element.tag) in {"year", "pub-date"}:
            text = _text(element)
            match = re.search(r"(19|20)\d{2}", text)
            if match:
                return int(match.group(0))
    return None


def parse_pmc_article(
    xml_path: str | Path,
    paper_id: Optional[str] = None,
    image_dir: Optional[str | Path] = None,
) -> PaperRecord:
    """Parse one PMC JATS XML file into a PaperRecord.

    ``image_dir`` is the local directory containing the downloaded figure
    images. The returned image paths are not checked for existence.
    """
    path = Path(xml_path)
    if not path.exists():
        raise FileNotFoundError(path)

    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Could not parse JATS XML: {path}") from exc

    fallback_id = paper_id or path.stem
    resolved_paper_id = _paper_id(root, fallback_id)
    title = _text(_first(root, "article-title")) or path.stem

    doi = ""
    for article_id in _all(root, "article-id"):
        if article_id.attrib.get("pub-id-type", "").lower() == "doi" and article_id.text:
            doi = article_id.text.strip()
            break

    license_text = _text(_first(root, "license"))
    source_url = f"https://doi.org/{doi}" if doi else None

    parent_map: Dict[ET.Element, ET.Element] = {
        child: parent for parent in root.iter() for child in parent
    }

    figures: List[FigureRecord] = []
    used_ids: set[str] = set()
    for index, fig in enumerate(_all(root, "fig"), start=1):
        label = _text(_child(fig, "label"))
        caption = _text(_child(fig, "caption"))
        # Empty captions are not useful evidence; skip them in v0.
        if not caption:
            continue
        graphics = [g for g in fig.iter() if _local_name(g.tag) == "graphic"]
        hrefs = [g.attrib.get(XLink) or g.attrib.get("href", "") for g in graphics]
        hrefs = [href for href in hrefs if href]
        image_path = ""
        if hrefs and image_dir is not None:
            image_path = str(Path(image_dir) / resolved_paper_id / hrefs[0])

        context = _figure_context(root, fig, label, parent_map)
        figure_id = _figure_id(resolved_paper_id, label, index)
        if figure_id in used_ids:
            figure_id = f"{figure_id}_{index}"
        used_ids.add(figure_id)
        figures.append(
            FigureRecord(
                figure_id=figure_id,
                paper_id=resolved_paper_id,
                image_path=image_path,
                caption=caption,
                context=context,
                title=title,
                year=_year(root),
                doi=doi or None,
                source_url=source_url,
                license=license_text or None,
                metadata={"graphic_hrefs": hrefs, "label": label},
            )
        )

    return PaperRecord(
        paper_id=resolved_paper_id,
        title=title,
        year=_year(root),
        doi=doi or None,
        source_url=source_url,
        license=license_text or None,
        figures=figures,
        metadata={"source_xml": str(path)},
    )
