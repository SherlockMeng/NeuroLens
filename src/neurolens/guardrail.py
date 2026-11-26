"""Deterministic lobe-level guardrail for generated answers.

The VLM may name fine-grained structures that are not present in the supplied
caption/context. This post-processor replaces those names with a parent region
and records every rewrite, so the behavior is auditable rather than hidden.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Sequence, Tuple


# Longer phrases first so "parahippocampal gyrus" wins over "hippocampus".
FINE_TO_MAJOR: Tuple[Tuple[str, str], ...] = (
    ("FrontalPole.LPFC", "frontal lobe"),
    ("DorsalAttention.FEF", "frontal lobe"),
    ("parahippocampal gyrus", "medial temporal lobe"),
    ("dorsomedial prefrontal cortex", "frontal lobe"),
    ("dorsolateral prefrontal cortex", "frontal lobe"),
    ("ventromedial prefrontal cortex", "frontal lobe"),
    ("ventrolateral prefrontal cortex", "frontal lobe"),
    ("orbitofrontal cortex", "frontal lobe"),
    ("anterior prefrontal cortex", "frontal lobe"),
    ("medial prefrontal cortex", "frontal lobe"),
    ("lateral prefrontal cortex", "frontal lobe"),
    ("prefrontal cortex", "frontal lobe"),
    ("frontal pole", "frontal lobe"),
    ("anterior cingulate cortex", "cingulate cortex"),
    ("posterior cingulate cortex", "cingulate cortex"),
    ("middle temporal gyrus", "temporal lobe"),
    ("superior temporal gyrus", "temporal lobe"),
    ("inferior temporal gyrus", "temporal lobe"),
    ("inferior frontal gyrus", "frontal lobe"),
    ("superior frontal gyrus", "frontal lobe"),
    ("middle frontal gyrus", "frontal lobe"),
    ("inferior parietal lobule", "parietal lobe"),
    ("superior parietal lobule", "parietal lobe"),
    ("fusiform gyrus", "temporal lobe"),
    ("parahippocampal", "medial temporal lobe"),
    ("entorhinal cortex", "medial temporal lobe"),
    ("perirhinal cortex", "medial temporal lobe"),
    ("hippocampus", "medial temporal lobe"),
    ("amygdala", "medial temporal lobe"),
    ("hippocampal", "medial temporal lobe"),
    ("amygdalar", "medial temporal lobe"),
    ("thalamus", "subcortical structures"),
    ("basal ganglia", "subcortical structures"),
    ("striatum", "subcortical structures"),
    ("caudate", "subcortical structures"),
    ("putamen", "subcortical structures"),
    ("pallidum", "subcortical structures"),
    ("fpLPFC", "frontal lobe"),
    ("rPFC", "frontal lobe"),
    ("mPFC", "frontal lobe"),
    ("IFGorb", "frontal lobe"),
    ("FP", "frontal lobe"),
    ("SFGdor", "frontal lobe"),
    ("LPFC", "frontal lobe"),
    ("FEF", "frontal lobe"),
    ("FrontalPole", "frontal lobe"),
    ("dlPFC", "frontal lobe"),
    ("vmPFC", "frontal lobe"),
    ("vlPFC", "frontal lobe"),
    ("OFC", "frontal lobe"),
    ("ACC", "cingulate cortex"),
    ("PCC", "cingulate cortex"),
    ("MTG", "temporal lobe"),
    ("STG", "temporal lobe"),
    ("ITG", "temporal lobe"),
    ("IFG", "frontal lobe"),
    ("SFG", "frontal lobe"),
    ("MFG", "frontal lobe"),
    ("PHG", "medial temporal lobe"),
    ("HIP", "medial temporal lobe"),
    ("IPL", "parietal lobe"),
    ("SPL", "parietal lobe"),
)


SOURCE_ALIASES = {
    "hippocampus": ("hippocampus", "hippocampal", "hippocampi"),
    "amygdala": ("amygdala", "amygdalar", "amygdalae"),
    "thalamus": ("thalamus", "thalamic"),
    "striatum": ("striatum", "striatal"),
}


def _evidence_text(evidence: Sequence[Dict[str, Any]]) -> str:
    return " ".join(
        str(item.get(key, ""))
        for item in evidence
        for key in ("title", "caption", "context")
    ).lower()


def _term_pattern(term: str) -> re.Pattern[str]:
    escaped = re.escape(term)
    if term.isupper() or any(ch.isupper() for ch in term):
        return re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", re.IGNORECASE)
    return re.compile(rf"\b{escaped}\b", re.IGNORECASE)


PARENT_REGIONS = (
    "frontal lobe",
    "parietal lobe",
    "temporal lobe",
    "occipital lobe",
    "cingulate cortex",
    "medial temporal lobe",
    "subcortical structures",
    "cerebellum",
    "brainstem",
)


def _dedupe_parents(text: str) -> str:
    for parent in PARENT_REGIONS:
        p = re.escape(parent)
        # A, A, A -> A
        text = re.sub(rf"\b{p}(?:\s*,\s*{p})+\b", parent, text, flags=re.IGNORECASE)
        # A, and A -> A
        text = re.sub(rf"\b{p}\s*,\s*and\s+{p}\b", parent, text, flags=re.IGNORECASE)
    # "A, and B" -> "A and B"
    text = re.sub(r",\s+and\s+", " and ", text)
    return text


def _cleanup_guardrail_text(text: str) -> str:
    """Remove duplicate phrases introduced by two terms mapping to one parent."""
    # "cingulate cortex (cingulate cortex)" -> "cingulate cortex"
    text = re.sub(
        r"\b([A-Za-z][A-Za-z -]{2,})\s*\(\s*\1\s*\)",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )
    # "subcortical structures/subcortical structures" -> "subcortical structures"
    text = re.sub(
        r"\b([A-Za-z][A-Za-z -]{2,})\s*/\s*\1\b",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )
    # "subcortical structures (e.g., subcortical structures, subcortical structures)"
    text = re.sub(
        r"\b([A-Za-z][A-Za-z -]{2,})\s*\(\s*(?:e\.g\.,?\s*)?(?:\1\s*,\s*)+\1\s*\)",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )
    # "frontal lobe and frontal lobe" -> "frontal lobe"
    text = re.sub(
        r"\b([A-Za-z][A-Za-z -]{2,})\s+and\s+\1\b",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )
    # "frontal lobe.R" -> "right frontal lobe"
    for parent in ("frontal lobe", "parietal lobe", "temporal lobe", "occipital lobe", "cingulate cortex", "subcortical structures"):
        text = text.replace(f"{parent}.R", f"right {parent}").replace(f"{parent}.L", f"left {parent}")
    return _dedupe_parents(text)


def apply_lobe_guardrail(
    answer: str,
    evidence: Sequence[Dict[str, Any]],
) -> Tuple[str, List[Dict[str, str]]]:
    """Replace fine-grained labels with parent regions.

    The guardrail outputs lobe-level anatomy even when a caption names a finer
    structure. Each rewrite records whether the term was also present in the
    supplied caption/context, so the audit trail preserves that distinction.
    The function is deterministic: the same answer and evidence always produce
    the same output.
    """
    source_text = _evidence_text(evidence)
    if not answer:
        return answer, []

    sentences = re.split(r"(?<=[.!?])\s+", answer)
    flags: List[Dict[str, str]] = []
    rewritten: List[str] = []

    for sentence in sentences:
        updated = sentence
        for term, replacement in FINE_TO_MAJOR:
            pattern = _term_pattern(term)
            caption_supported = any(
                _term_pattern(alias).search(source_text)
                for alias in SOURCE_ALIASES.get(term, (term,))
            )
            if not pattern.search(updated):
                continue
            updated = pattern.sub(replacement, updated)
            flags.append(
                {
                    "term": term,
                    "replacement": replacement,
                    "sentence": sentence,
                    "caption_supported": str(caption_supported).lower(),
                }
            )
        rewritten.append(updated)

    if not flags:
        return _cleanup_guardrail_text(answer), []

    note_terms = []
    for flag in flags:
        pair = f"{flag['term']} → {flag['replacement']}"
        if pair not in note_terms:
            note_terms.append(pair)
    body = _cleanup_guardrail_text(" ".join(rewritten).strip())
    note = (
        "Guardrail: replaced fine-grained labels with parent regions: "
        + "; ".join(note_terms)
        + ". Rewrites are recorded in guardrail_flags; caption_supported indicates "
        "whether the original term also appeared in the supplied text."
    )
    return body + "\n\n" + note, flags
