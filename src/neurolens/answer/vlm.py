"""VLM clients for figure-grounded answers.

API first (Qwen-VL through an OpenAI-compatible endpoint). A local Qwen path is
kept as an explicit extension point rather than being silently mixed into the
API pipeline.
"""

from __future__ import annotations

import base64
import mimetypes
import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from neurolens.guardrail import apply_lobe_guardrail
from neurolens.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt
from neurolens.schema import AnswerResult

CITATION_RE = re.compile(r"\[FIG:([^\]]+)\]")
REFUSAL_MARKER = "insufficient evidence in the current corpus"


def _data_url(path: str | Path) -> str:
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def parse_citations(text: str, allowed_ids: Optional[Sequence[str]] = None) -> List[str]:
    """Extract figure IDs, normalizing panel suffixes to the parent figure.

    Models often cite ``fig_3A`` when the supplied ID is ``fig_3``. The panel
    reference is useful, but evaluation and provenance are figure-level, so we
    map ``..._fig_3A`` back to ``..._fig_3`` when the parent is in the evidence.
    """
    allowed = set(allowed_ids or [])
    seen = set()
    citations: List[str] = []
    for match in CITATION_RE.findall(text or ""):
        # Some models emit [FIG:A, FIG:B] instead of [FIG:A] [FIG:B].
        parts = re.split(r"[,;]\s*", match)
        for part in parts:
            figure_id = re.sub(r"^FIG:", "", part.strip(), flags=re.I)
            if allowed and figure_id not in allowed:
                parent = re.sub(r"([_-]?fig_\d+)[A-Za-z]$", r"\1", figure_id)
                if parent in allowed:
                    figure_id = parent
            if figure_id and figure_id not in seen:
                seen.add(figure_id)
                citations.append(figure_id)
    return citations


def is_refusal(text: str) -> bool:
    return REFUSAL_MARKER in (text or "").lower()


class VLMClient(ABC):
    @abstractmethod
    def answer(
        self,
        question: str,
        evidence: Sequence[Dict[str, Any]],
        image_paths: Optional[Sequence[str]] = None,
        question_id: str = "",
    ) -> AnswerResult:
        raise NotImplementedError


class OpenAICompatibleVLM(VLMClient):
    """Works with DashScope Qwen-VL and other OpenAI-compatible providers."""

    def __init__(
        self,
        model: str = "qwen3-vl-plus",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        api_key_env: str = "DASHSCOPE_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 700,
    ):
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the openai package to use the API client") from exc

        key = api_key or os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"Set {api_key_env} or pass api_key explicitly")

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(api_key=key, base_url=base_url or os.environ.get("DASHSCOPE_BASE_URL"))

    def answer(
        self,
        question: str,
        evidence: Sequence[Dict[str, Any]],
        image_paths: Optional[Sequence[str]] = None,
        question_id: str = "",
    ) -> AnswerResult:
        started = time.perf_counter()
        prompt = build_user_prompt(question, evidence)
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for path in (image_paths or [])[:5]:
            if path and Path(path).exists():
                content.append({"type": "image_url", "image_url": {"url": _data_url(path)}})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        text = (response.choices[0].message.content or "").strip()
        text, guardrail_flags = apply_lobe_guardrail(text, evidence)
        latency_ms = (time.perf_counter() - started) * 1000
        return AnswerResult(
            question_id=question_id,
            answer=text,
            cited_figure_ids=parse_citations(
                text, [item.get("figure_id", "") for item in evidence]
            ),
            evidence_ids=[item.get("figure_id", "") for item in evidence],
            refused=is_refusal(text),
            model=self.model,
            prompt_version=PROMPT_VERSION,
            guardrail_flags=guardrail_flags,
            latency_ms=latency_ms,
        )


class LocalQwenVLM(VLMClient):
    """Extension point for Qwen2.5-VL / Qwen3-VL on Apple Silicon or CUDA.

    Keep this out of the critical path until the API pipeline and evaluation are
    stable. Use mlx-vlm on Apple Silicon or vLLM on NVIDIA, then implement the
    same ``answer`` contract.
    """

    def __init__(self, model: str = "Qwen/Qwen3-VL-8B-Instruct"):
        self.model = model

    def answer(
        self,
        question: str,
        evidence: Sequence[Dict[str, Any]],
        image_paths: Optional[Sequence[str]] = None,
        question_id: str = "",
    ) -> AnswerResult:
        raise NotImplementedError(
            "Local Qwen is the Week 2 extension. Implement mlx-vlm/vLLM inference "
            "behind this interface; do not block the retrieval baseline on it."
        )


def build_vlm(provider: str, model: str, base_url: Optional[str] = None) -> VLMClient:
    if provider == "api":
        return OpenAICompatibleVLM(
            model=model,
            base_url=os.environ.get("DASHSCOPE_BASE_URL") or base_url,
        )
    if provider == "local":
        return LocalQwenVLM(model=model)
    raise ValueError(f"Unknown VLM provider: {provider}")
