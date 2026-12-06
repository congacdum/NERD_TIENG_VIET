"""Strict structured-output parser, localhost URL validator, and word-level BIO reconstruction."""

from __future__ import annotations

import json
import re
from typing import Any, Collection, Sequence
from urllib.parse import urlparse

from ner.evaluation import PHONER_ENTITY_TYPES

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)
_LOCAL_OLLAMA_HOSTS = {"localhost", "127.0.0.1", "::1"}


def validate_ollama_localhost_url(url: str) -> str:
    """Validate that an Ollama endpoint strictly targets loopback/localhost."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Ollama URL must be a non-empty string.")
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Ollama URL must use http/https scheme, got: {parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    if host not in _LOCAL_OLLAMA_HOSTS:
        raise ValueError(
            f"External LLM endpoints are disallowed; Ollama host must be localhost/127.0.0.1/::1, got: {host!r}"
        )
    return url.strip().rstrip("/")


def _looks_truncated_json(text: str) -> bool:
    """Detect whether an unparseable response stopped mid-JSON object."""
    stripped = text.strip()
    if "{" not in stripped:
        return False
    open_braces = stripped.count("{") - stripped.count("}")
    open_brackets = stripped.count("[") - stripped.count("]")
    if open_braces > 0 or open_brackets > 0:
        return True
    if stripped.startswith("{") and not stripped.endswith("}"):
        return True
    return False


def _extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    """Extract a structured JSON dict from multiline, fenced, or prose-wrapped LLM output."""
    stripped = raw_text.strip()
    if not stripped:
        return None, False

    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj, False
    except json.JSONDecodeError:
        pass

    fenced = _FENCE_RE.search(stripped)
    if fenced:
        try:
            obj = json.loads(fenced.group(1))
            if isinstance(obj, dict):
                return obj, False
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", stripped):
        candidate = stripped[match.start() :]
        try:
            obj, _ = decoder.raw_decode(candidate)
            if isinstance(obj, dict) and ("entities" in obj or match.start() == stripped.find("{")):
                return obj, False
        except json.JSONDecodeError:
            continue

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(stripped[start : end + 1])
            if isinstance(obj, dict):
                return obj, False
        except json.JSONDecodeError:
            pass

    return None, _looks_truncated_json(stripped)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _candidate_ranges(n: int, k: int, cursor: int) -> list[int]:
    if k <= 0 or k > n:
        return []
    tail = list(range(max(0, cursor), n - k + 1))
    head = list(range(0, min(max(0, cursor), n - k + 1)))
    return tail + head


def _locate_text_span(
    tokens: Sequence[str],
    occupied: Sequence[bool],
    seen_spans: set[tuple[str, int, int]],
    etype: str,
    entity_text: str,
    cursor: int,
) -> tuple[str, tuple[int, int] | None, bool]:
    """Locate ``entity_text`` on full word tokens (exact first, then `_`-insensitive).

    Returns ``(status, (start, end) | None, used_underscore_normalization)`` where ``status`` is
    one of ``"ok"``, ``"duplicate"``, ``"overlap"``, or ``"unmatched"``.
    """
    n = len(tokens)
    ent_tokens = entity_text.strip().split()
    if not ent_tokens:
        return "unmatched", None, False

    k = len(ent_tokens)
    exact_matches = [
        (s, s + k)
        for s in _candidate_ranges(n, k, cursor)
        if list(tokens[s : s + k]) == ent_tokens
    ]
    for s, e in exact_matches:
        if not any(occupied[pos] for pos in range(s, e)):
            return "ok", (s, e), False
    for s, e in exact_matches:
        if (etype, s, e) in seen_spans:
            return "duplicate", None, False
    if exact_matches:
        return "overlap", None, False

    # Underscore-insensitive match on full word-token boundaries (never splitting a token)
    norm_target = " ".join(ent_tokens).replace("_", " ")
    norm_matches: list[tuple[int, int]] = []
    search_starts = _candidate_ranges(n, 1, cursor)
    for s in search_starts:
        joined = ""
        for e in range(s + 1, n + 1):
            piece = tokens[e - 1].replace("_", " ")
            joined = piece if not joined else f"{joined} {piece}"
            if joined == norm_target:
                norm_matches.append((s, e))
                break
            if len(joined) >= len(norm_target):
                break

    for s, e in norm_matches:
        if not any(occupied[pos] for pos in range(s, e)):
            return "ok", (s, e), True
    for s, e in norm_matches:
        if (etype, s, e) in seen_spans:
            return "duplicate", None, False
    if norm_matches:
        return "overlap", None, False

    return "unmatched", None, False


def parse_llm_entities(
    raw_text: str | None,
    tokens: Sequence[str],
    *,
    allowed_entity_types: Collection[str] = PHONER_ENTITY_TYPES,
) -> tuple[list[str], dict[str, Any]]:
    """Parse structured LLM entity JSON (text-span or legacy index-span) into word-level BIO tags."""
    n = len(tokens)
    labels = ["O"] * n
    audit: dict[str, Any] = {
        "empty_response": False,
        "invalid_json": False,
        "truncated_response": False,
        "missing_entities_field": False,
        "non_list_entities": False,
        "fallback_all_o": False,
        "unknown_types_dropped": 0,
        "invalid_indices_dropped": 0,
        "invalid_spans_dropped": 0,
        "unmatched_text_dropped": 0,
        "underscore_normalized_matches": 0,
        "duplicates_dropped": 0,
        "overlaps_dropped": 0,
        "text_mismatch_warnings": 0,
        "accepted_entities": 0,
    }

    if raw_text is None or not isinstance(raw_text, str) or not raw_text.strip():
        audit["empty_response"] = True
        audit["fallback_all_o"] = True
        return labels, audit

    parsed, truncated = _extract_json_object(raw_text)
    if parsed is None:
        audit["invalid_json"] = True
        audit["truncated_response"] = truncated
        audit["fallback_all_o"] = True
        return labels, audit

    if "entities" not in parsed:
        audit["missing_entities_field"] = True
        audit["fallback_all_o"] = True
        return labels, audit

    raw_entities = parsed["entities"]
    if not isinstance(raw_entities, list):
        audit["non_list_entities"] = True
        audit["fallback_all_o"] = True
        return labels, audit

    allowed = set(allowed_entity_types)
    seen_spans: set[tuple[str, int, int]] = set()
    occupied = [False] * n
    cursor = 0

    for item in raw_entities:
        if not isinstance(item, dict):
            audit["invalid_spans_dropped"] += 1
            continue

        etype = item.get("type")
        if not isinstance(etype, str) or etype not in allowed:
            audit["unknown_types_dropped"] += 1
            continue

        has_indices = "start" in item or "end" in item
        if has_indices:
            start = item.get("start")
            end = item.get("end")
            if not _is_int(start) or not _is_int(end):
                audit["invalid_indices_dropped"] += 1
                continue
            if start < 0 or end > n or start >= end:
                audit["invalid_spans_dropped"] += 1
                continue

            span_key = (etype, start, end)
            if span_key in seen_spans:
                audit["duplicates_dropped"] += 1
                continue
            seen_spans.add(span_key)

            if any(occupied[pos] for pos in range(start, end)):
                audit["overlaps_dropped"] += 1
                continue

            if isinstance(item.get("text"), str):
                expected_text = " ".join(tokens[start:end])
                if item["text"].strip() != expected_text:
                    audit["text_mismatch_warnings"] += 1
        else:
            ent_text = item.get("text")
            if not isinstance(ent_text, str) or not ent_text.strip():
                audit["invalid_spans_dropped"] += 1
                continue
            status, span, used_norm = _locate_text_span(
                tokens, occupied, seen_spans, etype, ent_text, cursor
            )
            if status == "duplicate":
                audit["duplicates_dropped"] += 1
                continue
            if status == "overlap":
                audit["overlaps_dropped"] += 1
                continue
            if status != "ok" or span is None:
                audit["unmatched_text_dropped"] += 1
                continue
            start, end = span
            seen_spans.add((etype, start, end))
            if used_norm:
                audit["underscore_normalized_matches"] += 1
            cursor = max(cursor, end)

        labels[start] = f"B-{etype}"
        for pos in range(start + 1, end):
            labels[pos] = f"I-{etype}"
        for pos in range(start, end):
            occupied[pos] = True
        audit["accepted_entities"] += 1

    return labels, audit
