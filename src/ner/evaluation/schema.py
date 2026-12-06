"""Shared evaluation contracts, label schemas, and artifact I/O adapters."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

PHONER_ENTITY_TYPES: tuple[str, ...] = (
    "AGE",
    "DATE",
    "GENDER",
    "JOB",
    "LOCATION",
    "NAME",
    "ORGANIZATION",
    "PATIENT_ID",
    "SYMPTOM_AND_DISEASE",
    "TRANSPORTATION",
)

# Exact 20 BIO/O labels observed in PhoNER_COVID19 word-level training split
# and recorded in handover/bilstm_crf/manifest.json (GENDER has no I-GENDER in train).
PHONER_MANIFEST_LABELS: tuple[str, ...] = (
    "B-AGE",
    "B-DATE",
    "B-GENDER",
    "B-JOB",
    "B-LOCATION",
    "B-NAME",
    "B-ORGANIZATION",
    "B-PATIENT_ID",
    "B-SYMPTOM_AND_DISEASE",
    "B-TRANSPORTATION",
    "I-AGE",
    "I-DATE",
    "I-JOB",
    "I-LOCATION",
    "I-NAME",
    "I-ORGANIZATION",
    "I-PATIENT_ID",
    "I-SYMPTOM_AND_DISEASE",
    "I-TRANSPORTATION",
    "O",
)

# Full theoretical BIO label set for the 10 PhoNER_COVID19 entity types (includes I-GENDER).
PHONER_ALL_BIO_LABELS: tuple[str, ...] = tuple(
    sorted(
        {f"B-{entity_type}" for entity_type in PHONER_ENTITY_TYPES}
        | {f"I-{entity_type}" for entity_type in PHONER_ENTITY_TYPES}
        | {"O"}
    )
)

EVALUATION_PROTOCOL: dict[str, str] = {
    "unit": "entity",
    "scheme": "IOB2",
    "mode": "strict",
    "match": "exact span and entity type",
    "overall_average": "micro",
}

REQUIRED_PREDICTION_FIELDS: frozenset[str] = frozenset(
    {"sentence_id", "tokens", "gold_labels", "pred_labels"}
)

PredictionAdapter = Callable[[dict[str, Any], int], dict[str, Any]]


def entity_types_from_labels(labels: Iterable[str]) -> list[str]:
    """Derive sorted entity types from a collection of BIO/O labels."""
    types = set()
    for label in labels:
        if label == "O":
            continue
        prefix, sep, entity_type = label.partition("-")
        if prefix in {"B", "I"} and sep == "-" and entity_type:
            types.add(entity_type)
    return sorted(types)


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a local file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_canonical_lf(path: str | Path) -> str:
    """Compute SHA-256 hex digest after normalizing CRLF/CR line endings to LF."""
    raw = Path(path).read_bytes()
    canonical = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(canonical).hexdigest()


def compute_sentence_ids_fingerprint(sentence_ids: Sequence[int]) -> str:
    """Compute a deterministic SHA-256 fingerprint over a sorted sentence ID sequence."""
    normalized = sorted(int(sid) for sid in sentence_ids)
    payload = json.dumps(normalized, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normalize_evaluation_protocol(protocol: Any) -> dict[str, str] | None:
    """Normalize supported evaluation_protocol representations to the canonical dict."""
    if protocol is None:
        return None
    if isinstance(protocol, str):
        if protocol == "entity_level_strict_iob2_micro_f1":
            return dict(EVALUATION_PROTOCOL)
        raise ValueError(f"Unsupported evaluation_protocol string: {protocol!r}")
    if isinstance(protocol, dict):
        return {str(k): str(v) for k, v in protocol.items()}
    raise ValueError(f"Unsupported evaluation_protocol type: {type(protocol).__name__}")


def load_official_split(path: str | Path) -> list[dict[str, Any]]:
    """Load an official PhoNER_COVID19 word-level JSONL split.

    Each line must be a JSON object with keys ``words`` and ``tags``.
    Returns rows with 0-based ``sentence_id``, ``tokens``, and ``gold_labels``.
    """
    split_path = Path(path)
    rows: list[dict[str, Any]] = []
    with split_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{split_path}:{line_number}: invalid JSON ({exc.msg})"
                ) from exc
            if not isinstance(payload, dict) or set(payload.keys()) != {"words", "tags"}:
                raise ValueError(
                    f"{split_path}:{line_number}: expected JSON object with exact keys 'words' and 'tags'"
                )
            words = payload["words"]
            tags = payload["tags"]
            if not isinstance(words, list) or not isinstance(tags, list):
                raise ValueError(
                    f"{split_path}:{line_number}: 'words' and 'tags' must be lists"
                )
            if not words or len(words) != len(tags):
                raise ValueError(
                    f"{split_path}:{line_number}: empty sentence or mismatched words/tags length"
                )
            if any(not isinstance(item, str) or not item for item in words + tags):
                raise ValueError(
                    f"{split_path}:{line_number}: every token and tag must be a non-empty string"
                )
            rows.append(
                {
                    "sentence_id": len(rows),
                    "tokens": list(words),
                    "gold_labels": list(tags),
                }
            )
    if not rows:
        raise ValueError(f"{split_path}: split file contains no sentences")
    return rows


def load_predictions_jsonl(
    path: str | Path,
    adapter: PredictionAdapter | None = None,
) -> list[dict[str, Any]]:
    """Load prediction records from a JSONL file.

    An optional ``adapter(raw_record, line_index)`` can transform alternative
    model schemas into the shared contract without modifying original artifacts.
    """
    pred_path = Path(path)
    rows: list[dict[str, Any]] = []
    with pred_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{pred_path}:{line_number}: invalid JSON ({exc.msg})"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"{pred_path}:{line_number}: prediction record must be a JSON object"
                )
            if adapter is not None:
                record = adapter(record, len(rows))
            rows.append(record)
    return rows


def load_json(path: str | Path) -> Any:
    """Read a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: str | Path, payload: Any) -> Path:
    """Write a UTF-8 JSON file with stable formatting."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target
