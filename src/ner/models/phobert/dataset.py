"""Strict PhoNER_COVID19 word-level JSONL loading, train-only schema, and preflight."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import alignment
from .io_utils import sha256_file, strict_json_loads

VINAI_PHONER_COMMIT_SHA = "9af190aa76adcfad0a2d14fab9bcab2b252c9c2e"

OFFICIAL_SPLIT_RAW_SHA256_LF: dict[str, str] = {
    "train": "0686f29542592435b536c350706e280b58440dd23634fc161bc1a0544702a44c",
    "dev": "64ce7daafe9576fb7a849126e1829c0fb714a29a2e4d6f2a572957996add8377",
    "test": "5a10741ca499c2232db702f326eae03224f62b72aeadc9437a9fa1683708a2df",
}

HISTORICAL_BASELINE_CRLF_SHA256_REF: dict[str, str] = {
    "train": "c514a3cf507b1d26a3ba56a45b1a76060e16336e41a8bdb7a367d1ce9823c5ab",
    "dev": "b757d422db5799dc41f9a878b6608620d74241b7211b004b21c361796e834408",
    "test": "1bef77aa30b5582aba4a43fb0e4d62d470d14b1804cb2ee94404b42c58a7b643",
}

Row = tuple[list[str], list[str]]


def _has_whitespace(value: str) -> bool:
    return any(ch.isspace() for ch in value)


def read_jsonl(path: str | Path) -> list[Row]:
    """Read a PhoNER_COVID19 word-level JSONL split strictly without skipping malformed lines.

    Each line must be valid UTF-8 and a strict JSON object with exact non-duplicate keys
    ``{"words", "tags"}`` where both values are non-empty ``list[str]`` of equal length,
    and no token/tag may be empty or contain any whitespace character. Underscores
    (``_``) are preserved verbatim.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Dataset split not found: {target}")

    rows: list[Row] = []
    with target.open("rb") as handle:
        for line_no, raw_bytes in enumerate(handle, 1):
            try:
                raw_line = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(
                    f"{target}:{line_no}: invalid UTF-8 encoding: {exc}"
                ) from exc
            if not raw_line.strip():
                raise ValueError(f"{target}:{line_no}: blank line is not allowed")
            record = strict_json_loads(raw_line, context=f"{target}:{line_no}")

            if not isinstance(record, dict) or set(record.keys()) != {"words", "tags"}:
                raise ValueError(
                    f"{target}:{line_no}: expected JSON object with exact keys 'words' and 'tags'"
                )
            words = record["words"]
            tags = record["tags"]
            if not isinstance(words, list) or not isinstance(tags, list):
                raise ValueError(
                    f"{target}:{line_no}: 'words' and 'tags' must both be lists"
                )
            if not words or len(words) != len(tags):
                raise ValueError(
                    f"{target}:{line_no}: empty or misaligned words ({len(words)}) vs tags ({len(tags)})"
                )

            for idx, (word, tag) in enumerate(zip(words, tags)):
                if not isinstance(word, str) or not word or _has_whitespace(word):
                    raise ValueError(
                        f"{target}:{line_no}: invalid token at word index {idx} "
                        "(must be non-empty str without whitespace)"
                    )
                if not isinstance(tag, str) or not tag or _has_whitespace(tag):
                    raise ValueError(
                        f"{target}:{line_no}: invalid tag at word index {idx} "
                        "(must be non-empty str without whitespace)"
                    )
            rows.append((words, tags))

    if not rows:
        raise ValueError(f"{target}: dataset split contains no sentences")
    return rows


def build_label_schema(train_rows: Sequence[Row]) -> tuple[list[str], dict[str, int]]:
    """Build the BIO label list and ``label_to_id`` mapping strictly from training rows."""
    if not train_rows:
        raise ValueError("train_rows must be non-empty to build label schema")

    labels = sorted({tag for _, tags in train_rows for tag in tags})
    if "O" not in labels:
        raise ValueError("Label schema built from train_rows must include 'O'")

    for tag in labels:
        if tag == "O":
            continue
        if not (tag.startswith("B-") or tag.startswith("I-")) or len(tag) <= 2:
            raise ValueError(f"Invalid BIO label in training schema: {tag!r}")
        entity_type = tag[2:]
        if _has_whitespace(entity_type):
            raise ValueError(f"Entity type must not contain whitespace: {tag!r}")

    label_to_id = {label: index for index, label in enumerate(labels)}
    return labels, label_to_id


def extract_entity_types(labels: Sequence[str]) -> list[str]:
    """Return sorted unique entity types present in a BIO label list."""
    types = sorted({tag[2:] for tag in labels if tag != "O" and tag.startswith(("B-", "I-"))})
    return types


def validate_split_labels(
    rows: Sequence[Row],
    label_to_id: Mapping[str, int],
    split_name: str,
) -> None:
    """Verify every tag in ``rows`` belongs to the train-fitted ``label_to_id`` schema."""
    unseen: set[str] = set()
    first_offender: tuple[int, int, str] | None = None
    for sent_idx, (_, tags) in enumerate(rows):
        for tok_idx, tag in enumerate(tags):
            if tag not in label_to_id:
                unseen.add(tag)
                if first_offender is None:
                    first_offender = (sent_idx, tok_idx, tag)
    if unseen and first_offender is not None:
        sent_idx, tok_idx, tag = first_offender
        raise ValueError(
            f"Split '{split_name}' contains labels absent from training schema: "
            f"{sorted(unseen)} (first seen at sentence {sent_idx}, token {tok_idx}: {tag!r})"
        )


def preflight_dataset_check(
    split_paths: Mapping[str, str | Path],
    tokenizer: Any,
    max_length: int = 256,
    *,
    doc_stride: int = 64,
    model_max_length: int = 256,
    num_special_tokens: int = 2,
    strict_labels: bool = True,
) -> dict[str, Any]:
    """Run non-parametric dataset preflight checks and return aggregate statistics only.

    Never returns raw source sentences or tokens (compliant with VinAI data terms).
    Uses the validated window budget ``max_content = max_length - num_special_tokens``.
    """
    if not isinstance(strict_labels, bool):
        raise ValueError(
            f"strict_labels must be a bool, got {type(strict_labels).__name__}: {strict_labels!r}"
        )
    if "train" not in split_paths:
        raise ValueError("split_paths must include 'train' to fit the label schema")

    max_content = alignment.validate_window_budget(
        max_length,
        doc_stride,
        model_max_length=model_max_length,
        num_special_tokens=num_special_tokens,
    )

    loaded: dict[str, list[Row]] = {}
    for split_name, split_path in split_paths.items():
        loaded[split_name] = read_jsonl(split_path)

    labels, label_to_id = build_label_schema(loaded["train"])
    unk_token_id = getattr(tokenizer, "unk_token_id", None)

    split_reports: dict[str, dict[str, Any]] = {}
    for split_name, rows in loaded.items():
        unseen_labels = sorted(
            {tag for _, tags in rows for tag in tags if tag not in label_to_id}
        )
        if strict_labels and split_name != "train" and unseen_labels:
            validate_split_labels(rows, label_to_id, split_name)

        sent_subword_lens: list[int] = []
        total_words = 0
        max_single_word_subwords = 0
        words_over_cap = 0
        empty_word_encodings = 0
        split_words_count = 0
        unk_words_count = 0
        id_equivalence_mismatches = 0
        unique_labels_in_split: set[str] = set()

        for words, tags in rows:
            unique_labels_in_split.update(tags)
            total_words += len(words)
            joined_word_ids: list[int] = []
            for word in words:
                piece_ids = tokenizer.encode(word, add_special_tokens=False)
                if not piece_ids:
                    empty_word_encodings += 1
                    piece_ids = [unk_token_id] if unk_token_id is not None else []
                piece_len = len(piece_ids)
                if piece_len > max_single_word_subwords:
                    max_single_word_subwords = piece_len
                if piece_len > max_content:
                    words_over_cap += 1
                if piece_len >= 2:
                    split_words_count += 1
                if unk_token_id is not None and unk_token_id in piece_ids:
                    unk_words_count += 1
                joined_word_ids.extend(piece_ids)

            full_sentence_ids = tokenizer.encode(" ".join(words), add_special_tokens=False)
            if joined_word_ids != full_sentence_ids:
                id_equivalence_mismatches += 1
            sent_subword_lens.append(len(joined_word_ids))

        arr = np.asarray(sent_subword_lens, dtype=np.int64)
        split_reports[split_name] = {
            "raw_sha256": sha256_file(split_paths[split_name]),
            "sentences": len(rows),
            "total_words": total_words,
            "unique_labels": len(unique_labels_in_split),
            "unseen_labels_vs_train": unseen_labels,
            "max_sent_subwords": int(arr.max()),
            "p99_sent_subwords": float(np.percentile(arr, 99)),
            "sentences_over_max_content": int((arr > max_content).sum()),
            "max_single_word_subwords": max_single_word_subwords,
            "words_over_max_content": words_over_cap,
            "empty_word_encodings": empty_word_encodings,
            "split_words_count": split_words_count,
            "split_words_pct": round(100.0 * split_words_count / total_words, 2),
            "unk_words_count": unk_words_count,
            "unk_words_pct": round(100.0 * unk_words_count / total_words, 4),
            "id_equivalence_mismatches": id_equivalence_mismatches,
        }

    return {
        "max_length": max_length,
        "doc_stride": doc_stride,
        "max_content": max_content,
        "train_label_count": len(labels),
        "entity_types": extract_entity_types(labels),
        "splits": split_reports,
    }
