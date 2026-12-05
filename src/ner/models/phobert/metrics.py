"""Strict IOB2 entity-level metrics, prediction validation, span error analysis, and OOV metrics.

Implements the Person 2 evaluation contract (REQUIREMENTS.md 2.3-2.4, ARCHITECTURE.md 4 & 5.4):
- Strict IOB2 span extraction and micro/per-type P/R/F1 matching ``seqeval==1.2.2``
  (``mode="strict", scheme=IOB2, zero_division=0``) within ``1e-12``, including invalid BIO inputs.
- Transparent invalid-BIO transition counting without silent auto-repair.
- Strict prediction JSONL row validation (non-bool unique IDs, optional reordering alignment,
  exact token/gold match vs official split, fail-fast on ``out_of_schema_labels``).
- Per-sentence 4-category span error analysis preventing cross-sentence collisions and
  guaranteeing ``sum(fn_by_category) == totals['fn']`` and ``sum(fp_by_category) == totals['fp']``.
- Train-only vocabulary OOV strict entity scoring with independent gold/pred filtering.
"""

from __future__ import annotations

from typing import Any, Collection, Iterable, Mapping, Sequence

_REQUIRED_PREDICTION_KEYS = frozenset({"sentence_id", "tokens", "gold_labels", "pred_labels"})


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}: {value!r}")
    return value


def _require_non_bool_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (not bool), got {type(value).__name__}: {value!r}")
    return value


def _has_whitespace(value: str) -> bool:
    return any(ch.isspace() for ch in value)


def _validate_bio_tag(tag: Any, *, context: str) -> str:
    if not isinstance(tag, str) or not tag or _has_whitespace(tag):
        raise ValueError(f"{context}: invalid BIO tag {tag!r} (must be non-empty str without whitespace)")
    if tag == "O":
        return tag
    if (tag.startswith("B-") or tag.startswith("I-")) and len(tag) > 2:
        return tag
    raise ValueError(f"{context}: malformed BIO tag {tag!r} (expected 'O', 'B-<TYPE>', or 'I-<TYPE>')")


def _validate_tag_sequence(tags: Any, *, context: str) -> list[str]:
    if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
        raise ValueError(f"{context}: expected sequence of BIO tags, got {type(tags).__name__}")
    validated: list[str] = []
    for idx, tag in enumerate(tags):
        validated.append(_validate_bio_tag(tag, context=f"{context}[{idx}]"))
    return validated


def _normalize_entity_types(entity_types: Iterable[str]) -> list[str]:
    if isinstance(entity_types, (str, bytes)) or not isinstance(entity_types, Iterable):
        raise ValueError(
            f"entity_types must be an iterable of strings, got {type(entity_types).__name__}"
        )
    if isinstance(entity_types, (set, frozenset)):
        raw_list = sorted(entity_types)
    else:
        raw_list = list(entity_types)

    normalized: list[str] = []
    seen: set[str] = set()
    for ent in raw_list:
        if not isinstance(ent, str) or not ent or _has_whitespace(ent):
            raise ValueError(f"Invalid entity type in entity_types: {ent!r}")
        if ent in seen:
            raise ValueError(f"Duplicate entity type in entity_types: {ent!r}")
        seen.add(ent)
        normalized.append(ent)
    return normalized


def _safe_prf(correct: int, predicted: int, gold: int) -> dict[str, Any]:
    precision = float(correct / predicted) if predicted > 0 else 0.0
    recall = float(correct / gold) if gold > 0 else 0.0
    f1 = float((2 * correct) / (predicted + gold)) if (predicted + gold) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "correct": int(correct),
        "predicted": int(predicted),
        "gold": int(gold),
    }


def _check_tag_types_in_entity_types(
    tags: Sequence[str],
    allowed_types: set[str],
    *,
    context: str,
) -> None:
    for idx, tag in enumerate(tags):
        if tag == "O":
            continue
        ent_type = tag[2:]
        if ent_type not in allowed_types:
            raise ValueError(
                f"{context}[{idx}]: entity type {ent_type!r} (from tag {tag!r}) "
                f"is not present in entity_types={sorted(allowed_types)}"
            )


def _extract_row_fields(
    row: Any,
    row_index: int,
    *,
    require_tokens: bool,
) -> tuple[int, list[str] | None, list[str], list[str]]:
    if not isinstance(row, Mapping):
        raise ValueError(f"row[{row_index}]: expected mapping, got {type(row).__name__}")

    if "sentence_id" in row:
        sid = _require_non_bool_int(f"row[{row_index}].sentence_id", row["sentence_id"])
        if sid < 0:
            raise ValueError(f"row[{row_index}]: sentence_id must be >= 0, got {sid}")
    else:
        sid = row_index

    if "gold_labels" not in row or "pred_labels" not in row:
        raise ValueError(f"sentence_id={sid}: row must contain 'gold_labels' and 'pred_labels'")

    gold = _validate_tag_sequence(row["gold_labels"], context=f"sentence_id={sid}.gold_labels")
    pred = _validate_tag_sequence(row["pred_labels"], context=f"sentence_id={sid}.pred_labels")
    if not gold or len(gold) != len(pred):
        raise ValueError(
            f"sentence_id={sid}: empty or misaligned gold_labels ({len(gold)}) vs pred_labels ({len(pred)})"
        )

    tokens_list: list[str] | None = None
    if require_tokens or "tokens" in row:
        if "tokens" not in row:
            raise ValueError(f"sentence_id={sid}: row missing required 'tokens' field")
        raw_tokens = row["tokens"]
        if isinstance(raw_tokens, (str, bytes)) or not isinstance(raw_tokens, Sequence):
            raise ValueError(
                f"sentence_id={sid}: 'tokens' must be a sequence of strings, got {type(raw_tokens).__name__}"
            )
        tokens_list = []
        for idx, tok in enumerate(raw_tokens):
            if not isinstance(tok, str) or not tok or _has_whitespace(tok):
                raise ValueError(
                    f"sentence_id={sid}.tokens[{idx}]: invalid token {tok!r} "
                    "(must be non-empty str without whitespace)"
                )
            tokens_list.append(tok)
        if len(tokens_list) != len(gold):
            raise ValueError(
                f"sentence_id={sid}: misaligned tokens ({len(tokens_list)}) vs gold_labels ({len(gold)})"
            )

    return sid, tokens_list, gold, pred


def extract_strict_iob2_entities(tags: Sequence[str]) -> list[tuple[str, int, int]]:
    """Extract strict IOB2 entities ``(entity_type, start, end)`` with exclusive ``end``.

    Matches ``seqeval==1.2.2`` with ``mode="strict", scheme=IOB2``:
    - An entity starts ONLY on ``B-<TYPE>`` and continues through contiguous ``I-<TYPE>``.
    - Orphaned ``I-<TYPE>`` (at sentence start, after ``O``, or after a different entity type)
      is NEVER promoted to ``B-<TYPE>`` and produces no span.
    """
    validated = _validate_tag_sequence(tags, context="tags")
    spans: list[tuple[str, int, int]] = []
    n = len(validated)
    i = 0
    while i < n:
        tag = validated[i]
        if tag.startswith("B-"):
            kind = tag[2:]
            j = i + 1
            while j < n and validated[j] == f"I-{kind}":
                j += 1
            spans.append((kind, i, j))
            i = j
        else:
            i += 1
    return spans


def count_invalid_bio_transitions(tag_seqs: Sequence[Sequence[str]]) -> dict[str, Any]:
    """Count invalid BIO transitions without altering input tag sequences.

    An invalid transition occurs on ``I-<TYPE>`` whenever the immediately preceding tag is
    not ``B-<TYPE>`` and not ``I-<TYPE>`` (i.e., sentence start ``^ -> I-X``, ``O -> I-X``,
    or type change ``B-X/I-X -> I-Y``). Subsequent contiguous ``I-<TYPE>`` tokens after an
    already-invalid ``I-<TYPE>`` do not double-count as fresh transitions.
    """
    if isinstance(tag_seqs, (str, bytes)) or not isinstance(tag_seqs, Sequence):
        raise ValueError(
            f"tag_seqs must be a sequence of tag sequences, got {type(tag_seqs).__name__}"
        )

    per_sentence: list[int] = []
    for sent_idx, seq in enumerate(tag_seqs):
        validated = _validate_tag_sequence(seq, context=f"tag_seqs[{sent_idx}]")
        errs = 0
        prev = "O"
        for tag in validated:
            if tag.startswith("I-"):
                kind = tag[2:]
                if prev != f"B-{kind}" and prev != f"I-{kind}":
                    errs += 1
            prev = tag
        per_sentence.append(errs)

    return {
        "invalid_bio_transitions": int(sum(per_sentence)),
        "sentences_with_invalid_bio": int(sum(1 for count in per_sentence if count > 0)),
        "total_sentences": len(per_sentence),
        "per_sentence_invalid_bio": per_sentence,
    }


def validate_predictions(
    rows: Sequence[Mapping[str, Any]],
    official_rows: Sequence[tuple[Sequence[str], Sequence[str]]],
    valid_labels: Collection[str],
    *,
    allow_reordered: bool = False,
) -> list[dict[str, Any]]:
    """Validate prediction rows strictly against the official split and train-fitted label schema.

    Returns a new list of validated rows aligned in canonical ``sentence_id`` order ``0..N-1``
    with original ``pred_labels`` preserved verbatim (in-schema invalid BIO transitions are
    NOT silently repaired).
    """
    _require_bool("allow_reordered", allow_reordered)
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or not rows:
        raise ValueError("rows must be a non-empty sequence of prediction objects")
    if (
        isinstance(official_rows, (str, bytes))
        or not isinstance(official_rows, Sequence)
        or not official_rows
    ):
        raise ValueError("official_rows must be a non-empty sequence of (tokens, gold_labels)")
    if (
        isinstance(valid_labels, (str, bytes))
        or not isinstance(valid_labels, Collection)
        or not valid_labels
    ):
        raise ValueError("valid_labels must be a non-empty collection of valid BIO label strings")

    valid_label_set = set(valid_labels)
    for label in valid_label_set:
        _validate_bio_tag(label, context="valid_labels")

    expected_count = len(official_rows)
    seen_ids: dict[int, int] = {}
    duplicate_ids: list[int] = []
    observed_order: list[int] = []
    rows_by_id: dict[int, Mapping[str, Any]] = {}

    for pos, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"row[{pos}]: expected JSON object mapping, got {type(row).__name__}")
        row_keys = set(row.keys())
        if row_keys != _REQUIRED_PREDICTION_KEYS:
            missing_keys = sorted(_REQUIRED_PREDICTION_KEYS - row_keys)
            extra_keys = sorted(row_keys - _REQUIRED_PREDICTION_KEYS)
            raise ValueError(
                f"row[{pos}]: invalid prediction keys (missing={missing_keys}, extra={extra_keys})"
            )

        sid = row["sentence_id"]
        if isinstance(sid, bool) or not isinstance(sid, int):
            raise ValueError(
                f"row[{pos}]: sentence_id must be an int (not bool), got {type(sid).__name__}: {sid!r}"
            )
        if sid < 0 or sid >= expected_count:
            raise ValueError(
                f"row[{pos}]: sentence_id={sid} out of valid official range [0, {expected_count - 1}]"
            )
        if sid in seen_ids:
            duplicate_ids.append(sid)
        else:
            seen_ids[sid] = pos
            rows_by_id[sid] = row
        observed_order.append(sid)

    missing_ids = [sid for sid in range(expected_count) if sid not in seen_ids]
    if duplicate_ids or missing_ids or len(rows) != expected_count:
        raise ValueError(
            f"sentence_id coverage violation: received={len(rows)}, expected={expected_count}, "
            f"duplicate_ids={sorted(set(duplicate_ids))}, missing_ids={missing_ids}"
        )

    if not allow_reordered and observed_order != list(range(expected_count)):
        first_mismatch = next(
            idx for idx, sid in enumerate(observed_order) if sid != idx
        )
        raise ValueError(
            f"Prediction rows are out of official order at position {first_mismatch}: "
            f"expected sentence_id={first_mismatch}, got sentence_id={observed_order[first_mismatch]} "
            "(pass allow_reordered=True only when alignment by sentence_id is explicitly intended)"
        )

    aligned_rows: list[dict[str, Any]] = []
    out_of_schema_labels: list[tuple[int, int, str, str]] = []

    for sid in range(expected_count):
        row = rows_by_id[sid]
        official_tokens_raw, official_gold_raw = official_rows[sid]
        official_tokens = list(official_tokens_raw)
        official_gold = list(official_gold_raw)

        for field_name in ("tokens", "gold_labels", "pred_labels"):
            field_val = row[field_name]
            if not isinstance(field_val, list):
                raise ValueError(
                    f"sentence_id={sid}: '{field_name}' must be list[str], got {type(field_val).__name__}"
                )
            for idx, item in enumerate(field_val):
                if not isinstance(item, str) or not item or _has_whitespace(item):
                    raise ValueError(
                        f"sentence_id={sid}: '{field_name}[{idx}]' must be a non-empty str "
                        f"without whitespace, got {item!r}"
                    )

        tokens = list(row["tokens"])
        gold_labels = list(row["gold_labels"])
        pred_labels = list(row["pred_labels"])

        if not tokens or not (
            len(tokens) == len(gold_labels) == len(pred_labels) == len(official_tokens) == len(official_gold)
        ):
            raise ValueError(
                f"sentence_id={sid}: length mismatch (tokens={len(tokens)}, "
                f"gold_labels={len(gold_labels)}, pred_labels={len(pred_labels)}, "
                f"official={len(official_tokens)})"
            )

        if tokens != official_tokens:
            raise ValueError(f"sentence_id={sid}: tokens do not match official split tokens")
        if gold_labels != official_gold:
            raise ValueError(f"sentence_id={sid}: gold_labels do not match official split gold_labels")

        for tok_idx, tag in enumerate(gold_labels):
            if tag not in valid_label_set:
                out_of_schema_labels.append((sid, tok_idx, "gold_labels", tag))
        for tok_idx, tag in enumerate(pred_labels):
            if tag not in valid_label_set:
                out_of_schema_labels.append((sid, tok_idx, "pred_labels", tag))

        aligned_rows.append(
            {
                "sentence_id": sid,
                "tokens": tokens,
                "gold_labels": gold_labels,
                "pred_labels": pred_labels,
            }
        )

    if out_of_schema_labels:
        first_sid, first_idx, first_field, first_tag = out_of_schema_labels[0]
        raise ValueError(
            f"out_of_schema_labels detected (count={len(out_of_schema_labels)}): "
            f"first at sentence_id={first_sid}, {first_field}[{first_idx}]={first_tag!r}"
        )

    return aligned_rows


def compute_strict_metrics(
    rows: Sequence[Mapping[str, Any]],
    entity_types: Iterable[str],
) -> dict[str, Any]:
    """Compute entity-level strict IOB2 micro & per-type P/R/F1 plus invalid-BIO summary."""
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or not rows:
        raise ValueError("rows must be a non-empty sequence of prediction rows")

    types_list = _normalize_entity_types(entity_types)
    allowed_types = set(types_list)

    per_type_counts: dict[str, list[int]] = {ent: [0, 0, 0] for ent in types_list}
    pred_seqs: list[list[str]] = []
    seen_sids: set[int] = set()

    for row_idx, row in enumerate(rows):
        sid, _, gold, pred = _extract_row_fields(row, row_idx, require_tokens=False)
        if sid in seen_sids:
            raise ValueError(f"Duplicate sentence_id={sid} in rows")
        seen_sids.add(sid)
        _check_tag_types_in_entity_types(gold, allowed_types, context=f"sentence_id={sid}.gold_labels")
        _check_tag_types_in_entity_types(pred, allowed_types, context=f"sentence_id={sid}.pred_labels")
        pred_seqs.append(pred)

        gold_spans = set(extract_strict_iob2_entities(gold))
        pred_spans = set(extract_strict_iob2_entities(pred))
        matched = gold_spans & pred_spans

        for kind, _, _ in matched:
            per_type_counts[kind][0] += 1
        for kind, _, _ in pred_spans:
            per_type_counts[kind][1] += 1
        for kind, _, _ in gold_spans:
            per_type_counts[kind][2] += 1

    per_type = {
        ent: _safe_prf(counts[0], counts[1], counts[2])
        for ent, counts in per_type_counts.items()
    }
    total_correct = sum(counts[0] for counts in per_type_counts.values())
    total_predicted = sum(counts[1] for counts in per_type_counts.values())
    total_gold = sum(counts[2] for counts in per_type_counts.values())
    micro = _safe_prf(total_correct, total_predicted, total_gold)

    pred_bio = count_invalid_bio_transitions(pred_seqs)
    return {
        "sentences": len(rows),
        "gold_support_field": "gold",
        "evaluation_protocol": "entity_level_strict_iob2_micro_f1",
        "micro": micro,
        "per_type": per_type,
        "invalid_bio_summary": {
            "invalid_bio_transitions": pred_bio["invalid_bio_transitions"],
            "sentences_with_invalid_bio": pred_bio["sentences_with_invalid_bio"],
            "total_sentences": pred_bio["total_sentences"],
        },
    }


MAX_ERROR_EXAMPLES = 20


def analyze_span_errors(
    rows: Sequence[Mapping[str, Any]],
    entity_types: Iterable[str],
    *,
    max_examples: int = MAX_ERROR_EXAMPLES,
) -> dict[str, Any]:
    """Classify per-sentence strict IOB2 span errors into 4 non-overlapping categories per side.

    - FN side (gold spans not exactly matched): ``boundary_error`` -> ``type_error`` -> ``missed``.
    - FP side (pred spans not exactly matched): ``boundary_error`` -> ``type_error`` -> ``spurious``.
    - Guarantees ``sum(fn_by_category.values()) == totals['fn']`` and
      ``sum(fp_by_category.values()) == totals['fp']``.
    - Caps returned token-bearing ``examples`` at ``MAX_ERROR_EXAMPLES`` (20) per
      ARCHITECTURE.md section 5.4 while preserving exact total error counts.
    """
    _require_non_bool_int("max_examples", max_examples)
    if max_examples < 0:
        raise ValueError(f"max_examples must be >= 0, got {max_examples}")
    effective_max_examples = min(max_examples, MAX_ERROR_EXAMPLES)
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or not rows:
        raise ValueError("rows must be a non-empty sequence of prediction rows")

    types_list = _normalize_entity_types(entity_types)
    allowed_types = set(types_list)

    tp = 0
    fp = 0
    fn = 0
    fn_by_category = {"boundary_error": 0, "type_error": 0, "missed": 0}
    fp_by_category = {"boundary_error": 0, "type_error": 0, "spurious": 0}
    false_negative_by_type = {ent: 0 for ent in types_list}
    false_positive_by_type = {ent: 0 for ent in types_list}
    examples: list[dict[str, Any]] = []
    pred_seqs: list[list[str]] = []
    seen_sids: set[int] = set()

    for row_idx, row in enumerate(rows):
        sid, tokens, gold, pred = _extract_row_fields(row, row_idx, require_tokens=False)
        if sid in seen_sids:
            raise ValueError(f"Duplicate sentence_id={sid} in rows")
        seen_sids.add(sid)
        _check_tag_types_in_entity_types(gold, allowed_types, context=f"sentence_id={sid}.gold_labels")
        _check_tag_types_in_entity_types(pred, allowed_types, context=f"sentence_id={sid}.pred_labels")
        pred_seqs.append(pred)

        actual = set(extract_strict_iob2_entities(gold))
        found = set(extract_strict_iob2_entities(pred))

        sent_tp = actual & found
        sent_fn = actual - found
        sent_fp = found - actual

        tp += len(sent_tp)
        fn += len(sent_fn)
        fp += len(sent_fp)

        fn_details: list[dict[str, Any]] = []
        for kind, s, e in sorted(sent_fn):
            false_negative_by_type[kind] += 1
            overlap_kinds = {ok for ok, l, r in found if s < r and l < e}
            if kind in overlap_kinds:
                category = "boundary_error"
            elif overlap_kinds:
                category = "type_error"
            else:
                category = "missed"
            fn_by_category[category] += 1
            fn_details.append({"type": kind, "start": s, "end": e, "category": category})

        fp_details: list[dict[str, Any]] = []
        for kind, s, e in sorted(sent_fp):
            false_positive_by_type[kind] += 1
            overlap_kinds = {ok for ok, l, r in actual if s < r and l < e}
            if kind in overlap_kinds:
                category = "boundary_error"
            elif overlap_kinds:
                category = "type_error"
            else:
                category = "spurious"
            fp_by_category[category] += 1
            fp_details.append({"type": kind, "start": s, "end": e, "category": category})

        if (sent_fn or sent_fp) and len(examples) < effective_max_examples:
            example: dict[str, Any] = {
                "sentence_id": sid,
                "gold_labels": list(gold),
                "pred_labels": list(pred),
                "false_negatives": fn_details,
                "false_positives": fp_details,
            }
            if tokens is not None:
                example["tokens"] = list(tokens)
            examples.append(example)

    pred_bio = count_invalid_bio_transitions(pred_seqs)
    return {
        "totals": {"tp": tp, "fp": fp, "fn": fn},
        "fn_by_category": fn_by_category,
        "fp_by_category": fp_by_category,
        "false_negative_by_type": false_negative_by_type,
        "false_positive_by_type": false_positive_by_type,
        "invalid_bio_summary": {
            "invalid_bio_transitions": pred_bio["invalid_bio_transitions"],
            "sentences_with_invalid_bio": pred_bio["sentences_with_invalid_bio"],
            "total_sentences": pred_bio["total_sentences"],
        },
        "examples": examples,
    }


def build_word_vocab(train_rows: Sequence[tuple[Sequence[str], Sequence[str]]]) -> frozenset[str]:
    """Build an immutable word-level vocabulary strictly from training rows in memory."""
    if isinstance(train_rows, (str, bytes)) or not isinstance(train_rows, Sequence) or not train_rows:
        raise ValueError("train_rows must be a non-empty sequence of (words, tags)")
    vocab: set[str] = set()
    for idx, row in enumerate(train_rows):
        if not isinstance(row, tuple) or len(row) != 2:
            raise ValueError(f"train_rows[{idx}]: expected (words, tags) tuple")
        words, _ = row
        if isinstance(words, (str, bytes)) or not isinstance(words, Sequence) or not words:
            raise ValueError(f"train_rows[{idx}]: words must be a non-empty sequence of str")
        for tok in words:
            if not isinstance(tok, str) or not tok or _has_whitespace(tok):
                raise ValueError(f"train_rows[{idx}]: invalid token {tok!r}")
            vocab.add(tok)
    return frozenset(vocab)


def compute_oov_strict_metrics(
    rows: Sequence[Mapping[str, Any]],
    train_word_vocab: Collection[str],
    entity_types: Iterable[str],
) -> dict[str, Any]:
    """Compute strict IOB2 entity metrics restricted to OOV spans relative to ``train_word_vocab``.

    A strict span ``(kind, start, end)`` is retained if and only if ``tokens[start:end]`` contains
    at least one token absent from ``train_word_vocab``. Gold and predicted spans are filtered
    independently per sentence before exact ``(kind, start, end)`` matching.
    """
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or not rows:
        raise ValueError("rows must be a non-empty sequence of prediction rows")
    if isinstance(train_word_vocab, (str, bytes)) or not isinstance(train_word_vocab, Collection):
        raise ValueError(
            f"train_word_vocab must be a collection of strings, got {type(train_word_vocab).__name__}"
        )

    vocab = frozenset(train_word_vocab)
    for word in vocab:
        if not isinstance(word, str) or not word:
            raise ValueError(f"Invalid entry in train_word_vocab: {word!r}")

    types_list = _normalize_entity_types(entity_types)
    allowed_types = set(types_list)

    per_type_counts: dict[str, list[int]] = {ent: [0, 0, 0] for ent in types_list}
    pred_seqs: list[list[str]] = []
    seen_sids: set[int] = set()

    for row_idx, row in enumerate(rows):
        sid, tokens, gold, pred = _extract_row_fields(row, row_idx, require_tokens=True)
        if sid in seen_sids:
            raise ValueError(f"Duplicate sentence_id={sid} in rows")
        seen_sids.add(sid)
        assert tokens is not None
        _check_tag_types_in_entity_types(gold, allowed_types, context=f"sentence_id={sid}.gold_labels")
        _check_tag_types_in_entity_types(pred, allowed_types, context=f"sentence_id={sid}.pred_labels")
        pred_seqs.append(pred)

        gold_oov = {
            (kind, s, e)
            for kind, s, e in extract_strict_iob2_entities(gold)
            if any(tok not in vocab for tok in tokens[s:e])
        }
        pred_oov = {
            (kind, s, e)
            for kind, s, e in extract_strict_iob2_entities(pred)
            if any(tok not in vocab for tok in tokens[s:e])
        }
        matched = gold_oov & pred_oov

        for kind, _, _ in matched:
            per_type_counts[kind][0] += 1
        for kind, _, _ in pred_oov:
            per_type_counts[kind][1] += 1
        for kind, _, _ in gold_oov:
            per_type_counts[kind][2] += 1

    per_type = {
        ent: _safe_prf(counts[0], counts[1], counts[2])
        for ent, counts in per_type_counts.items()
    }
    total_correct = sum(counts[0] for counts in per_type_counts.values())
    total_predicted = sum(counts[1] for counts in per_type_counts.values())
    total_gold = sum(counts[2] for counts in per_type_counts.values())
    micro = _safe_prf(total_correct, total_predicted, total_gold)

    pred_bio = count_invalid_bio_transitions(pred_seqs)
    return {
        "sentences": len(rows),
        "train_vocab_size": len(vocab),
        "gold_support_field": "gold",
        "evaluation_protocol": "oov_entity_level_strict_iob2_micro_f1",
        "micro": micro,
        "per_type": per_type,
        "invalid_bio_summary": {
            "invalid_bio_transitions": pred_bio["invalid_bio_transitions"],
            "sentences_with_invalid_bio": pred_bio["sentences_with_invalid_bio"],
            "total_sentences": pred_bio["total_sentences"],
        },
    }
