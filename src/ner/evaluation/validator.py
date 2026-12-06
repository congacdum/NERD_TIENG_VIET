"""Validation and official-split alignment for NER prediction artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .schema import PHONER_MANIFEST_LABELS, REQUIRED_PREDICTION_FIELDS

VALID_POLICIES = frozenset({"raise", "fill_o"})


@dataclass(frozen=True)
class BIOViolation:
    """Represents a single IOB2 formatting or transition violation."""

    token_index: int
    tag: str
    prev_tag: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_index": self.token_index,
            "tag": self.tag,
            "prev_tag": self.prev_tag,
            "reason": self.reason,
        }


@dataclass
class ValidationReport:
    """Audit report produced when validating and aligning model predictions."""

    total_official_sentences: int
    target_sentences: int
    total_prediction_rows: int
    evaluated_sentences: int = 0
    out_of_order_rows: int = 0
    subset_mode: bool = False
    missing_policy: str = "raise"
    invalid_prediction_policy: str = "raise"
    duplicate_sentence_ids: list[int] = field(default_factory=list)
    unknown_sentence_ids: list[int] = field(default_factory=list)
    missing_sentence_ids: list[int] = field(default_factory=list)
    schema_errors: list[dict[str, Any]] = field(default_factory=list)
    token_mismatches: list[int] = field(default_factory=list)
    gold_label_mismatches: list[int] = field(default_factory=list)
    length_mismatches: list[dict[str, Any]] = field(default_factory=list)
    unknown_pred_labels: list[dict[str, Any]] = field(default_factory=list)
    bio_violation_sentences: int = 0
    bio_violation_count: int = 0
    orphan_token_count: int = 0
    invalid_transition_count: int = 0
    bio_violations_by_sentence: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    policy_actions: list[dict[str, Any]] = field(default_factory=list)

    @property
    def has_blocking_errors(self) -> bool:
        return bool(
            self.duplicate_sentence_ids
            or self.unknown_sentence_ids
            or self.missing_sentence_ids
            or self.schema_errors
            or self.token_mismatches
            or self.gold_label_mismatches
            or self.length_mismatches
            or self.unknown_pred_labels
        )

    def to_summary_dict(self) -> dict[str, Any]:
        """Return metadata-safe summary (no raw tokens or benchmark text)."""
        return {
            "total_official_sentences": self.total_official_sentences,
            "target_sentences": self.target_sentences,
            "total_prediction_rows": self.total_prediction_rows,
            "evaluated_sentences": self.evaluated_sentences,
            "out_of_order_rows": self.out_of_order_rows,
            "subset_mode": self.subset_mode,
            "missing_policy": self.missing_policy,
            "invalid_prediction_policy": self.invalid_prediction_policy,
            "duplicate_sentence_id_count": len(self.duplicate_sentence_ids),
            "unknown_sentence_id_count": len(self.unknown_sentence_ids),
            "missing_sentence_id_count": len(self.missing_sentence_ids),
            "schema_error_count": len(self.schema_errors),
            "token_mismatch_count": len(self.token_mismatches),
            "gold_label_mismatch_count": len(self.gold_label_mismatches),
            "length_mismatch_count": len(self.length_mismatches),
            "unknown_pred_label_count": len(self.unknown_pred_labels),
            "bio_violation_sentences": self.bio_violation_sentences,
            "bio_violation_count": self.bio_violation_count,
            "orphan_token_count": self.orphan_token_count,
            "invalid_transition_count": self.invalid_transition_count,
            "policy_action_count": len(self.policy_actions),
            "policy_actions": list(self.policy_actions),
        }


class PredictionValidationError(ValueError):
    """Raised when predictions violate the shared evaluation contract."""

    def __init__(self, message: str, report: ValidationReport) -> None:
        super().__init__(message)
        self.report = report


def find_bio_violations(tags: Sequence[str]) -> list[BIOViolation]:
    """Inspect a tag sequence for IOB2 syntax or transition violations.

    Never mutates or repairs tags. Under IOB2:
    - Each tag must be ``O``, ``B-<TYPE>``, or ``I-<TYPE>``.
    - ``I-<TYPE>`` may only follow ``B-<TYPE>`` or ``I-<TYPE>`` of the same type.
    """
    violations: list[BIOViolation] = []
    active_type: str | None = None
    prev_tag: str | None = None

    for idx, tag in enumerate(tags):
        if not isinstance(tag, str) or not tag:
            violations.append(BIOViolation(idx, str(tag), prev_tag, "non_string_or_empty_tag"))
            active_type = None
            prev_tag = str(tag)
            continue

        if tag == "O":
            active_type = None
            prev_tag = tag
            continue

        prefix, sep, entity_type = tag.partition("-")
        if sep != "-" or prefix not in {"B", "I"} or not entity_type:
            violations.append(BIOViolation(idx, tag, prev_tag, "invalid_bio_format"))
            active_type = None
            prev_tag = tag
            continue

        if prefix == "B":
            active_type = entity_type
        elif active_type is None:
            violations.append(BIOViolation(idx, tag, prev_tag, "orphan_inside_tag"))
            active_type = None
        elif active_type != entity_type:
            violations.append(BIOViolation(idx, tag, prev_tag, "type_mismatch_inside_tag"))
            active_type = None

        prev_tag = tag

    return violations


def count_invalid_bio_transitions(tags: Sequence[str]) -> int:
    """Count IOB2 transition breaks (matches PhoBERT invalid_bio_transitions).

    Unlike ``find_bio_violations`` (which counts every invalid/orphan token), a contiguous run
    of ``I-<TYPE>`` after an invalid entry (e.g. ``O I-LOCATION I-LOCATION``) counts as 1
    invalid transition start rather than 2 orphan tokens.
    """
    errs = 0
    prev = "O"
    for tag in tags:
        if isinstance(tag, str) and tag.startswith("I-"):
            kind = tag[2:]
            if prev != f"B-{kind}" and prev != f"I-{kind}":
                errs += 1
        prev = tag if isinstance(tag, str) else "O"
    return errs


def _is_valid_string_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) and bool(item) for item in value)


def _is_valid_sentence_id(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def align_and_validate(
    official_rows: Sequence[dict[str, Any]],
    pred_rows: Sequence[dict[str, Any]],
    *,
    allowed_labels: Iterable[str] | None = PHONER_MANIFEST_LABELS,
    subset_ids: Sequence[int] | None = None,
    missing_policy: str = "raise",
    invalid_prediction_policy: str = "raise",
    strict_bio: bool = False,
) -> tuple[list[dict[str, Any]], ValidationReport]:
    """Align prediction rows with an official split and validate every contract rule.

    Contract guarantees:
    1. Aligns predictions by 0-based ``sentence_id`` (even when shuffled) and outputs
       rows in canonical official order (or canonical sorted ``subset_ids`` order).
    2. Verifies ``tokens`` and ``gold_labels`` match the official split exactly.
       Mismatches are always fatal because they indicate dataset/alignment corruption.
    3. Checks ``pred_labels`` length and label membership against ``allowed_labels``.
    4. Detects and reports every IOB2 transition violation without silently repairing it.
       If ``strict_bio=True``, any IOB2 violation raises ``PredictionValidationError``.
    5. Missing or invalid ``pred_labels`` follow explicit policies:
       - ``"raise"`` (default): stop evaluation and report all issues.
       - ``"fill_o"``: substitute ``["O"] * len(tokens)`` and record every affected
         ``sentence_id`` in ``report.policy_actions`` for transparent disclosure.
    """
    if missing_policy not in VALID_POLICIES:
        raise ValueError(f"Unsupported missing_policy={missing_policy!r}; expected one of {sorted(VALID_POLICIES)}")
    if invalid_prediction_policy not in VALID_POLICIES:
        raise ValueError(
            f"Unsupported invalid_prediction_policy={invalid_prediction_policy!r}; "
            f"expected one of {sorted(VALID_POLICIES)}"
        )

    official_by_id: dict[int, dict[str, Any]] = {}
    for idx, row in enumerate(official_rows):
        sid = row.get("sentence_id", idx)
        if not _is_valid_sentence_id(sid):
            raise ValueError(f"Official row {idx} has invalid sentence_id={sid!r}")
        if sid in official_by_id:
            raise ValueError(f"Duplicate sentence_id={sid} in official split")
        official_by_id[sid] = {
            "sentence_id": sid,
            "tokens": list(row["tokens"]),
            "gold_labels": list(row["gold_labels"]),
        }

    if subset_ids is not None:
        if len(set(subset_ids)) != len(subset_ids):
            raise ValueError("subset_ids must not contain duplicates")
        unknown_subset = [sid for sid in subset_ids if sid not in official_by_id]
        if unknown_subset:
            raise ValueError(f"subset_ids contains IDs absent from official split: {unknown_subset[:10]}")
        target_ids = sorted(subset_ids)
        subset_mode = True
    else:
        target_ids = sorted(official_by_id.keys())
        subset_mode = False

    target_id_set = set(target_ids)
    allowed_set = set(allowed_labels) if allowed_labels is not None else None

    report = ValidationReport(
        total_official_sentences=len(official_by_id),
        target_sentences=len(target_ids),
        total_prediction_rows=len(pred_rows),
        subset_mode=subset_mode,
        missing_policy=missing_policy,
        invalid_prediction_policy=invalid_prediction_policy,
    )

    indexed_preds: dict[int, dict[str, Any]] = {}
    observed_order: list[int] = []

    for row_index, record in enumerate(pred_rows):
        if not isinstance(record, dict):
            report.schema_errors.append({"row_index": row_index, "reason": "record_not_dict"})
            continue

        missing_keys = sorted(REQUIRED_PREDICTION_FIELDS - set(record.keys()))
        if missing_keys:
            report.schema_errors.append(
                {"row_index": row_index, "sentence_id": record.get("sentence_id"), "missing_keys": missing_keys}
            )
            continue

        sid = record["sentence_id"]
        if not _is_valid_sentence_id(sid):
            report.schema_errors.append(
                {"row_index": row_index, "sentence_id": sid, "reason": "invalid_sentence_id"}
            )
            continue

        if sid not in target_id_set:
            report.unknown_sentence_ids.append(sid)
            continue

        if sid in indexed_preds:
            report.duplicate_sentence_ids.append(sid)
            continue

        indexed_preds[sid] = record
        observed_order.append(sid)

    # Check if valid prediction rows arrived out of canonical target order.
    expected_prefix = [sid for sid in target_ids if sid in indexed_preds]
    report.out_of_order_rows = sum(
        1 for actual, expected in zip(observed_order, expected_prefix) if actual != expected
    )

    aligned_rows: list[dict[str, Any]] = []
    fatal_reasons: list[str] = []

    if report.schema_errors:
        fatal_reasons.append(f"{len(report.schema_errors)} schema error(s)")
    if report.duplicate_sentence_ids:
        fatal_reasons.append(f"{len(report.duplicate_sentence_ids)} duplicate sentence_id(s)")
    if report.unknown_sentence_ids:
        fatal_reasons.append(f"{len(report.unknown_sentence_ids)} unknown/out-of-scope sentence_id(s)")

    for sid in target_ids:
        official = official_by_id[sid]
        tokens = official["tokens"]
        gold_labels = official["gold_labels"]

        if sid not in indexed_preds:
            report.missing_sentence_ids.append(sid)
            if missing_policy == "fill_o":
                fallback_preds = ["O"] * len(tokens)
                report.policy_actions.append(
                    {"sentence_id": sid, "reason": "missing_prediction", "action": "fill_o"}
                )
                aligned_rows.append(
                    {
                        "sentence_id": sid,
                        "tokens": list(tokens),
                        "gold_labels": list(gold_labels),
                        "pred_labels": fallback_preds,
                    }
                )
            continue

        record = indexed_preds[sid]
        rec_tokens = record["tokens"]
        rec_gold = record["gold_labels"]
        rec_pred = record["pred_labels"]

        if not _is_valid_string_list(rec_tokens) or rec_tokens != tokens:
            report.token_mismatches.append(sid)
            continue

        if not _is_valid_string_list(rec_gold) or rec_gold != gold_labels:
            report.gold_label_mismatches.append(sid)
            continue

        pred_invalid_reason: str | None = None
        if not _is_valid_string_list(rec_pred) or len(rec_pred) != len(tokens):
            actual_len = len(rec_pred) if isinstance(rec_pred, list) else None
            report.length_mismatches.append(
                {"sentence_id": sid, "expected_len": len(tokens), "actual_len": actual_len}
            )
            pred_invalid_reason = "pred_length_or_type_mismatch"
        elif allowed_set is not None:
            unknown_labels = sorted({label for label in rec_pred if label not in allowed_set})
            if unknown_labels:
                report.unknown_pred_labels.append(
                    {"sentence_id": sid, "unknown_labels": unknown_labels}
                )
                pred_invalid_reason = "unknown_pred_labels"

        if pred_invalid_reason is not None:
            if invalid_prediction_policy == "fill_o":
                report.policy_actions.append(
                    {"sentence_id": sid, "reason": pred_invalid_reason, "action": "fill_o"}
                )
                aligned_rows.append(
                    {
                        "sentence_id": sid,
                        "tokens": list(tokens),
                        "gold_labels": list(gold_labels),
                        "pred_labels": ["O"] * len(tokens),
                    }
                )
            continue

        violations = find_bio_violations(rec_pred)
        transitions = count_invalid_bio_transitions(rec_pred)
        if violations or transitions:
            report.bio_violation_sentences += 1
            report.bio_violation_count += len(violations)
            report.orphan_token_count += sum(
                1 for v in violations if v.reason in {"orphan_inside_tag", "type_mismatch_inside_tag"}
            )
            report.invalid_transition_count += transitions
            if violations:
                report.bio_violations_by_sentence[sid] = [v.to_dict() for v in violations]

        aligned_rows.append(
            {
                "sentence_id": sid,
                "tokens": list(tokens),
                "gold_labels": list(gold_labels),
                "pred_labels": list(rec_pred),
            }
        )

    if report.token_mismatches:
        fatal_reasons.append(f"{len(report.token_mismatches)} token mismatch(es)")
    if report.gold_label_mismatches:
        fatal_reasons.append(f"{len(report.gold_label_mismatches)} gold_labels mismatch(es)")
    if report.missing_sentence_ids and missing_policy == "raise":
        fatal_reasons.append(f"{len(report.missing_sentence_ids)} missing sentence_id(s)")
    if report.length_mismatches and invalid_prediction_policy == "raise":
        fatal_reasons.append(f"{len(report.length_mismatches)} pred_labels length/type mismatch(es)")
    if report.unknown_pred_labels and invalid_prediction_policy == "raise":
        fatal_reasons.append(f"{len(report.unknown_pred_labels)} sentence(s) with unknown pred_labels")
    if strict_bio and report.bio_violation_count > 0:
        fatal_reasons.append(
            f"{report.bio_violation_count} IOB2 violation(s) across {report.bio_violation_sentences} sentence(s)"
        )

    report.evaluated_sentences = len(aligned_rows)

    if fatal_reasons:
        raise PredictionValidationError(
            "Prediction validation failed: " + "; ".join(fatal_reasons),
            report=report,
        )

    return aligned_rows, report
