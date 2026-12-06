"""Strict IOB2 entity-level NER metrics and seqeval cross-verification."""

from __future__ import annotations

from collections import Counter
from typing import Any, Collection, Iterable, Sequence

from .schema import EVALUATION_PROTOCOL, PHONER_ENTITY_TYPES

EntitySpan = tuple[str, int, int]  # (entity_type, start_inclusive, end_exclusive)


def extract_iob2_strict_entities(tags: Sequence[str]) -> list[EntitySpan]:
    """Extract entity spans under strict IOB2 semantics matching seqeval(mode='strict', scheme=IOB2).

    Rules:
    - An entity ONLY starts on ``B-<TYPE>``.
    - ``I-<TYPE>`` continues the open entity ONLY if the open entity has the same ``<TYPE>``.
    - An orphan or type-mismatched ``I-<TYPE>`` closes any open entity and does NOT start
      a new entity (no silent BIO repair).
    """
    spans: list[EntitySpan] = []
    active_type: str | None = None
    start: int | None = None

    for idx, tag in enumerate(tags):
        if tag == "O":
            if active_type is not None and start is not None:
                spans.append((active_type, start, idx))
                active_type = None
                start = None
            continue

        prefix, sep, entity_type = tag.partition("-")
        if sep != "-" or prefix not in {"B", "I"} or not entity_type:
            if active_type is not None and start is not None:
                spans.append((active_type, start, idx))
                active_type = None
                start = None
            continue

        if prefix == "B":
            if active_type is not None and start is not None:
                spans.append((active_type, start, idx))
            active_type = entity_type
            start = idx
        else:  # prefix == "I"
            if active_type == entity_type:
                continue
            if active_type is not None and start is not None:
                spans.append((active_type, start, idx))
                active_type = None
                start = None

    if active_type is not None and start is not None:
        spans.append((active_type, start, len(tags)))

    return spans


def _precision_recall_f1(correct: int, predicted: int, gold: int) -> dict[str, Any]:
    precision = correct / predicted if predicted > 0 else 0.0
    recall = correct / gold if gold > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "correct": correct,
        "predicted": predicted,
        "gold": gold,
    }


def compute_metrics(
    aligned_rows: Sequence[dict[str, Any]],
    *,
    entity_types: Iterable[str] | None = None,
    include_token_accuracy: bool = False,
) -> dict[str, Any]:
    """Compute entity-level micro and per-type P/R/F1/support under strict IOB2."""
    tp: Counter[str] = Counter()
    predicted: Counter[str] = Counter()
    gold: Counter[str] = Counter()

    observed_types: set[str] = set()
    total_tokens = 0
    correct_tokens = 0

    for row in aligned_rows:
        gold_tags = row["gold_labels"]
        pred_tags = row["pred_labels"]
        gold_spans = set(extract_iob2_strict_entities(gold_tags))
        pred_spans = set(extract_iob2_strict_entities(pred_tags))

        for entity_type, _, _ in gold_spans & pred_spans:
            tp[entity_type] += 1
        for entity_type, _, _ in gold_spans:
            gold[entity_type] += 1
            observed_types.add(entity_type)
        for entity_type, _, _ in pred_spans:
            predicted[entity_type] += 1
            observed_types.add(entity_type)

        if include_token_accuracy:
            total_tokens += len(gold_tags)
            correct_tokens += sum(1 for g, p in zip(gold_tags, pred_tags) if g == p)

    if entity_types is None:
        ordered_types = sorted(set(PHONER_ENTITY_TYPES) | observed_types)
    else:
        ordered_types = sorted(set(entity_types) | observed_types)

    micro_correct = sum(tp[t] for t in ordered_types)
    micro_predicted = sum(predicted[t] for t in ordered_types)
    micro_gold = sum(gold[t] for t in ordered_types)

    result: dict[str, Any] = {
        "micro": _precision_recall_f1(micro_correct, micro_predicted, micro_gold),
        "per_type": {
            entity_type: _precision_recall_f1(
                tp[entity_type], predicted[entity_type], gold[entity_type]
            )
            for entity_type in ordered_types
        },
    }

    if include_token_accuracy:
        result["token_accuracy"] = (
            correct_tokens / total_tokens if total_tokens > 0 else 0.0
        )

    return result


def compute_oov_metrics(
    aligned_rows: Sequence[dict[str, Any]],
    train_word_vocab: Collection[str],
    *,
    entity_types: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Compute strict IOB2 metrics restricted to OOV entity spans relative to ``train_word_vocab``.

    An entity span ``(type, start, end)`` is OOV iff ``tokens[start:end]`` contains at least
    one word-level token absent from ``train_word_vocab``. Gold and predicted spans are filtered
    independently per sentence before exact span/type matching.
    """
    vocab = frozenset(train_word_vocab)
    tp: Counter[str] = Counter()
    predicted: Counter[str] = Counter()
    gold: Counter[str] = Counter()
    observed_types: set[str] = set()

    for row in aligned_rows:
        tokens = row["tokens"]
        is_oov = lambda span: any(tok not in vocab for tok in tokens[span[1]:span[2]])
        gold_oov = {s for s in extract_iob2_strict_entities(row["gold_labels"]) if is_oov(s)}
        pred_oov = {s for s in extract_iob2_strict_entities(row["pred_labels"]) if is_oov(s)}
        for entity_type, _, _ in gold_oov & pred_oov:
            tp[entity_type] += 1
        for entity_type, _, _ in gold_oov:
            gold[entity_type] += 1
            observed_types.add(entity_type)
        for entity_type, _, _ in pred_oov:
            predicted[entity_type] += 1
            observed_types.add(entity_type)

    ordered_types = (
        sorted(set(PHONER_ENTITY_TYPES) | observed_types)
        if entity_types is None
        else sorted(set(entity_types) | observed_types)
    )
    micro_correct = sum(tp[t] for t in ordered_types)
    micro_predicted = sum(predicted[t] for t in ordered_types)
    micro_gold = sum(gold[t] for t in ordered_types)

    return {
        "sentences": len(aligned_rows),
        "train_vocab_size": len(vocab),
        "gold_support_field": "gold",
        "micro": _precision_recall_f1(micro_correct, micro_predicted, micro_gold),
        "per_type": {
            t: _precision_recall_f1(tp[t], predicted[t], gold[t])
            for t in ordered_types
        },
    }


def verify_with_seqeval(
    aligned_rows: Sequence[dict[str, Any]],
    computed_metrics: dict[str, Any],
    *,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Cross-check computed strict IOB2 metrics against seqeval==1.2.2.

    Raises AssertionError if micro or per-type P/R/F1/support diverge beyond tolerance.
    """
    from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
    from seqeval.scheme import IOB2

    gold_seqs = [list(row["gold_labels"]) for row in aligned_rows]
    pred_seqs = [list(row["pred_labels"]) for row in aligned_rows]

    seq_precision = float(
        precision_score(gold_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
    )
    seq_recall = float(
        recall_score(gold_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
    )
    seq_f1 = float(
        f1_score(gold_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
    )

    micro = computed_metrics["micro"]
    diffs = {
        "precision": abs(micro["precision"] - seq_precision),
        "recall": abs(micro["recall"] - seq_recall),
        "f1": abs(micro["f1"] - seq_f1),
    }

    if any(diff > tolerance for diff in diffs.values()):
        raise AssertionError(
            f"seqeval micro mismatch: computed={micro}, "
            f"seqeval={{'precision': {seq_precision}, 'recall': {seq_recall}, 'f1': {seq_f1}}}"
        )

    report = classification_report(
        gold_seqs,
        pred_seqs,
        mode="strict",
        scheme=IOB2,
        output_dict=True,
        zero_division=0,
    )

    per_type_max_diff = 0.0
    for entity_type, stats in computed_metrics["per_type"].items():
        if entity_type not in report:
            # seqeval omits entity types that have 0 gold AND 0 predicted spans.
            if stats["gold"] != 0 or stats["predicted"] != 0:
                raise AssertionError(
                    f"seqeval missing non-empty entity type {entity_type!r}: {stats}"
                )
            continue

        seq_entry = report[entity_type]
        if int(seq_entry["support"]) != stats["gold"]:
            raise AssertionError(
                f"seqeval support mismatch for {entity_type!r}: "
                f"computed={stats['gold']}, seqeval={seq_entry['support']}"
            )
        for metric_key, seq_key in (
            ("precision", "precision"),
            ("recall", "recall"),
            ("f1", "f1-score"),
        ):
            diff = abs(stats[metric_key] - float(seq_entry[seq_key]))
            per_type_max_diff = max(per_type_max_diff, diff)
            if diff > tolerance:
                raise AssertionError(
                    f"seqeval per-type mismatch for {entity_type!r}.{metric_key}: "
                    f"computed={stats[metric_key]}, seqeval={seq_entry[seq_key]}"
                )

    return {
        "verified": True,
        "tolerance": tolerance,
        "micro_max_diff": max(diffs.values()),
        "per_type_max_diff": per_type_max_diff,
        "seqeval_micro": {
            "precision": seq_precision,
            "recall": seq_recall,
            "f1": seq_f1,
        },
    }


def build_metrics_artifact(
    *,
    model_id: str,
    config_id: str,
    split: str,
    sentences: int,
    metrics_result: dict[str, Any],
    dataset: str = "PhoNER_COVID19",
    dataset_level: str = "word",
    seed: int | None = None,
    predictions_path: str | None = None,
    dataset_sha256_lf: str | None = None,
    sentence_ids_fingerprint: str | None = None,
    validation_summary: dict[str, Any] | None = None,
    seqeval_verification: dict[str, Any] | None = None,
    subset_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a metrics JSON object conforming to the shared repository contract."""
    artifact: dict[str, Any] = {
        "model_id": model_id,
        "config_id": config_id,
        "dataset": dataset,
        "dataset_level": dataset_level,
        "split": split,
        "evaluation_protocol": dict(EVALUATION_PROTOCOL),
        "gold_support_field": "gold",
        "sentences": sentences,
        "micro": metrics_result["micro"],
        "per_type": metrics_result["per_type"],
    }
    if seed is not None:
        artifact["seed"] = seed
    if predictions_path is not None:
        artifact["predictions_path"] = predictions_path
    if dataset_sha256_lf is not None:
        artifact["dataset_sha256_lf"] = dataset_sha256_lf
    if sentence_ids_fingerprint is not None:
        artifact["sentence_ids_fingerprint"] = sentence_ids_fingerprint
    if "token_accuracy" in metrics_result:
        artifact["token_accuracy"] = metrics_result["token_accuracy"]
    if validation_summary is not None:
        artifact["validation_summary"] = validation_summary
    if seqeval_verification is not None:
        artifact["seqeval_verification"] = seqeval_verification
    if subset_info is not None:
        artifact["subset_info"] = subset_info
    return artifact
