"""Multi-model benchmark comparison, subset fairness, and NER error analysis."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping, Sequence

from .metrics import EntitySpan, extract_iob2_strict_entities
from .schema import (
    PHONER_ENTITY_TYPES,
    compute_sentence_ids_fingerprint,
    normalize_evaluation_protocol,
)

ERROR_CATEGORIES: tuple[str, ...] = (
    "type_error",
    "boundary_error",
    "boundary_and_type_error",
    "false_negative",
    "false_positive",
)


def select_subset(
    official_rows: Sequence[dict[str, Any]],
    size: int,
    *,
    seed: int = 42,
    strategy: str = "stratified",
) -> dict[str, Any]:
    """Deterministically select a subset of official sentence IDs with full provenance.

    Strategies:
    - ``"random"``: uniform random sample without replacement using ``seed``.
    - ``"first_n"``: first ``size`` sentences in canonical official order.
    - ``"stratified"``: groups each sentence by its rarest gold entity type (or
      ``"NO_ENTITY"``) and samples proportionally while preserving rare classes.
    """
    total = len(official_rows)
    if size <= 0 or size > total:
        raise ValueError(f"Subset size must be in [1, {total}], got {size}")

    rows_by_id = {
        row.get("sentence_id", idx): row for idx, row in enumerate(official_rows)
    }
    all_ids = sorted(rows_by_id.keys())

    if strategy == "first_n":
        selected_ids = all_ids[:size]
    elif strategy == "random":
        rng = random.Random(seed)
        selected_ids = sorted(rng.sample(all_ids, size))
    elif strategy == "stratified":
        rng = random.Random(seed)
        entity_freq: Counter[str] = Counter()
        sentence_types: dict[int, set[str]] = {}
        for sid in all_ids:
            spans = extract_iob2_strict_entities(rows_by_id[sid]["gold_labels"])
            types = {entity_type for entity_type, _, _ in spans}
            sentence_types[sid] = types
            for entity_type in types:
                entity_freq[entity_type] += 1

        strata: dict[str, list[int]] = defaultdict(list)
        for sid in all_ids:
            types = sentence_types[sid]
            if not types:
                strata["NO_ENTITY"].append(sid)
            else:
                rarest = min(types, key=lambda t: (entity_freq[t], t))
                strata[rarest].append(sid)

        # Allocate quotas proportionally via largest-remainder method, giving every
        # non-empty stratum at least 1 sample whenever size >= len(strata).
        quotas: dict[str, int] = {}
        remainders: list[tuple[float, str]] = []
        base_min = 1 if size >= len(strata) else 0
        allocated = 0

        for key in sorted(strata.keys()):
            exact = (len(strata[key]) / total) * size
            count = min(len(strata[key]), max(base_min, math.floor(exact)))
            quotas[key] = count
            allocated += count
            remainders.append((exact - count, key))

        # Adjust quotas so sum(quotas.values()) == size exactly.
        if allocated < size:
            for _, key in sorted(remainders, key=lambda item: (-item[0], item[1])):
                if allocated == size:
                    break
                if quotas[key] < len(strata[key]):
                    quotas[key] += 1
                    allocated += 1
        elif allocated > size:
            for _, key in sorted(remainders, key=lambda item: (item[0], item[1])):
                if allocated == size:
                    break
                if quotas[key] > 1:
                    quotas[key] -= 1
                    allocated -= 1
            for key in sorted(strata.keys(), key=lambda k: (-quotas[k], k)):
                if allocated == size:
                    break
                if quotas[key] > 0:
                    quotas[key] -= 1
                    allocated -= 1

        chosen: list[int] = []
        for key in sorted(strata.keys()):
            pool = list(strata[key])
            rng.shuffle(pool)
            chosen.extend(pool[: quotas[key]])
        selected_ids = sorted(chosen)
    else:
        raise ValueError(
            f"Unsupported strategy={strategy!r}; expected 'stratified', 'random', or 'first_n'"
        )

    return {
        "strategy": strategy,
        "seed": seed if strategy != "first_n" else None,
        "size": len(selected_ids),
        "total_official_sentences": total,
        "sentence_ids_fingerprint": compute_sentence_ids_fingerprint(selected_ids),
        "sentence_ids": selected_ids,
    }


def filter_rows_by_ids(
    rows: Sequence[dict[str, Any]],
    subset_ids: Sequence[int],
) -> list[dict[str, Any]]:
    """Filter aligned rows to the exact target ``subset_ids`` in canonical order."""
    by_id = {row["sentence_id"]: row for row in rows}
    target_ids = sorted(subset_ids)
    missing = [sid for sid in target_ids if sid not in by_id]
    if missing:
        raise ValueError(
            f"Cannot filter to subset: missing {len(missing)} sentence_id(s), e.g. {missing[:10]}"
        )
    return [by_id[sid] for sid in target_ids]


def _overlap_length(span_a: EntitySpan, span_b: EntitySpan) -> int:
    start = max(span_a[1], span_b[1])
    end = min(span_a[2], span_b[2])
    return max(0, end - start)


def categorize_sentence_errors(
    gold_labels: Sequence[str],
    pred_labels: Sequence[str],
) -> dict[str, Any]:
    """Classify entity predictions in one sentence into mutually exclusive error buckets.

    Matching precedence:
    1. Exact match (same type, start, end) -> ``exact_matches``.
    2. Exact span, wrong type -> ``type_errors``.
    3. Overlapping span (greedy max token overlap):
       - same type -> ``boundary_errors``.
       - different type -> ``boundary_and_type_errors``.
    4. Remaining gold spans -> ``false_negatives``.
    5. Remaining pred spans -> ``false_positives``.
    """
    gold_set = set(extract_iob2_strict_entities(gold_labels))
    pred_set = set(extract_iob2_strict_entities(pred_labels))

    exact_matches = sorted(gold_set & pred_set)
    rem_gold = set(gold_set - pred_set)
    rem_pred = set(pred_set - gold_set)

    type_errors: list[dict[str, Any]] = []
    pred_by_span: dict[tuple[int, int], list[EntitySpan]] = defaultdict(list)
    for pspan in sorted(rem_pred):
        pred_by_span[(pspan[1], pspan[2])].append(pspan)

    for gspan in sorted(rem_gold):
        same_span_preds = pred_by_span.get((gspan[1], gspan[2]), [])
        if same_span_preds:
            pspan = same_span_preds.pop(0)
            rem_gold.remove(gspan)
            rem_pred.remove(pspan)
            type_errors.append({"gold": gspan, "pred": pspan})

    # Greedy 1-to-1 matching among remaining overlapping spans.
    candidates: list[tuple[int, int, int, EntitySpan, EntitySpan]] = []
    for gspan in rem_gold:
        for pspan in rem_pred:
            ov = _overlap_length(gspan, pspan)
            if ov > 0:
                same_type_priority = 1 if gspan[0] == pspan[0] else 0
                len_diff = abs((gspan[2] - gspan[1]) - (pspan[2] - pspan[1]))
                candidates.append((same_type_priority, ov, -len_diff, gspan, pspan))

    candidates.sort(
        key=lambda item: (-item[0], -item[1], -item[2], item[3], item[4])
    )

    boundary_errors: list[dict[str, Any]] = []
    boundary_and_type_errors: list[dict[str, Any]] = []
    for _, _, _, gspan, pspan in candidates:
        if gspan not in rem_gold or pspan not in rem_pred:
            continue
        rem_gold.remove(gspan)
        rem_pred.remove(pspan)
        if gspan[0] == pspan[0]:
            boundary_errors.append({"gold": gspan, "pred": pspan})
        else:
            boundary_and_type_errors.append({"gold": gspan, "pred": pspan})

    return {
        "exact_matches": exact_matches,
        "type_errors": type_errors,
        "boundary_errors": boundary_errors,
        "boundary_and_type_errors": boundary_and_type_errors,
        "false_negatives": sorted(rem_gold),
        "false_positives": sorted(rem_pred),
    }


def _format_span_text(tokens: Sequence[str], span: EntitySpan) -> dict[str, Any]:
    entity_type, start, end = span
    return {
        "type": entity_type,
        "start": start,
        "end": end,
        "text": " ".join(tokens[start:end]),
    }


def analyze_errors(
    aligned_rows: Sequence[dict[str, Any]],
    *,
    entity_types: Iterable[str] | None = None,
    max_examples: int = 20,
) -> dict[str, Any]:
    """Compute aggregate NER error taxonomy, confusion matrix, and local examples."""
    category_counts: Counter[str] = Counter()
    per_type_counts: dict[str, Counter[str]] = defaultdict(Counter)
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    observed_types: set[str] = set()

    sentences_with_errors = 0
    examples: list[dict[str, Any]] = []

    for row in aligned_rows:
        breakdown = categorize_sentence_errors(row["gold_labels"], row["pred_labels"])
        tokens = row["tokens"]

        for span in breakdown["exact_matches"]:
            category_counts["exact_match"] += 1
            per_type_counts[span[0]]["exact_match"] += 1
            observed_types.add(span[0])

        for pair in breakdown["type_errors"]:
            gspan, pspan = pair["gold"], pair["pred"]
            category_counts["type_error"] += 1
            per_type_counts[gspan[0]]["type_error"] += 1
            confusion[gspan[0]][pspan[0]] += 1
            observed_types.update({gspan[0], pspan[0]})

        for pair in breakdown["boundary_errors"]:
            gspan = pair["gold"]
            category_counts["boundary_error"] += 1
            per_type_counts[gspan[0]]["boundary_error"] += 1
            observed_types.add(gspan[0])

        for pair in breakdown["boundary_and_type_errors"]:
            gspan, pspan = pair["gold"], pair["pred"]
            category_counts["boundary_and_type_error"] += 1
            per_type_counts[gspan[0]]["boundary_and_type_error"] += 1
            confusion[gspan[0]][pspan[0]] += 1
            observed_types.update({gspan[0], pspan[0]})

        for gspan in breakdown["false_negatives"]:
            category_counts["false_negative"] += 1
            per_type_counts[gspan[0]]["false_negative"] += 1
            observed_types.add(gspan[0])

        for pspan in breakdown["false_positives"]:
            category_counts["false_positive"] += 1
            per_type_counts[pspan[0]]["false_positive"] += 1
            observed_types.add(pspan[0])

        has_error = any(
            breakdown[key]
            for key in (
                "type_errors",
                "boundary_errors",
                "boundary_and_type_errors",
                "false_negatives",
                "false_positives",
            )
        )
        if has_error:
            sentences_with_errors += 1
            if len(examples) < max_examples:
                examples.append(
                    {
                        "sentence_id": row["sentence_id"],
                        "tokens": list(tokens),
                        "type_errors": [
                            {
                                "gold": _format_span_text(tokens, p["gold"]),
                                "pred": _format_span_text(tokens, p["pred"]),
                            }
                            for p in breakdown["type_errors"]
                        ],
                        "boundary_errors": [
                            {
                                "gold": _format_span_text(tokens, p["gold"]),
                                "pred": _format_span_text(tokens, p["pred"]),
                            }
                            for p in breakdown["boundary_errors"]
                        ],
                        "boundary_and_type_errors": [
                            {
                                "gold": _format_span_text(tokens, p["gold"]),
                                "pred": _format_span_text(tokens, p["pred"]),
                            }
                            for p in breakdown["boundary_and_type_errors"]
                        ],
                        "false_negatives": [
                            _format_span_text(tokens, s)
                            for s in breakdown["false_negatives"]
                        ],
                        "false_positives": [
                            _format_span_text(tokens, s)
                            for s in breakdown["false_positives"]
                        ],
                    }
                )

    ordered_types = (
        sorted(set(PHONER_ENTITY_TYPES) | observed_types)
        if entity_types is None
        else sorted(set(entity_types) | observed_types)
    )

    total_errors = sum(category_counts[key] for key in ERROR_CATEGORIES)

    summary = {
        "sentences": len(aligned_rows),
        "sentences_with_errors": sentences_with_errors,
        "exact_sentence_accuracy": (
            (len(aligned_rows) - sentences_with_errors) / len(aligned_rows)
            if aligned_rows
            else 0.0
        ),
        "exact_match": category_counts["exact_match"],
        "total_error_events": total_errors,
        "error_counts": {key: category_counts[key] for key in ERROR_CATEGORIES},
        "error_shares": {
            key: (category_counts[key] / total_errors if total_errors > 0 else 0.0)
            for key in ERROR_CATEGORIES
        },
        "per_type": {
            entity_type: {
                "exact_match": per_type_counts[entity_type]["exact_match"],
                **{key: per_type_counts[entity_type][key] for key in ERROR_CATEGORIES},
            }
            for entity_type in ordered_types
        },
        "type_confusion_matrix": {
            gold_type: dict(sorted(pred_counter.items()))
            for gold_type, pred_counter in sorted(confusion.items())
        },
    }

    return {"summary": summary, "examples": examples}


def _extract_identity_fingerprints(artifact: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """Return ``(dataset_sha256_lf, sentence_ids_fingerprint)`` when present in artifact."""
    dataset_fp = artifact.get("dataset_sha256_lf")
    subset_info = artifact.get("subset_info")
    sent_fp = artifact.get("sentence_ids_fingerprint")
    if sent_fp is None and isinstance(subset_info, Mapping):
        sent_fp = subset_info.get("sentence_ids_fingerprint")
        if sent_fp is None and isinstance(subset_info.get("sentence_ids"), Sequence):
            sent_fp = compute_sentence_ids_fingerprint(subset_info["sentence_ids"])
    return (
        str(dataset_fp) if dataset_fp is not None else None,
        str(sent_fp) if sent_fp is not None else None,
    )


def compare_models(
    model_metrics_map: Mapping[str, dict[str, Any]],
    *,
    allow_different_splits: bool = False,
    require_identity: bool = False,
) -> dict[str, Any]:
    """Build a structured benchmark comparison across multiple models' metrics artifacts.

    Enforces equal ``split``, ``sentences`` count, compatible ``evaluation_protocol``,
    matching ``dataset``/``dataset_level`` (when present), and identical evaluation
    identity fingerprints (``sentence_ids_fingerprint`` / ``dataset_sha256_lf``) when
    available (or mandatory if ``require_identity=True``).
    """
    if not model_metrics_map:
        raise ValueError("model_metrics_map must contain at least one model")

    model_names = list(model_metrics_map.keys())
    splits = {m.get("split") for m in model_metrics_map.values()}
    sentence_counts = {m.get("sentences") for m in model_metrics_map.values()}

    if not allow_different_splits and (len(splits) > 1 or len(sentence_counts) > 1):
        raise ValueError(
            "Refusing to merge metrics from different splits/sizes into one table: "
            f"splits={sorted(str(s) for s in splits)}, sentences={sorted(sentence_counts)}. "
            "Use a separate table for subset comparisons."
        )

    datasets = {
        (m.get("dataset"), m.get("dataset_level"))
        for m in model_metrics_map.values()
        if m.get("dataset") is not None or m.get("dataset_level") is not None
    }
    if not allow_different_splits and len(datasets) > 1:
        raise ValueError(f"Refusing to merge metrics from different datasets: {sorted(datasets)}")

    protocols = [
        normalize_evaluation_protocol(m.get("evaluation_protocol"))
        for m in model_metrics_map.values()
        if m.get("evaluation_protocol") is not None
    ]
    if not allow_different_splits and protocols:
        canonical_proto = protocols[0]
        if any(proto != canonical_proto for proto in protocols[1:]):
            raise ValueError("Incompatible evaluation_protocol across models in comparison")

    identities = [_extract_identity_fingerprints(model_metrics_map[name]) for name in model_names]
    dataset_fps = {d_fp for d_fp, _ in identities if d_fp is not None}
    sent_fps = {s_fp for _, s_fp in identities if s_fp is not None}

    if not allow_different_splits:
        if len(dataset_fps) > 1:
            raise ValueError(
                f"Dataset fingerprint mismatch across models: {sorted(dataset_fps)}"
            )
        if len(sent_fps) > 1:
            raise ValueError(
                f"Evaluation sentence_ids_fingerprint mismatch across models: {sorted(sent_fps)}"
            )

    all_have_sent_fp = all(s_fp is not None for _, s_fp in identities)
    identity_verified = bool(all_have_sent_fp and len(sent_fps) == 1 and len(dataset_fps) <= 1)
    if require_identity and not identity_verified:
        raise ValueError(
            "require_identity=True requires every model metrics artifact to carry a "
            "matching sentence_ids_fingerprint (and consistent dataset_sha256_lf)."
        )

    entity_types = sorted(
        {
            entity_type
            for metrics_obj in model_metrics_map.values()
            for entity_type in metrics_obj.get("per_type", {}).keys()
        }
    )

    overall_rows: list[dict[str, Any]] = []
    for name in model_names:
        artifact = model_metrics_map[name]
        micro = artifact["micro"]
        overall_rows.append(
            {
                "model": name,
                "model_id": artifact.get("model_id", name),
                "split": artifact.get("split", "unknown"),
                "sentences": artifact.get("sentences"),
                "precision": micro["precision"],
                "recall": micro["recall"],
                "f1": micro["f1"],
                "correct": micro["correct"],
                "predicted": micro["predicted"],
                "gold": micro["gold"],
            }
        )

    per_type_rows: list[dict[str, Any]] = []
    for entity_type in entity_types:
        gold_supports = {
            model_metrics_map[name]["per_type"][entity_type]["gold"]
            for name in model_names
            if entity_type in model_metrics_map[name].get("per_type", {})
        }
        if not allow_different_splits and len(gold_supports) > 1:
            raise ValueError(
                f"Inconsistent gold support for entity type {entity_type!r}: {sorted(gold_supports)}"
            )
        support = next(iter(gold_supports)) if gold_supports else 0
        row_entry: dict[str, Any] = {
            "entity_type": entity_type,
            "gold_support": support,
            "models": {},
        }
        for name in model_names:
            stats = model_metrics_map[name].get("per_type", {}).get(entity_type)
            row_entry["models"][name] = (
                {
                    "precision": stats["precision"],
                    "recall": stats["recall"],
                    "f1": stats["f1"],
                    "correct": stats["correct"],
                    "predicted": stats["predicted"],
                    "gold": stats["gold"],
                }
                if stats is not None
                else None
            )
        per_type_rows.append(row_entry)

    return {
        "split": next(iter(splits)) if len(splits) == 1 else "mixed",
        "sentences": next(iter(sentence_counts)) if len(sentence_counts) == 1 else None,
        "identity_verified": identity_verified,
        "models": model_names,
        "overall": overall_rows,
        "per_type": per_type_rows,
    }


def render_comparison_markdown(comparison: dict[str, Any], *, as_percent: bool = True) -> str:
    """Format a ``compare_models`` result into clean Markdown tables."""
    scale = 100.0 if as_percent else 1.0
    suffix = "%" if as_percent else ""

    def fmt(val: float | None) -> str:
        if val is None:
            return "—"
        return f"{val * scale:.2f}{suffix}"

    lines = [
        f"### Tổng quan (split: `{comparison['split']}`, {comparison['sentences']} câu)",
        "",
        "| Mô hình | Precision | Recall | Micro F1 | Correct | Predicted | Gold |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison["overall"]:
        lines.append(
            f"| {row['model']} | {fmt(row['precision'])} | {fmt(row['recall'])} | "
            f"**{fmt(row['f1'])}** | {row['correct']} | {row['predicted']} | {row['gold']} |"
        )

    model_names = comparison["models"]
    header = "| Loại thực thể | Support | " + " | ".join(f"{name} F1" for name in model_names) + " |"
    sep = "|---|---:|" + "|".join("---:" for _ in model_names) + "|"
    lines.extend(["", "### F1 theo từng loại thực thể", "", header, sep])

    for entry in comparison["per_type"]:
        scores = " | ".join(
            fmt(entry["models"][name]["f1"] if entry["models"][name] else None)
            for name in model_names
        )
        lines.append(f"| `{entry['entity_type']}` | {entry['gold_support']} | {scores} |")

    return "\n".join(lines) + "\n"


def compare_model_errors(
    aligned_rows_by_model: Mapping[str, Sequence[dict[str, Any]]],
) -> dict[str, Any]:
    """Compare entity-level successes and misses across models on identical sentence IDs."""
    if len(aligned_rows_by_model) < 2:
        raise ValueError("compare_model_errors requires at least two models")

    model_names = list(aligned_rows_by_model.keys())
    reference_rows = aligned_rows_by_model[model_names[0]]
    reference_ids = [row["sentence_id"] for row in reference_rows]

    for name in model_names[1:]:
        rows = aligned_rows_by_model[name]
        if [r["sentence_id"] for r in rows] != reference_ids:
            raise ValueError(f"Model {name!r} sentence_ids do not match {model_names[0]!r}")
        for ref_row, other_row in zip(reference_rows, rows):
            if ref_row["tokens"] != other_row["tokens"] or ref_row["gold_labels"] != other_row["gold_labels"]:
                raise ValueError(
                    f"Model {name!r} tokens/gold_labels differ from {model_names[0]!r} "
                    f"at sentence_id={ref_row['sentence_id']}"
                )

    total_gold = 0
    all_correct = 0
    all_missed = 0
    all_missed_by_type: Counter[str] = Counter()
    pairwise_wins: dict[str, dict[str, int]] = {
        a: {b: 0 for b in model_names if b != a} for a in model_names
    }
    pairwise_wins_by_type: dict[str, dict[str, Counter[str]]] = {
        a: {b: Counter() for b in model_names if b != a} for a in model_names
    }

    for idx in range(len(reference_rows)):
        gold_spans = set(extract_iob2_strict_entities(reference_rows[idx]["gold_labels"]))
        total_gold += len(gold_spans)
        hits_by_model = {
            name: gold_spans & set(extract_iob2_strict_entities(aligned_rows_by_model[name][idx]["pred_labels"]))
            for name in model_names
        }

        for span in gold_spans:
            solved_by = [name for name in model_names if span in hits_by_model[name]]
            if len(solved_by) == len(model_names):
                all_correct += 1
            elif len(solved_by) == 0:
                all_missed += 1
                all_missed_by_type[span[0]] += 1

        for model_a in model_names:
            for model_b in model_names:
                if model_a == model_b:
                    continue
                only_a = hits_by_model[model_a] - hits_by_model[model_b]
                pairwise_wins[model_a][model_b] += len(only_a)
                for span in only_a:
                    pairwise_wins_by_type[model_a][model_b][span[0]] += 1

    return {
        "sentences": len(reference_rows),
        "total_gold_entities": total_gold,
        "all_models_correct": all_correct,
        "all_models_missed": all_missed,
        "all_models_missed_by_type": dict(sorted(all_missed_by_type.items())),
        "pairwise_only_a_correct": pairwise_wins,
        "pairwise_only_a_correct_by_type": {
            a: {b: dict(sorted(counter.items())) for b, counter in targets.items()}
            for a, targets in pairwise_wins_by_type.items()
        },
    }
