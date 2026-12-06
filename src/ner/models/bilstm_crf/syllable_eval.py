"""Common-coordinate evaluation for Word-level vs Syllable-level BiLSTM-CRF."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

from ner.evaluation import (
    PHONER_ALL_BIO_LABELS,
    align_and_validate,
    build_metrics_artifact,
    compute_metrics,
    compute_oov_metrics,
    compute_sentence_ids_fingerprint,
    extract_iob2_strict_entities,
    load_official_split,
    load_predictions_jsonl,
    save_json,
    sha256_canonical_lf,
    verify_with_seqeval,
)
from ner.models.bilstm_crf.paths import project_root


def _macro_from_per_type(per_type: dict[str, dict[str, Any]]) -> dict[str, float]:
    keys = list(per_type.keys())
    if not keys:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    return {
        "precision": sum(per_type[k]["precision"] for k in keys) / len(keys),
        "recall": sum(per_type[k]["recall"] for k in keys) / len(keys),
        "f1": sum(per_type[k]["f1"] for k in keys) / len(keys),
    }


def project_word_labels_to_syllable(
    word_tokens: Sequence[str],
    word_labels: Sequence[str],
    syllable_tokens: Sequence[str],
) -> tuple[list[str], bool]:
    """Project word-level BIO labels onto syllable tokens by exact `_` splitting.

    Returns ``(projected_labels, exact_token_split_match)``. If the word tokens split on
    ``_`` do not match ``syllable_tokens`` 1-to-1, raises ``ValueError`` when lengths
    cannot be reconciled without guessing.
    """
    if len(word_tokens) != len(word_labels):
        raise ValueError(
            f"word_tokens ({len(word_tokens)}) and word_labels ({len(word_labels)}) length mismatch"
        )
    split_parts: list[str] = []
    projected: list[str] = []
    for tok, tag in zip(word_tokens, word_labels):
        parts = tok.split("_")
        split_parts.extend(parts)
        if tag == "O":
            projected.extend(["O"] * len(parts))
        elif tag.startswith("B-"):
            etype = tag[2:]
            projected.append(f"B-{etype}")
            projected.extend([f"I-{etype}"] * (len(parts) - 1))
        elif tag.startswith("I-"):
            etype = tag[2:]
            projected.extend([f"I-{etype}"] * len(parts))
        else:
            raise ValueError(f"Unsupported BIO tag: {tag!r}")

    if split_parts == list(syllable_tokens):
        return projected, True
    return projected, False


def _syllable_surface_from_projected(
    word_row: dict[str, Any],
    syl_row: dict[str, Any],
    projected_gold: list[str],
) -> tuple[bool, bool]:
    """Check whether projected word gold entities match official syllable gold entities."""
    gold_syl_entities = extract_iob2_strict_entities(syl_row["gold_labels"])
    proj_gold_entities = extract_iob2_strict_entities(projected_gold)
    return gold_syl_entities == proj_gold_entities, len(gold_syl_entities) == len(proj_gold_entities)


def evaluate_word_vs_syllable(
    *,
    word_test_path: str | Path,
    syllable_test_path: str | Path,
    word_pred_path: str | Path,
    syllable_pred_path: str | Path,
    word_train_path: str | Path | None = None,
    syllable_train_path: str | Path | None = None,
    word_dev_path: str | Path | None = None,
    syllable_dev_path: str | Path | None = None,
    word_dev_pred_path: str | Path | None = None,
    syllable_dev_pred_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate Word Full vs Syllable Full on native splits, common syllable coords, and exact-gold subset."""
    word_gold_rows = load_official_split(word_test_path)
    syl_gold_rows = load_official_split(syllable_test_path)
    word_preds = load_predictions_jsonl(word_pred_path)
    syl_preds = load_predictions_jsonl(syllable_pred_path)

    word_aligned, word_val_report = align_and_validate(
        word_gold_rows, word_preds, allowed_labels=PHONER_ALL_BIO_LABELS, strict_bio=False
    )
    syl_aligned, syl_val_report = align_and_validate(
        syl_gold_rows, syl_preds, allowed_labels=PHONER_ALL_BIO_LABELS, strict_bio=False
    )

    word_native_metrics = compute_metrics(word_aligned)
    syl_native_metrics = compute_metrics(syl_aligned)
    syl_native_seqeval = verify_with_seqeval(syl_aligned, syl_native_metrics)

    # Project Word Full predictions (and gold labels for discrepancy check) onto syllable coordinates
    word_in_syl_rows: list[dict[str, Any]] = []
    exact_token_split_mismatches: list[int] = []
    exact_gold_aligned_ids: list[int] = []
    annotation_boundary_diff_ids: list[int] = []

    for w_row, s_row in zip(word_aligned, syl_aligned):
        if w_row["sentence_id"] != s_row["sentence_id"]:
            raise ValueError("Word and syllable aligned sentence IDs differ")
        proj_pred, tok_ok = project_word_labels_to_syllable(
            w_row["tokens"], w_row["pred_labels"], s_row["tokens"]
        )
        proj_gold, gold_tok_ok = project_word_labels_to_syllable(
            w_row["tokens"], w_row["gold_labels"], s_row["tokens"]
        )
        if not (tok_ok and gold_tok_ok):
            exact_token_split_mismatches.append(s_row["sentence_id"])
            continue
        exact_spans, _ = _syllable_surface_from_projected(w_row, s_row, proj_gold)
        if exact_spans:
            exact_gold_aligned_ids.append(s_row["sentence_id"])
        else:
            annotation_boundary_diff_ids.append(s_row["sentence_id"])

        word_in_syl_rows.append(
            {
                "sentence_id": s_row["sentence_id"],
                "tokens": s_row["tokens"],
                "gold_labels": s_row["gold_labels"],
                "pred_labels": proj_pred,
            }
        )

    if exact_token_split_mismatches:
        raise ValueError(
            f"Token split mismatches encountered on {len(exact_token_split_mismatches)} sentences: {exact_token_split_mismatches[:5]}"
        )

    word_on_all_syl_aligned, _ = align_and_validate(
        syl_gold_rows, word_in_syl_rows, allowed_labels=PHONER_ALL_BIO_LABELS, strict_bio=False
    )
    word_on_all_syl_metrics = compute_metrics(word_on_all_syl_aligned)

    exact_set = set(exact_gold_aligned_ids)
    word_exact_rows = [r for r in word_on_all_syl_aligned if r["sentence_id"] in exact_set]
    syl_exact_rows = [r for r in syl_aligned if r["sentence_id"] in exact_set]
    word_exact_metrics = compute_metrics(word_exact_rows)
    syl_exact_metrics = compute_metrics(syl_exact_rows)

    per_type_delta_common_all = {
        etype: round(
            syl_native_metrics["per_type"][etype]["f1"]
            - word_on_all_syl_metrics["per_type"][etype]["f1"],
            6,
        )
        for etype in syl_native_metrics["per_type"]
    }
    per_type_delta_exact = {
        etype: round(
            syl_exact_metrics["per_type"][etype]["f1"]
            - word_exact_metrics["per_type"][etype]["f1"],
            6,
        )
        for etype in syl_exact_metrics["per_type"]
    }

    oov_comparison: dict[str, Any] | None = None
    if (
        word_train_path is not None
        and syllable_train_path is not None
        and word_dev_path is not None
        and syllable_dev_path is not None
        and word_dev_pred_path is not None
        and syllable_dev_pred_path is not None
    ):
        word_train = load_official_split(word_train_path)
        syl_train = load_official_split(syllable_train_path)
        word_dev = load_official_split(word_dev_path)
        syl_dev = load_official_split(syllable_dev_path)
        word_dev_preds = load_predictions_jsonl(word_dev_pred_path)
        syl_dev_preds = load_predictions_jsonl(syllable_dev_pred_path)

        word_dev_aligned, _ = align_and_validate(word_dev, word_dev_preds, allowed_labels=PHONER_ALL_BIO_LABELS, strict_bio=False)
        syl_dev_aligned, _ = align_and_validate(syl_dev, syl_dev_preds, allowed_labels=PHONER_ALL_BIO_LABELS, strict_bio=False)

        word_train_vocab = {tok for row in word_train for tok in row["tokens"]}
        syl_train_vocab = {tok for row in syl_train for tok in row["tokens"]}

        word_dev_oov = compute_oov_metrics(word_dev_aligned, word_train_vocab)
        syl_dev_oov = compute_oov_metrics(syl_dev_aligned, syl_train_vocab)

        # Common syllable-coordinate dev sentences where `_` split matches exactly
        word_dev_in_syl_rows: list[dict[str, Any]] = []
        matched_dev_ids: set[int] = set()
        dev_split_mismatches = 0
        for w_row, s_row in zip(word_dev_aligned, syl_dev_aligned):
            proj_pred, tok_ok = project_word_labels_to_syllable(
                w_row["tokens"], w_row["pred_labels"], s_row["tokens"]
            )
            if tok_ok:
                matched_dev_ids.add(s_row["sentence_id"])
                word_dev_in_syl_rows.append(
                    {
                        "sentence_id": s_row["sentence_id"],
                        "tokens": s_row["tokens"],
                        "gold_labels": s_row["gold_labels"],
                        "pred_labels": proj_pred,
                    }
                )
            else:
                dev_split_mismatches += 1
        syl_dev_matched = [r for r in syl_dev_aligned if r["sentence_id"] in matched_dev_ids]
        oov_comparison = {
            "native_dev_word_oov": word_dev_oov,
            "native_dev_syllable_oov": syl_dev_oov,
            "common_syllable_dev_matched_sentences": len(syl_dev_matched),
            "common_syllable_dev_split_mismatches": dev_split_mismatches,
            "word_projected_on_syllable_oov_vs_syl_vocab": compute_oov_metrics(word_dev_in_syl_rows, syl_train_vocab),
            "syllable_on_syllable_oov_vs_syl_vocab": compute_oov_metrics(syl_dev_matched, syl_train_vocab),
        }

    return {
        "native_test_comparison": {
            "word_full": {
                "sentences": len(word_aligned),
                "micro": word_native_metrics["micro"],
                "macro": _macro_from_per_type(word_native_metrics["per_type"]),
                "per_type": word_native_metrics["per_type"],
                "validation_summary": word_val_report.to_summary_dict(),
            },
            "syllable_full": {
                "sentences": len(syl_aligned),
                "micro": syl_native_metrics["micro"],
                "macro": _macro_from_per_type(syl_native_metrics["per_type"]),
                "per_type": syl_native_metrics["per_type"],
                "validation_summary": syl_val_report.to_summary_dict(),
                "seqeval_verification": syl_native_seqeval,
            },
            "note": (
                "Native test_word.json and test_syllable.json differ slightly in gold entity count "
                f"({word_native_metrics['micro']['gold']} vs {syl_native_metrics['micro']['gold']}). "
                "See common_syllable_test_all_3000 and common_syllable_test_exact_gold for common-coordinate comparisons."
            ),
        },
        "common_syllable_test_all_3000": {
            "sentences": len(syl_aligned),
            "token_split_mismatches": len(exact_token_split_mismatches),
            "word_full_projected_to_syllable": {
                "micro": word_on_all_syl_metrics["micro"],
                "macro": _macro_from_per_type(word_on_all_syl_metrics["per_type"]),
                "per_type": word_on_all_syl_metrics["per_type"],
            },
            "syllable_full": {
                "micro": syl_native_metrics["micro"],
                "macro": _macro_from_per_type(syl_native_metrics["per_type"]),
                "per_type": syl_native_metrics["per_type"],
            },
            "delta_syllable_minus_word_f1": round(
                syl_native_metrics["micro"]["f1"] - word_on_all_syl_metrics["micro"]["f1"], 6
            ),
            "per_entity_f1_delta_syllable_minus_word": per_type_delta_common_all,
        },
        "common_syllable_test_exact_gold": {
            "sentences": len(exact_gold_aligned_ids),
            "annotation_boundary_diff_sentences": len(annotation_boundary_diff_ids),
            "annotation_boundary_diff_sentence_ids": annotation_boundary_diff_ids,
            "word_full_projected_to_syllable": {
                "micro": word_exact_metrics["micro"],
                "macro": _macro_from_per_type(word_exact_metrics["per_type"]),
                "per_type": word_exact_metrics["per_type"],
            },
            "syllable_full": {
                "micro": syl_exact_metrics["micro"],
                "macro": _macro_from_per_type(syl_exact_metrics["per_type"]),
                "per_type": syl_exact_metrics["per_type"],
            },
            "delta_syllable_minus_word_f1": round(
                syl_exact_metrics["micro"]["f1"] - word_exact_metrics["micro"]["f1"], 6
            ),
            "per_entity_f1_delta_syllable_minus_word": per_type_delta_exact,
        },
        "dev_oov_comparison": oov_comparison,
    }


def main() -> int:
    root = project_root()
    parser = argparse.ArgumentParser(description="Evaluate Word Full vs Syllable Full BiLSTM-CRF.")
    parser.add_argument("--word-test", default=str(root / "data/PhoNER_COVID19/data/word/test_word.json"))
    parser.add_argument("--syllable-test", default=str(root / "data/PhoNER_COVID19/data/syllable/test_syllable.json"))
    parser.add_argument("--word-pred", default=str(root / "results/bilstm_crf/full/test/predictions.jsonl"))
    parser.add_argument("--syllable-pred", default=str(root / "results/bilstm_crf/syllable_full_seed42/test/predictions.jsonl"))
    parser.add_argument("--word-train", default=str(root / "data/PhoNER_COVID19/data/word/train_word.json"))
    parser.add_argument("--syllable-train", default=str(root / "data/PhoNER_COVID19/data/syllable/train_syllable.json"))
    parser.add_argument("--word-dev", default=str(root / "data/PhoNER_COVID19/data/word/dev_word.json"))
    parser.add_argument("--syllable-dev", default=str(root / "data/PhoNER_COVID19/data/syllable/dev_syllable.json"))
    parser.add_argument("--word-dev-pred", default=str(root / "results/bilstm_crf/full/dev/predictions.jsonl"))
    parser.add_argument("--syllable-dev-pred", default=str(root / "results/bilstm_crf/syllable_full_seed42/dev/predictions.jsonl"))
    parser.add_argument("--out-comparison", default=str(root / "results/bilstm_crf/word_vs_syllable_comparison.json"))
    parser.add_argument("--out-handover", default=str(root / "handover/bilstm_crf/syllable_full_metrics.json"))
    args = parser.parse_args()

    # Auto-detect optional word dev predictions cleanly if not evaluated yet
    word_dev_pred = Path(args.word_dev_pred) if args.word_dev_pred and Path(args.word_dev_pred).exists() else None
    syl_dev_pred = Path(args.syllable_dev_pred) if args.syllable_dev_pred and Path(args.syllable_dev_pred).exists() else None

    comp = evaluate_word_vs_syllable(
        word_test_path=args.word_test,
        syllable_test_path=args.syllable_test,
        word_pred_path=args.word_pred,
        syllable_pred_path=args.syllable_pred,
        word_train_path=args.word_train,
        syllable_train_path=args.syllable_train,
        word_dev_path=args.word_dev,
        syllable_dev_path=args.syllable_dev,
        word_dev_pred_path=word_dev_pred,
        syllable_dev_pred_path=syl_dev_pred,
    )
    save_json(args.out_comparison, comp)

    syl_rows = load_official_split(args.syllable_test)
    syl_aligned, syl_report = align_and_validate(
        syl_rows, load_predictions_jsonl(args.syllable_pred), allowed_labels=PHONER_ALL_BIO_LABELS, strict_bio=False
    )
    syl_metrics = compute_metrics(syl_aligned)
    syl_seqeval = verify_with_seqeval(syl_aligned, syl_metrics)
    handover_artifact = build_metrics_artifact(
        model_id="bilstm_crf_syllable_full",
        config_id="syllable_full",
        split="test_syllable",
        sentences=len(syl_aligned),
        metrics_result=syl_metrics,
        seed=42,
        predictions_path="results/bilstm_crf/syllable_full_seed42/test/predictions.jsonl",
        dataset_sha256_lf=sha256_canonical_lf(args.syllable_test),
        sentence_ids_fingerprint=compute_sentence_ids_fingerprint([r["sentence_id"] for r in syl_aligned]),
        validation_summary=syl_report.to_summary_dict(),
        seqeval_verification=syl_seqeval,
    )
    save_json(args.out_handover, handover_artifact)
    print("Syllable native micro:", syl_metrics["micro"])
    print("Common 3000 delta (Syl - Word):", comp["common_syllable_test_all_3000"]["delta_syllable_minus_word_f1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
