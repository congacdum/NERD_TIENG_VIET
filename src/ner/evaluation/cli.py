"""Command-line entry point for shared NER evaluation, comparison, and error analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .analysis import (
    analyze_errors,
    compare_models,
    filter_rows_by_ids,
    render_comparison_markdown,
    select_subset,
)
from .metrics import (
    build_metrics_artifact,
    compute_metrics,
    verify_with_seqeval,
)
from .plotting import plot_overall_comparison, plot_per_type_f1
from .schema import (
    PHONER_ALL_BIO_LABELS,
    PHONER_MANIFEST_LABELS,
    compute_sentence_ids_fingerprint,
    load_json,
    load_official_split,
    load_predictions_jsonl,
    save_json,
    sha256_canonical_lf,
)
from .validator import align_and_validate


def _parse_model_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(
            f"Expected NAME=PATH format, got {spec!r}"
        )
    name, raw_path = spec.split("=", 1)
    if not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError(
            f"Both model name and path must be non-empty in {spec!r}"
        )
    return name.strip(), Path(raw_path.strip())


def run_evaluate_command(args: argparse.Namespace) -> dict[str, Any]:
    official_rows = load_official_split(args.official_split)
    pred_rows = load_predictions_jsonl(args.predictions)

    subset_info = None
    subset_ids = None
    if args.subset_file:
        subset_info = load_json(args.subset_file)
        subset_ids = subset_info["sentence_ids"]
        if getattr(args, "filter_subset", False):
            pred_rows = filter_rows_by_ids(pred_rows, subset_ids)

    allowed_labels = (
        PHONER_ALL_BIO_LABELS if args.allow_all_bio else PHONER_MANIFEST_LABELS
    )

    aligned_rows, validation_report = align_and_validate(
        official_rows,
        pred_rows,
        allowed_labels=allowed_labels,
        subset_ids=subset_ids,
        missing_policy=args.missing_policy,
        invalid_prediction_policy=args.invalid_policy,
        strict_bio=args.strict_bio,
    )

    metrics_result = compute_metrics(
        aligned_rows,
        include_token_accuracy=args.include_token_accuracy,
    )

    seqeval_verification = None
    if not args.skip_seqeval:
        seqeval_verification = verify_with_seqeval(aligned_rows, metrics_result)

    artifact = build_metrics_artifact(
        model_id=args.model_id,
        config_id=args.config_id,
        split=args.split_name,
        sentences=len(aligned_rows),
        metrics_result=metrics_result,
        seed=args.seed,
        predictions_path=str(args.predictions),
        dataset_sha256_lf=sha256_canonical_lf(args.official_split),
        sentence_ids_fingerprint=compute_sentence_ids_fingerprint(
            [row["sentence_id"] for row in aligned_rows]
        ),
        validation_summary=validation_report.to_summary_dict(),
        seqeval_verification=seqeval_verification,
        subset_info=subset_info,
    )

    if args.output_metrics:
        save_json(args.output_metrics, artifact)

    if args.output_error_summary or args.output_error_examples:
        error_report = analyze_errors(aligned_rows, max_examples=args.max_examples)
        if args.output_error_summary:
            save_json(args.output_error_summary, error_report["summary"])
        if args.output_error_examples:
            save_json(args.output_error_examples, error_report["examples"])

    return artifact


def run_compare_command(args: argparse.Namespace) -> dict[str, Any]:
    metrics_map: dict[str, dict[str, Any]] = {}
    for spec in args.model:
        name, path = _parse_model_spec(spec)
        metrics_map[name] = load_json(path)

    comparison = compare_models(
        metrics_map,
        allow_different_splits=args.allow_different_splits,
    )
    markdown = render_comparison_markdown(comparison)

    if args.output_json:
        save_json(args.output_json, comparison)
    if args.output_markdown:
        md_path = Path(args.output_markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown, encoding="utf-8")
    if args.plots_dir:
        plots_dir = Path(args.plots_dir)
        plot_overall_comparison(
            metrics_map,
            output_path=plots_dir / "overall_comparison.png",
        )
        plot_per_type_f1(
            metrics_map,
            output_path=plots_dir / "per_type_f1.png",
        )

    print(markdown)
    return comparison


def run_subset_command(args: argparse.Namespace) -> dict[str, Any]:
    official_rows = load_official_split(args.official_split)
    subset_spec = select_subset(
        official_rows,
        args.size,
        seed=args.seed,
        strategy=args.strategy,
    )
    save_json(args.output, subset_spec)
    return subset_spec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ner.evaluation.cli",
        description="Shared Vietnamese NER evaluation, comparison, and error analysis tool.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Validate predictions against an official split, verify seqeval, and export metrics.",
    )
    eval_parser.add_argument("--official-split", required=True)
    eval_parser.add_argument("--predictions", required=True)
    eval_parser.add_argument("--model-id", required=True)
    eval_parser.add_argument("--config-id", default="default")
    eval_parser.add_argument("--split-name", default="official test")
    eval_parser.add_argument("--seed", type=int, default=None)
    eval_parser.add_argument("--subset-file", default=None)
    eval_parser.add_argument(
        "--filter-subset",
        action="store_true",
        help="Filter full-split predictions down to --subset-file sentence_ids before validation.",
    )
    eval_parser.add_argument("--missing-policy", choices=["raise", "fill_o"], default="raise")
    eval_parser.add_argument("--invalid-policy", choices=["raise", "fill_o"], default="raise")
    eval_parser.add_argument("--strict-bio", action="store_true")
    eval_parser.add_argument("--allow-all-bio", action="store_true")
    eval_parser.add_argument("--include-token-accuracy", action="store_true")
    eval_parser.add_argument("--skip-seqeval", action="store_true")
    eval_parser.add_argument("--output-metrics", default=None)
    eval_parser.add_argument("--output-error-summary", default=None)
    eval_parser.add_argument("--output-error-examples", default=None)
    eval_parser.add_argument("--max-examples", type=int, default=20)
    eval_parser.set_defaults(func=run_evaluate_command)

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare multiple metrics JSON files and optionally render Markdown + plots.",
    )
    compare_parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model metrics in NAME=PATH format (repeat for each model).",
    )
    compare_parser.add_argument("--allow-different-splits", action="store_true")
    compare_parser.add_argument("--output-json", default=None)
    compare_parser.add_argument("--output-markdown", default=None)
    compare_parser.add_argument("--plots-dir", default=None)
    compare_parser.set_defaults(func=run_compare_command)

    subset_parser = subparsers.add_parser(
        "subset",
        help="Create a deterministic, documented evaluation subset specification JSON.",
    )
    subset_parser.add_argument("--official-split", required=True)
    subset_parser.add_argument("--size", type=int, required=True)
    subset_parser.add_argument("--seed", type=int, default=42)
    subset_parser.add_argument(
        "--strategy",
        choices=["stratified", "random", "first_n"],
        default="stratified",
    )
    subset_parser.add_argument("--output", required=True)
    subset_parser.set_defaults(func=run_subset_command)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = args.func(args)
    if args.command == "evaluate":
        print(json.dumps(result["micro"], ensure_ascii=False, indent=2))
    elif args.command == "subset":
        print(
            json.dumps(
                {k: v for k, v in result.items() if k != "sentence_ids"},
                ensure_ascii=False,
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
