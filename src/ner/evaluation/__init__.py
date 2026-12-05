"""Shared evaluation framework for Vietnamese NER (PhoNER_COVID19 word-level)."""

from .analysis import (
    ERROR_CATEGORIES,
    analyze_errors,
    categorize_sentence_errors,
    compare_model_errors,
    compare_models,
    filter_rows_by_ids,
    render_comparison_markdown,
    select_subset,
)
from .metrics import (
    build_metrics_artifact,
    compute_metrics,
    extract_iob2_strict_entities,
    verify_with_seqeval,
)
from .plotting import (
    plot_error_breakdown,
    plot_overall_comparison,
    plot_per_type_f1,
)
from .schema import (
    EVALUATION_PROTOCOL,
    PHONER_ALL_BIO_LABELS,
    PHONER_ENTITY_TYPES,
    PHONER_MANIFEST_LABELS,
    entity_types_from_labels,
    load_json,
    load_official_split,
    load_predictions_jsonl,
    save_json,
    sha256_file,
)
from .validator import (
    BIOViolation,
    PredictionValidationError,
    ValidationReport,
    align_and_validate,
    find_bio_violations,
)

__all__ = [
    "BIOViolation",
    "ERROR_CATEGORIES",
    "EVALUATION_PROTOCOL",
    "PHONER_ALL_BIO_LABELS",
    "PHONER_ENTITY_TYPES",
    "PHONER_MANIFEST_LABELS",
    "PredictionValidationError",
    "ValidationReport",
    "align_and_validate",
    "analyze_errors",
    "build_metrics_artifact",
    "categorize_sentence_errors",
    "compare_model_errors",
    "compare_models",
    "compute_metrics",
    "entity_types_from_labels",
    "extract_iob2_strict_entities",
    "filter_rows_by_ids",
    "find_bio_violations",
    "load_json",
    "load_official_split",
    "load_predictions_jsonl",
    "plot_error_breakdown",
    "plot_overall_comparison",
    "plot_per_type_f1",
    "render_comparison_markdown",
    "save_json",
    "select_subset",
    "sha256_file",
    "verify_with_seqeval",
]
