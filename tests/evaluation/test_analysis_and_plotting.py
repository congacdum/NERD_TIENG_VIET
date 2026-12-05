import json
from pathlib import Path

import pytest

from ner.evaluation import (
    analyze_errors,
    categorize_sentence_errors,
    compare_model_errors,
    compare_models,
    filter_rows_by_ids,
    load_json,
    plot_error_breakdown,
    plot_overall_comparison,
    plot_per_type_f1,
    render_comparison_markdown,
    select_subset,
)
from ner.evaluation.cli import main as cli_main


def test_categorize_sentence_errors_all_five_error_buckets():
    # Tokens indices:
    # 0-1: exact match (PATIENT_ID)
    # 1-3: type error (gold=ORGANIZATION, pred=LOCATION)
    # 3-6: boundary error (gold=LOCATION [3,6), pred=LOCATION [4,6))
    # 6-8: boundary + type error (gold=SYMPTOM_AND_DISEASE [6,8), pred=JOB [6,7))
    # 8-9: false negative (gold=AGE [8,9))
    # 9-10: false positive (pred=DATE [9,10))
    gold = [
        "B-PATIENT_ID",
        "B-ORGANIZATION",
        "I-ORGANIZATION",
        "B-LOCATION",
        "I-LOCATION",
        "I-LOCATION",
        "B-SYMPTOM_AND_DISEASE",
        "I-SYMPTOM_AND_DISEASE",
        "B-AGE",
        "O",
    ]
    pred = [
        "B-PATIENT_ID",
        "B-LOCATION",
        "I-LOCATION",
        "O",
        "B-LOCATION",
        "I-LOCATION",
        "B-JOB",
        "O",
        "O",
        "B-DATE",
    ]

    result = categorize_sentence_errors(gold, pred)
    assert result["exact_matches"] == [("PATIENT_ID", 0, 1)]
    assert result["type_errors"] == [
        {"gold": ("ORGANIZATION", 1, 3), "pred": ("LOCATION", 1, 3)}
    ]
    assert result["boundary_errors"] == [
        {"gold": ("LOCATION", 3, 6), "pred": ("LOCATION", 4, 6)}
    ]
    assert result["boundary_and_type_errors"] == [
        {"gold": ("SYMPTOM_AND_DISEASE", 6, 8), "pred": ("JOB", 6, 7)}
    ]
    assert result["false_negatives"] == [("AGE", 8, 9)]
    assert result["false_positives"] == [("DATE", 9, 10)]


def test_analyze_errors_builds_summary_confusion_matrix_and_examples():
    rows = [
        {
            "sentence_id": 0,
            "tokens": ["Bệnh_viện", "Bạch_Mai", "ở", "Hà_Nội"],
            "gold_labels": ["B-ORGANIZATION", "I-ORGANIZATION", "O", "B-LOCATION"],
            "pred_labels": ["B-LOCATION", "I-LOCATION", "O", "B-LOCATION"],
        },
        {
            "sentence_id": 1,
            "tokens": ["BN1", "khỏe"],
            "gold_labels": ["B-PATIENT_ID", "O"],
            "pred_labels": ["B-PATIENT_ID", "O"],
        },
    ]

    report = analyze_errors(rows, max_examples=5)
    summary = report["summary"]
    assert summary["sentences"] == 2
    assert summary["sentences_with_errors"] == 1
    assert summary["exact_sentence_accuracy"] == pytest.approx(0.5)
    assert summary["exact_match"] == 2
    assert summary["error_counts"]["type_error"] == 1
    assert summary["type_confusion_matrix"] == {"ORGANIZATION": {"LOCATION": 1}}
    assert len(report["examples"]) == 1
    assert report["examples"][0]["sentence_id"] == 0


def test_select_subset_is_deterministic_and_filter_preserves_fairness():
    official_rows = [
        {"sentence_id": i, "tokens": ["w"], "gold_labels": [tag]}
        for i, tag in enumerate(
            [
                "B-LOCATION",
                "B-LOCATION",
                "B-LOCATION",
                "B-JOB",
                "B-NAME",
                "O",
                "O",
                "B-AGE",
                "B-DATE",
                "B-ORGANIZATION",
            ]
        )
    ]

    sub_a = select_subset(official_rows, size=6, seed=42, strategy="stratified")
    sub_b = select_subset(official_rows, size=6, seed=42, strategy="stratified")
    assert sub_a == sub_b
    assert len(sub_a["sentence_ids"]) == 6
    assert sub_a["sentence_ids"] == sorted(sub_a["sentence_ids"])

    # Stratified sampling preserves rare JOB sentence (id=3)
    assert 3 in sub_a["sentence_ids"]

    sub_rand = select_subset(official_rows, size=4, seed=7, strategy="random")
    assert len(sub_rand["sentence_ids"]) == 4

    sub_first = select_subset(official_rows, size=3, strategy="first_n")
    assert sub_first["sentence_ids"] == [0, 1, 2]

    filtered = filter_rows_by_ids(official_rows, sub_a["sentence_ids"])
    assert [r["sentence_id"] for r in filtered] == sub_a["sentence_ids"]


def test_compare_models_on_real_bilstm_handover_and_rejects_mixed_splits(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    full_metrics = load_json(repo_root / "handover/bilstm_crf/full_metrics.json")
    no_char_metrics = load_json(repo_root / "handover/bilstm_crf/no_char_metrics.json")

    comparison = compare_models(
        {
            "BiLSTM-CRF + Char CNN": full_metrics,
            "BiLSTM-CRF (No Char CNN)": no_char_metrics,
        }
    )
    assert comparison["sentences"] == 3000
    assert comparison["split"] == "official test"
    assert len(comparison["overall"]) == 2
    assert len(comparison["per_type"]) == 10

    markdown = render_comparison_markdown(comparison)
    assert "BiLSTM-CRF + Char CNN" in markdown
    assert "92.50%" in markdown
    assert "89.48%" in markdown
    assert "`JOB`" in markdown

    # Mixing a subset artifact with a full-test artifact must raise by default
    fake_subset = dict(full_metrics)
    fake_subset["split"] = "test subset (n=300)"
    fake_subset["sentences"] = 300
    with pytest.raises(ValueError, match="different splits/sizes"):
        compare_models({"Full": full_metrics, "LLM Subset": fake_subset})

    # Plotting generates valid PNG files headlessly
    overall_png = tmp_path / "overall.png"
    per_type_png = tmp_path / "per_type.png"
    plot_overall_comparison(
        {"Full": full_metrics, "No Char": no_char_metrics},
        output_path=overall_png,
    )
    plot_per_type_f1(
        {"Full": full_metrics, "No Char": no_char_metrics},
        output_path=per_type_png,
    )
    assert overall_png.is_file() and overall_png.stat().st_size > 1000
    assert per_type_png.is_file() and per_type_png.stat().st_size > 1000


def test_compare_model_errors_and_error_breakdown_plot(tmp_path: Path):
    model_a = [
        {
            "sentence_id": 0,
            "tokens": ["BN1", "ở", "Hà_Nội", "25", "tuổi"],
            "gold_labels": ["B-PATIENT_ID", "O", "B-LOCATION", "B-AGE", "O"],
            "pred_labels": ["B-PATIENT_ID", "O", "B-LOCATION", "O", "O"],
        }
    ]
    model_b = [
        {
            "sentence_id": 0,
            "tokens": ["BN1", "ở", "Hà_Nội", "25", "tuổi"],
            "gold_labels": ["B-PATIENT_ID", "O", "B-LOCATION", "B-AGE", "O"],
            "pred_labels": ["B-PATIENT_ID", "O", "O", "O", "O"],
        }
    ]

    disagreement = compare_model_errors({"A": model_a, "B": model_b})
    assert disagreement["total_gold_entities"] == 3
    assert disagreement["all_models_correct"] == 1  # PATIENT_ID
    assert disagreement["all_models_missed"] == 1  # AGE
    assert disagreement["all_models_missed_by_type"] == {"AGE": 1}
    assert disagreement["pairwise_only_a_correct"]["A"]["B"] == 1  # LOCATION
    assert disagreement["pairwise_only_a_correct"]["B"]["A"] == 0

    err_a = analyze_errors(model_a)["summary"]
    err_b = analyze_errors(model_b)["summary"]
    err_png = tmp_path / "errors.png"
    plot_error_breakdown({"A": err_a, "B": err_b}, output_path=err_png)
    assert err_png.is_file() and err_png.stat().st_size > 1000


def test_cli_end_to_end_subset_evaluate_and_compare(tmp_path: Path):
    split_file = tmp_path / "test_word.json"
    official = [
        {"words": ["Bệnh_nhân", "ở", "Hà_Nội"], "tags": ["O", "O", "B-LOCATION"]},
        {"words": ["BN100", "25", "tuổi"], "tags": ["B-PATIENT_ID", "B-AGE", "O"]},
    ]
    split_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in official) + "\n",
        encoding="utf-8",
    )

    pred_file = tmp_path / "preds.jsonl"
    preds = [
        {
            "sentence_id": 0,
            "tokens": ["Bệnh_nhân", "ở", "Hà_Nội"],
            "gold_labels": ["O", "O", "B-LOCATION"],
            "pred_labels": ["O", "O", "B-LOCATION"],
        },
        {
            "sentence_id": 1,
            "tokens": ["BN100", "25", "tuổi"],
            "gold_labels": ["B-PATIENT_ID", "B-AGE", "O"],
            "pred_labels": ["B-PATIENT_ID", "O", "O"],
        },
    ]
    pred_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n",
        encoding="utf-8",
    )

    subset_out = tmp_path / "subset.json"
    assert (
        cli_main(
            [
                "subset",
                "--official-split",
                str(split_file),
                "--size",
                "1",
                "--seed",
                "42",
                "--strategy",
                "first_n",
                "--output",
                str(subset_out),
            ]
        )
        == 0
    )
    assert load_json(subset_out)["sentence_ids"] == [0]

    metrics_out = tmp_path / "metrics.json"
    err_summary_out = tmp_path / "err_summary.json"
    assert (
        cli_main(
            [
                "evaluate",
                "--official-split",
                str(split_file),
                "--predictions",
                str(pred_file),
                "--model-id",
                "demo_model",
                "--output-metrics",
                str(metrics_out),
                "--output-error-summary",
                str(err_summary_out),
            ]
        )
        == 0
    )
    saved_metrics = load_json(metrics_out)
    assert saved_metrics["sentences"] == 2
    assert saved_metrics["seqeval_verification"]["verified"] is True
    assert saved_metrics["micro"]["correct"] == 2
    assert saved_metrics["micro"]["gold"] == 3

    md_out = tmp_path / "comparison.md"
    plots_dir = tmp_path / "plots"
    assert (
        cli_main(
            [
                "compare",
                "--model",
                f"Demo={metrics_out}",
                "--output-markdown",
                str(md_out),
                "--plots-dir",
                str(plots_dir),
            ]
        )
        == 0
    )
    assert md_out.is_file()
    assert (plots_dir / "overall_comparison.png").is_file()
    assert (plots_dir / "per_type_f1.png").is_file()
