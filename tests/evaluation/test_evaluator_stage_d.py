"""Regression tests for Stage D shared evaluator enhancements."""

from __future__ import annotations

import pytest

from ner.evaluation import (
    PredictionValidationError,
    align_and_validate,
    build_metrics_artifact,
    compare_models,
    compute_metrics,
    compute_oov_metrics,
    compute_sentence_ids_fingerprint,
    count_invalid_bio_transitions,
    find_bio_violations,
    normalize_evaluation_protocol,
    select_subset,
)


def test_compare_models_rejects_mismatched_subset_identity_and_protocol():
    m1 = {
        "model_id": "m1",
        "dataset": "PhoNER_COVID19",
        "dataset_level": "word",
        "split": "subset",
        "sentences": 2,
        "evaluation_protocol": "entity_level_strict_iob2_micro_f1",
        "sentence_ids_fingerprint": compute_sentence_ids_fingerprint([0, 1]),
        "micro": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "correct": 2, "predicted": 2, "gold": 2},
        "per_type": {"LOCATION": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "correct": 2, "predicted": 2, "gold": 2}},
    }
    m2_diff_ids = dict(m1, model_id="m2", sentence_ids_fingerprint=compute_sentence_ids_fingerprint([2, 3]))
    with pytest.raises(ValueError, match="sentence_ids_fingerprint mismatch"):
        compare_models({"M1": m1, "M2": m2_diff_ids})

    m2_diff_proto = dict(m1, model_id="m2", evaluation_protocol={"unit": "token", "mode": "lenient"})
    with pytest.raises(ValueError, match="Incompatible evaluation_protocol"):
        compare_models({"M1": m1, "M2": m2_diff_proto})

    m_no_fp = {k: v for k, v in m1.items() if k != "sentence_ids_fingerprint"}
    with pytest.raises(ValueError, match="require_identity=True"):
        compare_models({"M1": m1, "M2": m_no_fp}, require_identity=True)

    comp = compare_models({"M1": m1, "M2": dict(m1, model_id="m2")}, require_identity=True)
    assert comp["identity_verified"] is True
    assert normalize_evaluation_protocol("entity_level_strict_iob2_micro_f1") == normalize_evaluation_protocol(
        comp["overall"] and m1["evaluation_protocol"]
    )


def test_bio_statistics_distinguish_transitions_and_orphan_tokens():
    official = [
        {"sentence_id": 0, "tokens": ["Bệnh_nhân", "Hà", "Nội"], "gold_labels": ["O", "B-LOCATION", "I-LOCATION"]}
    ]
    preds = [
        {
            "sentence_id": 0,
            "tokens": ["Bệnh_nhân", "Hà", "Nội"],
            "gold_labels": ["O", "B-LOCATION", "I-LOCATION"],
            "pred_labels": ["O", "I-LOCATION", "I-LOCATION"],
        }
    ]
    assert count_invalid_bio_transitions(preds[0]["pred_labels"]) == 1
    assert len(find_bio_violations(preds[0]["pred_labels"])) == 2

    aligned, report = align_and_validate(official, preds, strict_bio=False)
    assert report.invalid_transition_count == 1
    assert report.orphan_token_count == 2
    assert report.bio_violation_count == 2
    assert compute_metrics(aligned, entity_types=["LOCATION"])["micro"]["predicted"] == 0


def test_subset_fingerprint_and_validation_edge_cases():
    official = [
        {"sentence_id": i, "tokens": [f"w{i}"], "gold_labels": ["B-LOCATION" if i % 2 == 0 else "O"]}
        for i in range(6)
    ]
    sub = select_subset(official, size=3, seed=42, strategy="stratified")
    assert sub["sentence_ids_fingerprint"] == compute_sentence_ids_fingerprint(sub["sentence_ids"])

    # Missing, duplicate, and out-of-subset IDs must raise when policies are 'raise'
    bad_preds = [
        {"sentence_id": sub["sentence_ids"][0], "tokens": official[sub["sentence_ids"][0]]["tokens"],
         "gold_labels": official[sub["sentence_ids"][0]]["gold_labels"], "pred_labels": ["O"]},
        {"sentence_id": sub["sentence_ids"][0], "tokens": official[sub["sentence_ids"][0]]["tokens"],
         "gold_labels": official[sub["sentence_ids"][0]]["gold_labels"], "pred_labels": ["O"]},
        {"sentence_id": 999, "tokens": ["x"], "gold_labels": ["O"], "pred_labels": ["O"]},
    ]
    with pytest.raises(PredictionValidationError) as exc_info:
        align_and_validate(official, bad_preds, subset_ids=sub["sentence_ids"])
    assert exc_info.value.report.duplicate_sentence_ids == [sub["sentence_ids"][0]]
    assert exc_info.value.report.unknown_sentence_ids == [999]
    assert len(exc_info.value.report.missing_sentence_ids) == 2


def test_compute_oov_metrics_and_artifact_identity_fields():
    rows = [
        {"sentence_id": 0, "tokens": ["known", "oov_1"], "gold_labels": ["B-NAME", "I-NAME"], "pred_labels": ["B-NAME", "I-NAME"]},
        {"sentence_id": 1, "tokens": ["oov_2"], "gold_labels": ["B-LOCATION"], "pred_labels": ["O"]},
        {"sentence_id": 2, "tokens": ["known"], "gold_labels": ["B-AGE"], "pred_labels": ["B-AGE"]},
    ]
    oov = compute_oov_metrics(rows, {"known"}, entity_types=["AGE", "LOCATION", "NAME"])
    assert oov["micro"]["correct"] == 1
    assert oov["micro"]["predicted"] == 1
    assert oov["micro"]["gold"] == 2
    assert oov["per_type"]["AGE"]["gold"] == 0

    art = build_metrics_artifact(
        model_id="m", config_id="c", split="subset", sentences=3,
        metrics_result=compute_metrics(rows),
        dataset_sha256_lf="abc", sentence_ids_fingerprint=compute_sentence_ids_fingerprint([0, 1, 2]),
    )
    assert art["dataset_sha256_lf"] == "abc"
    assert len(art["sentence_ids_fingerprint"]) == 64


def test_cli_evaluate_with_filter_subset(tmp_path):
    import json
    from ner.evaluation.cli import main as cli_main

    split_p = tmp_path / "test_word.json"
    split_p.write_text(
        "\n".join([
            json.dumps({"words": ["A", "B"], "tags": ["B-NAME", "O"]}),
            json.dumps({"words": ["C", "D"], "tags": ["B-LOCATION", "O"]}),
        ]) + "\n",
        encoding="utf-8",
    )
    preds_p = tmp_path / "preds.jsonl"
    preds_p.write_text(
        "\n".join([
            json.dumps({"sentence_id": 0, "tokens": ["A", "B"], "gold_labels": ["B-NAME", "O"], "pred_labels": ["B-NAME", "O"]}),
            json.dumps({"sentence_id": 1, "tokens": ["C", "D"], "gold_labels": ["B-LOCATION", "O"], "pred_labels": ["B-LOCATION", "O"]}),
        ]) + "\n",
        encoding="utf-8",
    )
    subset_p = tmp_path / "subset.json"
    subset_p.write_text(json.dumps({"sentence_ids": [1]}), encoding="utf-8")
    out_p = tmp_path / "metrics.json"
    assert cli_main([
        "evaluate",
        "--official-split", str(split_p),
        "--predictions", str(preds_p),
        "--model-id", "m",
        "--subset-file", str(subset_p),
        "--filter-subset",
        "--output-metrics", str(out_p),
    ]) == 0
    saved = json.loads(out_p.read_text(encoding="utf-8"))
    assert saved["sentences"] == 1
    assert saved["sentence_ids_fingerprint"] == compute_sentence_ids_fingerprint([1])


def test_export_retrospective_tensorboard_handles_summaries(tmp_path: Path):
    import json
    from ner.evaluation.export_tensorboard import export_retrospective_tensorboard

    summary_path = tmp_path / "checkpoints/bilstm_crf/full/training_summary.json"
    summary_path.parent.mkdir(parents=True)
    summary_path.write_text(
        json.dumps(
            {
                "history": [
                    {"epoch": 1, "train_loss": 12.5, "val_precision": 0.8, "val_recall": 0.75, "val_f1": 0.77},
                    {"epoch": 2, "train_loss": 6.2, "val_precision": 0.85, "val_recall": 0.82, "val_f1": 0.835},
                ]
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "runs/retrospective"
    res = export_retrospective_tensorboard(tmp_path, out_dir)
    assert (out_dir / "RETROSPECTIVE_NOTICE.txt").is_file()
    if res.get("exported"):
        assert res["runs"]["bilstm_crf_full"] == 2
        event_files = list((out_dir / "bilstm_crf_full").glob("events.out.tfevents.*"))
        assert len(event_files) >= 1
    else:
        assert "bilstm_crf_full" in res["runs_found"]


def test_plotting_respects_ipykernel_and_supports_terminal_png(tmp_path: Path):
    import inspect
    from ner.evaluation import plotting

    src = inspect.getsource(plotting)
    assert '"ipykernel" not in sys.modules' in src
    sample = {
        "M1": {"micro": {"precision": 0.9, "recall": 0.85, "f1": 0.874}},
        "M2": {"micro": {"precision": 0.95, "recall": 0.94, "f1": 0.945}},
    }
    out_png = tmp_path / "overall.png"
    fig = plotting.plot_overall_comparison(sample, output_path=out_png)
    assert fig is not None
    assert out_png.is_file() and out_png.stat().st_size > 1000
