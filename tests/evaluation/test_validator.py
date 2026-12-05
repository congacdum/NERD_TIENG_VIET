import json
from pathlib import Path

import pytest

from ner.evaluation import (
    PredictionValidationError,
    align_and_validate,
    find_bio_violations,
    load_official_split,
    load_predictions_jsonl,
)


def _sample_official_rows():
    return [
        {
            "sentence_id": 0,
            "tokens": ["Bệnh_nhân", "ở", "Hà_Nội", "."],
            "gold_labels": ["O", "O", "B-LOCATION", "O"],
        },
        {
            "sentence_id": 1,
            "tokens": ["BN100", "25", "tuổi", "."],
            "gold_labels": ["B-PATIENT_ID", "B-AGE", "O", "O"],
        },
        {
            "sentence_id": 2,
            "tokens": ["Bệnh_viện", "Bạch_Mai", "tiếp_nhận", "."],
            "gold_labels": ["B-ORGANIZATION", "I-ORGANIZATION", "O", "O"],
        },
    ]


def test_aligns_out_of_order_predictions_by_sentence_id():
    official = _sample_official_rows()
    preds = [
        {
            "sentence_id": 2,
            "tokens": official[2]["tokens"],
            "gold_labels": official[2]["gold_labels"],
            "pred_labels": ["B-ORGANIZATION", "I-ORGANIZATION", "O", "O"],
        },
        {
            "sentence_id": 0,
            "tokens": official[0]["tokens"],
            "gold_labels": official[0]["gold_labels"],
            "pred_labels": ["O", "O", "B-LOCATION", "O"],
        },
        {
            "sentence_id": 1,
            "tokens": official[1]["tokens"],
            "gold_labels": official[1]["gold_labels"],
            "pred_labels": ["B-PATIENT_ID", "B-AGE", "O", "O"],
        },
    ]

    aligned, report = align_and_validate(official, preds)
    assert [row["sentence_id"] for row in aligned] == [0, 1, 2]
    assert report.evaluated_sentences == 3
    assert report.out_of_order_rows > 0
    assert report.bio_violation_count == 0
    assert not report.has_blocking_errors


def test_rejects_token_and_gold_mismatch():
    official = _sample_official_rows()[:1]
    bad_tokens = [
        {
            "sentence_id": 0,
            "tokens": ["Bệnh_nhân", "tại", "Hà_Nội", "."],
            "gold_labels": official[0]["gold_labels"],
            "pred_labels": ["O", "O", "B-LOCATION", "O"],
        }
    ]
    with pytest.raises(PredictionValidationError) as exc_info:
        align_and_validate(official, bad_tokens)
    assert exc_info.value.report.token_mismatches == [0]

    bad_gold = [
        {
            "sentence_id": 0,
            "tokens": official[0]["tokens"],
            "gold_labels": ["O", "O", "O", "O"],
            "pred_labels": ["O", "O", "B-LOCATION", "O"],
        }
    ]
    with pytest.raises(PredictionValidationError) as exc_info:
        align_and_validate(official, bad_gold)
    assert exc_info.value.report.gold_label_mismatches == [0]


def test_rejects_duplicate_unknown_and_missing_sentence_ids():
    official = _sample_official_rows()
    preds = [
        {
            "sentence_id": 0,
            "tokens": official[0]["tokens"],
            "gold_labels": official[0]["gold_labels"],
            "pred_labels": ["O", "O", "B-LOCATION", "O"],
        },
        {
            "sentence_id": 0,
            "tokens": official[0]["tokens"],
            "gold_labels": official[0]["gold_labels"],
            "pred_labels": ["O", "O", "B-LOCATION", "O"],
        },
        {
            "sentence_id": 99,
            "tokens": ["X"],
            "gold_labels": ["O"],
            "pred_labels": ["O"],
        },
    ]

    with pytest.raises(PredictionValidationError) as exc_info:
        align_and_validate(official, preds)
    report = exc_info.value.report
    assert report.duplicate_sentence_ids == [0]
    assert report.unknown_sentence_ids == [99]
    assert report.missing_sentence_ids == [1, 2]


def test_missing_and_invalid_prediction_policies_are_explicitly_audited():
    official = _sample_official_rows()
    preds = [
        {
            "sentence_id": 0,
            "tokens": official[0]["tokens"],
            "gold_labels": official[0]["gold_labels"],
            "pred_labels": ["O", "O", "B-LOCATION", "O"],
        },
        {
            # Length mismatch (invalid prediction)
            "sentence_id": 1,
            "tokens": official[1]["tokens"],
            "gold_labels": official[1]["gold_labels"],
            "pred_labels": ["B-PATIENT_ID", "B-AGE"],
        },
        # sentence_id=2 missing
    ]

    # Default policy raises
    with pytest.raises(PredictionValidationError):
        align_and_validate(official, preds)

    # Explicit fill_o policy succeeds and logs every handled sentence transparently
    aligned, report = align_and_validate(
        official,
        preds,
        missing_policy="fill_o",
        invalid_prediction_policy="fill_o",
    )
    assert len(aligned) == 3
    assert aligned[1]["pred_labels"] == ["O", "O", "O", "O"]
    assert aligned[2]["pred_labels"] == ["O", "O", "O", "O"]
    assert len(report.policy_actions) == 2
    assert {a["sentence_id"] for a in report.policy_actions} == {1, 2}
    summary = report.to_summary_dict()
    assert summary["missing_sentence_id_count"] == 1
    assert summary["length_mismatch_count"] == 1
    assert summary["policy_action_count"] == 2


def test_detects_unknown_labels():
    official = _sample_official_rows()[:1]
    preds = [
        {
            "sentence_id": 0,
            "tokens": official[0]["tokens"],
            "gold_labels": official[0]["gold_labels"],
            "pred_labels": ["O", "O", "B-FAKE_TYPE", "O"],
        }
    ]
    with pytest.raises(PredictionValidationError) as exc_info:
        align_and_validate(official, preds)
    assert exc_info.value.report.unknown_pred_labels == [
        {"sentence_id": 0, "unknown_labels": ["B-FAKE_TYPE"]}
    ]


def test_bio_violations_are_reported_without_silent_repair():
    official = _sample_official_rows()[:2]
    preds = [
        {
            "sentence_id": 0,
            "tokens": official[0]["tokens"],
            "gold_labels": official[0]["gold_labels"],
            "pred_labels": ["O", "O", "I-LOCATION", "O"],  # orphan I-LOCATION
        },
        {
            "sentence_id": 1,
            "tokens": official[1]["tokens"],
            "gold_labels": official[1]["gold_labels"],
            "pred_labels": ["B-PATIENT_ID", "I-AGE", "O", "O"],  # mismatched I-AGE
        },
    ]

    violations_0 = find_bio_violations(preds[0]["pred_labels"])
    assert len(violations_0) == 1
    assert violations_0[0].reason == "orphan_inside_tag"

    violations_1 = find_bio_violations(preds[1]["pred_labels"])
    assert len(violations_1) == 1
    assert violations_1[0].reason == "type_mismatch_inside_tag"

    # By default, BIO violations are recorded and original pred_labels are NOT mutated.
    aligned, report = align_and_validate(official, preds, strict_bio=False)
    assert aligned[0]["pred_labels"] == ["O", "O", "I-LOCATION", "O"]
    assert aligned[1]["pred_labels"] == ["B-PATIENT_ID", "I-AGE", "O", "O"]
    assert report.bio_violation_sentences == 2
    assert report.bio_violation_count == 2

    # When strict_bio=True, evaluation stops immediately.
    with pytest.raises(PredictionValidationError):
        align_and_validate(official, preds, strict_bio=True)


def test_subset_validation_and_custom_adapter(tmp_path: Path):
    split_file = tmp_path / "test_word.json"
    official_lines = [
        {"words": ["Bệnh_nhân", "ở", "Hà_Nội"], "tags": ["O", "O", "B-LOCATION"]},
        {"words": ["BN100", "25", "tuổi"], "tags": ["B-PATIENT_ID", "B-AGE", "O"]},
        {"words": ["Bệnh_viện", "Bạch_Mai"], "tags": ["B-ORGANIZATION", "I-ORGANIZATION"]},
    ]
    split_file.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in official_lines) + "\n",
        encoding="utf-8",
    )

    # Alternative schema using id/words/gold/pred
    alt_pred_file = tmp_path / "alt_preds.jsonl"
    alt_lines = [
        {
            "id": 2,
            "words": ["Bệnh_viện", "Bạch_Mai"],
            "gold": ["B-ORGANIZATION", "I-ORGANIZATION"],
            "pred": ["B-ORGANIZATION", "I-ORGANIZATION"],
        },
        {
            "id": 0,
            "words": ["Bệnh_nhân", "ở", "Hà_Nội"],
            "gold": ["O", "O", "B-LOCATION"],
            "pred": ["O", "O", "B-LOCATION"],
        },
    ]
    alt_pred_file.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in alt_lines) + "\n",
        encoding="utf-8",
    )

    official = load_official_split(split_file)
    preds = load_predictions_jsonl(
        alt_pred_file,
        adapter=lambda rec, _: {
            "sentence_id": rec["id"],
            "tokens": rec["words"],
            "gold_labels": rec["gold"],
            "pred_labels": rec["pred"],
        },
    )

    aligned, report = align_and_validate(official, preds, subset_ids=[0, 2])
    assert [r["sentence_id"] for r in aligned] == [0, 2]
    assert report.subset_mode is True
    assert report.target_sentences == 2
    assert report.evaluated_sentences == 2
