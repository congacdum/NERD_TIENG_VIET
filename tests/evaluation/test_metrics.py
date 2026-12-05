import json
from pathlib import Path

import pytest
from seqeval.metrics import f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

from ner.evaluation import (
    PHONER_ENTITY_TYPES,
    build_metrics_artifact,
    compute_metrics,
    extract_iob2_strict_entities,
    verify_with_seqeval,
)


def test_extract_iob2_strict_entities_handles_valid_and_invalid_transitions():
    assert extract_iob2_strict_entities(["B-LOCATION", "I-LOCATION", "O", "B-AGE"]) == [
        ("LOCATION", 0, 2),
        ("AGE", 3, 4),
    ]
    # Adjacent B- tags start distinct spans
    assert extract_iob2_strict_entities(["B-LOCATION", "B-LOCATION"]) == [
        ("LOCATION", 0, 1),
        ("LOCATION", 1, 2),
    ]
    # Strict IOB2: orphan I- tags do NOT start a new entity
    assert extract_iob2_strict_entities(["I-LOCATION", "I-LOCATION", "O"]) == []
    assert extract_iob2_strict_entities(["O", "I-LOCATION", "O"]) == []
    # Strict IOB2: mismatched I- closes prior entity and does NOT start a new entity
    assert extract_iob2_strict_entities(["B-NAME", "I-LOCATION", "I-LOCATION"]) == [
        ("NAME", 0, 1),
    ]
    assert extract_iob2_strict_entities(["B-NAME", "I-LOCATION", "I-NAME"]) == [
        ("NAME", 0, 1),
    ]


def test_metrics_match_seqeval_strict_iob2_including_invalid_bio_predictions():
    aligned_rows = [
        {
            "sentence_id": 0,
            "tokens": ["a", "b", "c", "d", "e"],
            "gold_labels": ["B-LOCATION", "I-LOCATION", "O", "B-AGE", "O"],
            "pred_labels": ["B-LOCATION", "O", "O", "B-AGE", "O"],
        },
        {
            "sentence_id": 1,
            "tokens": ["a", "b", "c", "d"],
            "gold_labels": ["O", "B-ORGANIZATION", "I-ORGANIZATION", "B-NAME"],
            # Orphan I-ORGANIZATION at index 1 should NOT count as TP under IOB2 strict!
            "pred_labels": ["O", "I-ORGANIZATION", "I-ORGANIZATION", "B-NAME"],
        },
        {
            "sentence_id": 2,
            "tokens": ["a", "b", "c"],
            "gold_labels": ["B-NAME", "B-LOCATION", "I-LOCATION"],
            # Mismatched I-LOCATION after B-NAME closes NAME and does NOT start LOCATION
            "pred_labels": ["B-NAME", "I-LOCATION", "I-LOCATION"],
        },
    ]

    result = compute_metrics(
        aligned_rows,
        entity_types=PHONER_ENTITY_TYPES,
        include_token_accuracy=True,
    )
    verification = verify_with_seqeval(aligned_rows, result)
    assert verification["verified"] is True
    assert verification["micro_max_diff"] <= 1e-12
    assert verification["per_type_max_diff"] <= 1e-12

    gold_seqs = [r["gold_labels"] for r in aligned_rows]
    pred_seqs = [r["pred_labels"] for r in aligned_rows]
    assert result["micro"]["precision"] == pytest.approx(
        precision_score(gold_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
    )
    assert result["micro"]["recall"] == pytest.approx(
        recall_score(gold_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
    )
    assert result["micro"]["f1"] == pytest.approx(
        f1_score(gold_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
    )
    # 12 total tokens, 9 matching token labels (4 + 3 + 2)
    assert result["token_accuracy"] == pytest.approx(9 / 12)


def test_verify_with_seqeval_catches_tampered_metrics():
    aligned_rows = [
        {
            "sentence_id": 0,
            "tokens": ["Hà_Nội"],
            "gold_labels": ["B-LOCATION"],
            "pred_labels": ["B-LOCATION"],
        }
    ]
    result = compute_metrics(aligned_rows, entity_types=["LOCATION"])
    result["micro"]["f1"] = 0.5
    with pytest.raises(AssertionError):
        verify_with_seqeval(aligned_rows, result)


def test_metrics_artifact_matches_handover_contract():
    repo_root = Path(__file__).resolve().parents[2]
    bilstm_handover = json.loads(
        (repo_root / "handover/bilstm_crf/full_metrics.json").read_text(encoding="utf-8")
    )

    aligned_rows = [
        {
            "sentence_id": 0,
            "tokens": ["Bệnh_nhân", "ở", "Hà_Nội"],
            "gold_labels": ["O", "O", "B-LOCATION"],
            "pred_labels": ["O", "O", "B-LOCATION"],
        }
    ]
    computed = compute_metrics(aligned_rows, entity_types=PHONER_ENTITY_TYPES)
    artifact = build_metrics_artifact(
        model_id="test_model",
        config_id="default",
        split="official test",
        sentences=1,
        metrics_result=computed,
        seed=42,
    )

    required_top_keys = {
        "model_id",
        "config_id",
        "dataset",
        "dataset_level",
        "split",
        "evaluation_protocol",
        "gold_support_field",
        "sentences",
        "micro",
        "per_type",
    }
    assert required_top_keys.issubset(artifact.keys())
    assert artifact["evaluation_protocol"] == bilstm_handover["evaluation_protocol"]
    assert set(artifact["per_type"].keys()) == set(bilstm_handover["per_type"].keys())
    assert set(artifact["micro"].keys()) == set(bilstm_handover["micro"].keys())
