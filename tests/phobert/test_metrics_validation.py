"""Unit tests for strict IOB2 metrics, prediction validation, span error analysis, and OOV metrics.

Faithfully translates all Group 1-4 independent fixtures designed in T-012a (M01-M10, V01-V12,
E01-E09 + combined, O01-O07 + combined) and checks exact parity (< 1e-12) against
``seqeval==1.2.2`` (``mode="strict", scheme=IOB2, zero_division=0``). All inputs are synthetic.
"""

from __future__ import annotations

import copy
import random
from pathlib import Path

import pytest
from seqeval.metrics import f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

from ner.models.phobert.evaluate import (
    build_handover_artifacts,
    load_verified_handover_pair,
    recover_handover_publish,
    verify_published_handover,
)
from ner.models.phobert.io_utils import (
    save_json,
    save_jsonl,
    sha256_canonical_lf,
    sha256_file,
)
from ner.models.phobert.metrics import (
    analyze_span_errors,
    build_word_vocab,
    compute_oov_strict_metrics,
    compute_strict_metrics,
    count_invalid_bio_transitions,
    extract_strict_iob2_entities,
    validate_predictions,
)
from ner.models.phobert.paths import artifact_root, read_json, read_prediction_rows

ENTITY_TYPES_4 = ["AGE", "DATE", "JOB", "NAME"]
VALID_LABELS_4 = [
    "O",
    "B-AGE",
    "I-AGE",
    "B-DATE",
    "I-DATE",
    "B-JOB",
    "I-JOB",
    "B-NAME",
    "I-NAME",
]


def _parse_sentences(spec: str) -> list[list[str]]:
    return [part.strip().split() for part in spec.split("/")]


def _make_rows(case_id: str, gold_spec: str, pred_spec: str) -> list[dict]:
    gold_seqs = _parse_sentences(gold_spec)
    pred_seqs = _parse_sentences(pred_spec)
    assert len(gold_seqs) == len(pred_seqs)
    rows: list[dict] = []
    for sid, (gold, pred) in enumerate(zip(gold_seqs, pred_seqs)):
        assert len(gold) == len(pred)
        tokens = [f"f_{case_id}_{sid}_{idx}" for idx in range(len(gold))]
        rows.append(
            {
                "sentence_id": sid,
                "tokens": tokens,
                "gold_labels": list(gold),
                "pred_labels": list(pred),
            }
        )
    return rows


def _assert_prf(actual: dict, expected_counts: tuple[int, int, int], expected_scores: tuple[float, float, float]) -> None:
    assert (actual["correct"], actual["predicted"], actual["gold"]) == expected_counts
    assert abs(actual["precision"] - expected_scores[0]) < 1e-12
    assert abs(actual["recall"] - expected_scores[1]) < 1e-12
    assert abs(actual["f1"] - expected_scores[2]) < 1e-12


# ---------------------------------------------------------------------------
# Group 1: Strict IOB2 metrics & invalid BIO transition counters (M01 - M10)
# ---------------------------------------------------------------------------

GROUP1_CASES = [
    (
        "M01",
        "B-JOB I-JOB O B-AGE / O B-NAME O",
        "B-JOB I-JOB O O / O B-NAME B-NAME",
        (2, 3, 3),
        (2 / 3, 2 / 3, 2 / 3),
        0,
        0,
    ),
    ("M02a", "B-JOB I-JOB O", "I-JOB I-JOB O", (0, 0, 1), (0.0, 0.0, 0.0), 1, 0),
    ("M02b", "I-JOB I-JOB O", "B-JOB I-JOB O", (0, 1, 0), (0.0, 0.0, 0.0), 0, 1),
    ("M03", "B-AGE O O", "B-AGE O I-NAME", (1, 1, 1), (1.0, 1.0, 1.0), 1, 0),
    ("M04", "B-JOB I-JOB O", "O B-JOB O", (0, 1, 1), (0.0, 0.0, 0.0), 0, 0),
    ("M05", "B-NAME O", "B-AGE O", (0, 1, 1), (0.0, 0.0, 0.0), 0, 0),
    ("M06", "B-NAME B-NAME O", "B-NAME B-NAME O", (2, 2, 2), (1.0, 1.0, 1.0), 0, 0),
    ("M07", "O O", "O O", (0, 0, 0), (0.0, 0.0, 0.0), 0, 0),
    ("M08", "O B-NAME I-NAME", "O I-NAME I-NAME", (0, 0, 1), (0.0, 0.0, 0.0), 1, 0),
    ("M09", "B-AGE O O", "B-AGE I-NAME O", (1, 1, 1), (1.0, 1.0, 1.0), 1, 0),
]


@pytest.mark.parametrize(
    ("case_id", "gold_spec", "pred_spec", "exp_counts", "exp_scores", "exp_pred_bio", "exp_gold_bio"),
    GROUP1_CASES,
)
def test_group1_strict_iob2_fixtures_and_seqeval_parity(
    case_id: str,
    gold_spec: str,
    pred_spec: str,
    exp_counts: tuple[int, int, int],
    exp_scores: tuple[float, float, float],
    exp_pred_bio: int,
    exp_gold_bio: int,
) -> None:
    rows = _make_rows(case_id, gold_spec, pred_spec)
    original_snapshot = copy.deepcopy(rows)

    result = compute_strict_metrics(rows, ENTITY_TYPES_4)
    # Invalid BIO sequences must never be mutated in place.
    assert rows == original_snapshot
    assert result["gold_support_field"] == "gold"
    assert list(result["per_type"].keys()) == ENTITY_TYPES_4

    _assert_prf(result["micro"], exp_counts, exp_scores)

    # Micro counts equal exact sum of per-type counts across all entity_types.
    assert sum(result["per_type"][t]["correct"] for t in ENTITY_TYPES_4) == result["micro"]["correct"]
    assert sum(result["per_type"][t]["predicted"] for t in ENTITY_TYPES_4) == result["micro"]["predicted"]
    assert sum(result["per_type"][t]["gold"] for t in ENTITY_TYPES_4) == result["micro"]["gold"]

    # Direct parity against seqeval==1.2.2 strict IOB2.
    gold_seqs = [r["gold_labels"] for r in rows]
    pred_seqs = [r["pred_labels"] for r in rows]
    seq_p = precision_score(gold_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
    seq_r = recall_score(gold_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
    seq_f1 = f1_score(gold_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
    assert abs(result["micro"]["precision"] - seq_p) < 1e-12
    assert abs(result["micro"]["recall"] - seq_r) < 1e-12
    assert abs(result["micro"]["f1"] - seq_f1) < 1e-12

    # Direct invalid BIO counts on pred and gold sides.
    pred_bio = count_invalid_bio_transitions(pred_seqs)
    gold_bio = count_invalid_bio_transitions(gold_seqs)
    assert pred_bio["invalid_bio_transitions"] == exp_pred_bio
    assert pred_bio["sentences_with_invalid_bio"] == (1 if exp_pred_bio > 0 else 0)
    assert gold_bio["invalid_bio_transitions"] == exp_gold_bio
    assert gold_bio["sentences_with_invalid_bio"] == (1 if exp_gold_bio > 0 else 0)
    assert result["invalid_bio_summary"]["invalid_bio_transitions"] == exp_pred_bio
    assert result["invalid_bio_summary"]["sentences_with_invalid_bio"] == (1 if exp_pred_bio > 0 else 0)


def test_group1_m01_per_type_m06_spans_and_m10_invalid_bio_summary() -> None:
    # M01 exact per-type breakdown (including absent DATE).
    m01 = compute_strict_metrics(
        _make_rows("M01", "B-JOB I-JOB O B-AGE / O B-NAME O", "B-JOB I-JOB O O / O B-NAME B-NAME"),
        ENTITY_TYPES_4,
    )
    _assert_prf(m01["per_type"]["JOB"], (1, 1, 1), (1.0, 1.0, 1.0))
    _assert_prf(m01["per_type"]["AGE"], (0, 0, 1), (0.0, 0.0, 0.0))
    _assert_prf(m01["per_type"]["NAME"], (1, 2, 1), (0.5, 1.0, 2 / 3))
    _assert_prf(m01["per_type"]["DATE"], (0, 0, 0), (0.0, 0.0, 0.0))

    # M06 adjacent B-NAME B-NAME creates exactly two spans [0,1) and [1,2).
    assert extract_strict_iob2_entities(["B-NAME", "B-NAME", "O"]) == [
        ("NAME", 0, 1),
        ("NAME", 1, 2),
    ]

    # M10 multi-sentence invalid BIO transition counter.
    m10_seqs = _parse_sentences("I-JOB I-JOB O I-NAME / B-JOB I-AGE I-AGE O / O B-NAME O")
    m10 = count_invalid_bio_transitions(m10_seqs)
    assert m10["per_sentence_invalid_bio"] == [2, 1, 0]
    assert m10["invalid_bio_transitions"] == 3
    assert m10["sentences_with_invalid_bio"] == 2
    assert m10["total_sentences"] == 3


def test_randomized_seqeval_strict_iob2_parity_stress() -> None:
    rng = random.Random(20261205)
    for trial in range(120):
        num_sents = rng.randint(1, 5)
        rows = []
        for sid in range(num_sents):
            length = rng.randint(1, 12)
            gold = [rng.choice(VALID_LABELS_4) for _ in range(length)]
            pred = [rng.choice(VALID_LABELS_4) for _ in range(length)]
            rows.append(
                {
                    "sentence_id": sid,
                    "tokens": [f"t_{trial}_{sid}_{i}" for i in range(length)],
                    "gold_labels": gold,
                    "pred_labels": pred,
                }
            )
        ours = compute_strict_metrics(rows, ENTITY_TYPES_4)["micro"]
        g_seqs = [r["gold_labels"] for r in rows]
        p_seqs = [r["pred_labels"] for r in rows]
        assert abs(ours["precision"] - precision_score(g_seqs, p_seqs, mode="strict", scheme=IOB2, zero_division=0)) < 1e-12
        assert abs(ours["recall"] - recall_score(g_seqs, p_seqs, mode="strict", scheme=IOB2, zero_division=0)) < 1e-12
        assert abs(ours["f1"] - f1_score(g_seqs, p_seqs, mode="strict", scheme=IOB2, zero_division=0)) < 1e-12


# ---------------------------------------------------------------------------
# Group 2: Prediction JSONL validator (V01 - V12)
# ---------------------------------------------------------------------------

_V_BASE_JSONL = (
    '{"sentence_id":0,"tokens":["mot_gia","xuong_gia"],"gold_labels":["B-JOB","O"],"pred_labels":["B-JOB","O"]}\n'
    '{"sentence_id":1,"tokens":["bao_gia"],"gold_labels":["B-NAME"],"pred_labels":["B-NAME"]}\n'
    '{"sentence_id":2,"tokens":["dem_gia","trong_gia"],"gold_labels":["O","O"],"pred_labels":["O","O"]}\n'
)


def _v_base_rows_and_official() -> tuple[list[dict], list[tuple[list[str], list[str]]]]:
    rows = [
        {"sentence_id": 0, "tokens": ["mot_gia", "xuong_gia"], "gold_labels": ["B-JOB", "O"], "pred_labels": ["B-JOB", "O"]},
        {"sentence_id": 1, "tokens": ["bao_gia"], "gold_labels": ["B-NAME"], "pred_labels": ["B-NAME"]},
        {"sentence_id": 2, "tokens": ["dem_gia", "trong_gia"], "gold_labels": ["O", "O"], "pred_labels": ["O", "O"]},
    ]
    official = [(list(r["tokens"]), list(r["gold_labels"])) for r in rows]
    return rows, official


def test_group2_validator_v01_to_v12_including_file_roundtrip(tmp_path: Path) -> None:
    # V01: Read directly from UTF-8 LF JSONL file and validate in-order.
    pred_file = tmp_path / "preds_v01.jsonl"
    pred_file.write_bytes(_V_BASE_JSONL.encode("utf-8"))
    file_rows = read_prediction_rows(pred_file)
    _, official = _v_base_rows_and_official()

    v01 = validate_predictions(file_rows, official, VALID_LABELS_4, allow_reordered=False)
    assert [r["sentence_id"] for r in v01] == [0, 1, 2]
    v01_metrics = compute_strict_metrics(v01, ENTITY_TYPES_4)
    _assert_prf(v01_metrics["micro"], (2, 2, 2), (1.0, 1.0, 1.0))
    assert v01_metrics["invalid_bio_summary"]["invalid_bio_transitions"] == 0

    # V02a / V02b: JSON false / true rejected as bool (even though False == 0, True == 1).
    rows, official = _v_base_rows_and_official()
    rows[0]["sentence_id"] = False
    with pytest.raises(ValueError, match="not bool"):
        validate_predictions(rows, official, VALID_LABELS_4)

    rows, official = _v_base_rows_and_official()
    rows[1]["sentence_id"] = True
    with pytest.raises(ValueError, match="not bool"):
        validate_predictions(rows, official, VALID_LABELS_4)

    # V03: Duplicate ID 0 and missing ID 1 -> [r0, r0, r2].
    rows, official = _v_base_rows_and_official()
    with pytest.raises(ValueError, match=r"duplicate_ids=\[0\].*missing_ids=\[1\]"):
        validate_predictions([rows[0], copy.deepcopy(rows[0]), rows[2]], official, VALID_LABELS_4)

    # V04: Missing ID 1 -> [r0, r2].
    rows, official = _v_base_rows_and_official()
    with pytest.raises(ValueError, match=r"missing_ids=\[1\]"):
        validate_predictions([rows[0], rows[2]], official, VALID_LABELS_4)

    # V05a / V05b: Out-of-bounds sentence_id (-1 and 3) rejected before indexing official_rows.
    for bad_id in (-1, 3):
        rows, official = _v_base_rows_and_official()
        rows[2]["sentence_id"] = bad_id
        with pytest.raises(ValueError, match=f"sentence_id={bad_id}"):
            validate_predictions(rows, official, VALID_LABELS_4)

    # V06a / V06b: Reordered [r2, r0, r1] rejected when allow_reordered=False, aligned when True.
    rows, official = _v_base_rows_and_official()
    reordered = [rows[2], rows[0], rows[1]]
    with pytest.raises(ValueError, match="out of official order"):
        validate_predictions(reordered, official, VALID_LABELS_4, allow_reordered=False)

    v06b = validate_predictions(reordered, official, VALID_LABELS_4, allow_reordered=True)
    assert [r["sentence_id"] for r in v06b] == [0, 1, 2]
    assert compute_strict_metrics(v06b, ENTITY_TYPES_4) == v01_metrics

    # V07a / V07b / V07c: Length mismatch on each of tokens, gold_labels, pred_labels at ID 0.
    for field in ("tokens", "gold_labels", "pred_labels"):
        rows, official = _v_base_rows_and_official()
        rows[0][field] = rows[0][field][:-1]
        with pytest.raises(ValueError, match=r"sentence_id=0.*length mismatch"):
            validate_predictions(rows, official, VALID_LABELS_4)

    # V08: Modified token at ID 0 rejected.
    rows, official = _v_base_rows_and_official()
    rows[0]["tokens"][1] = "doi_gia"
    with pytest.raises(ValueError, match=r"sentence_id=0.*tokens do not match"):
        validate_predictions(rows, official, VALID_LABELS_4)

    # V09: Modified gold_labels (still in schema) at ID 0 rejected.
    rows, official = _v_base_rows_and_official()
    rows[0]["gold_labels"] = ["O", "O"]
    with pytest.raises(ValueError, match=r"sentence_id=0.*gold_labels do not match"):
        validate_predictions(rows, official, VALID_LABELS_4)

    # V10: Out-of-schema pred label "B-FIXTURE" rejected with count=1 and ID 0.
    rows, official = _v_base_rows_and_official()
    rows[0]["pred_labels"][0] = "B-FIXTURE"
    with pytest.raises(ValueError, match=r"out_of_schema_labels.*count=1.*sentence_id=0"):
        validate_predictions(rows, official, VALID_LABELS_4)

    # V11a / V11b: Non-string element (7) in tokens and scalar string "B-NAME" in pred_labels rejected.
    rows, official = _v_base_rows_and_official()
    rows[0]["tokens"][1] = 7
    with pytest.raises(ValueError, match=r"sentence_id=0.*tokens\[1\]"):
        validate_predictions(rows, official, VALID_LABELS_4)

    rows, official = _v_base_rows_and_official()
    rows[1]["pred_labels"] = "B-NAME"
    with pytest.raises(ValueError, match=r"sentence_id=1.*pred_labels.*list\[str\]"):
        validate_predictions(rows, official, VALID_LABELS_4)

    # V12: In-schema invalid BIO ["O", "I-NAME"] accepted verbatim, counted transparently, F1 stays 1.0.
    rows, official = _v_base_rows_and_official()
    rows[2]["pred_labels"] = ["O", "I-NAME"]
    v12 = validate_predictions(rows, official, VALID_LABELS_4, allow_reordered=False)
    assert v12[2]["pred_labels"] == ["O", "I-NAME"]
    v12_metrics = compute_strict_metrics(v12, ENTITY_TYPES_4)
    _assert_prf(v12_metrics["micro"], (2, 2, 2), (1.0, 1.0, 1.0))
    assert v12_metrics["invalid_bio_summary"]["invalid_bio_transitions"] == 1
    assert v12_metrics["invalid_bio_summary"]["sentences_with_invalid_bio"] == 1


# ---------------------------------------------------------------------------
# Group 3: 4-category span error analysis (E01 - E09 + combined)
# ---------------------------------------------------------------------------

GROUP3_CASES = [
    ("E01", "B-JOB I-JOB O", "B-NAME I-NAME O", (0, 1, 1), (0, 1, 0), (0, 1, 0), {"JOB": 1}, {"NAME": 1}),
    ("E02", "B-JOB I-JOB O", "O B-JOB I-JOB", (0, 1, 1), (1, 0, 0), (1, 0, 0), {"JOB": 1}, {"JOB": 1}),
    ("E03", "B-JOB I-JOB O", "O B-NAME I-NAME", (0, 1, 1), (0, 1, 0), (0, 1, 0), {"JOB": 1}, {"NAME": 1}),
    ("E04a", "B-JOB I-JOB I-JOB I-JOB", "B-JOB I-JOB B-JOB I-JOB", (0, 2, 1), (1, 0, 0), (2, 0, 0), {"JOB": 1}, {"JOB": 2}),
    ("E04b", "B-JOB I-JOB B-JOB I-JOB", "B-JOB I-JOB I-JOB I-JOB", (0, 1, 2), (2, 0, 0), (1, 0, 0), {"JOB": 2}, {"JOB": 1}),
    ("E05", "B-NAME O", "O O", (0, 0, 1), (0, 0, 1), (0, 0, 0), {"NAME": 1}, {}),
    ("E06", "O O", "O B-AGE", (0, 1, 0), (0, 0, 0), (0, 0, 1), {}, {"AGE": 1}),
    ("E07a", "B-NAME O / O O", "O O / B-NAME O", (0, 1, 1), (0, 0, 1), (0, 0, 1), {"NAME": 1}, {"NAME": 1}),
    ("E07b", "B-NAME O / B-NAME O", "B-NAME O / B-NAME O", (2, 0, 0), (0, 0, 0), (0, 0, 0), {}, {}),
    ("E08", "B-JOB I-JOB I-JOB", "B-NAME B-JOB I-JOB", (0, 2, 1), (1, 0, 0), (1, 1, 0), {"JOB": 1}, {"JOB": 1, "NAME": 1}),
    ("E09", "B-AGE O", "O B-AGE", (0, 1, 1), (0, 0, 1), (0, 0, 1), {"AGE": 1}, {"AGE": 1}),
]


@pytest.mark.parametrize(
    ("case_id", "gold_spec", "pred_spec", "exp_totals", "exp_fn", "exp_fp", "exp_fn_types", "exp_fp_types"),
    GROUP3_CASES,
)
def test_group3_span_error_analysis_e01_to_e09(
    case_id: str,
    gold_spec: str,
    pred_spec: str,
    exp_totals: tuple[int, int, int],
    exp_fn: tuple[int, int, int],
    exp_fp: tuple[int, int, int],
    exp_fn_types: dict[str, int],
    exp_fp_types: dict[str, int],
) -> None:
    rows = _make_rows(case_id, gold_spec, pred_spec)
    report = analyze_span_errors(rows, ENTITY_TYPES_4)

    assert (report["totals"]["tp"], report["totals"]["fp"], report["totals"]["fn"]) == exp_totals
    assert (
        report["fn_by_category"]["boundary_error"],
        report["fn_by_category"]["type_error"],
        report["fn_by_category"]["missed"],
    ) == exp_fn
    assert (
        report["fp_by_category"]["boundary_error"],
        report["fp_by_category"]["type_error"],
        report["fp_by_category"]["spurious"],
    ) == exp_fp

    # Mandatory partition invariants.
    assert sum(report["fn_by_category"].values()) == report["totals"]["fn"]
    assert sum(report["fp_by_category"].values()) == report["totals"]["fp"]
    assert sum(report["false_negative_by_type"].values()) == report["totals"]["fn"]
    assert sum(report["false_positive_by_type"].values()) == report["totals"]["fp"]

    # Positive per-type counts match expected exactly (absent types are 0).
    actual_pos_fn = {k: v for k, v in report["false_negative_by_type"].items() if v > 0}
    actual_pos_fp = {k: v for k, v in report["false_positive_by_type"].items() if v > 0}
    assert actual_pos_fn == exp_fn_types
    assert actual_pos_fp == exp_fp_types
    assert report["invalid_bio_summary"]["invalid_bio_transitions"] == 0
    assert report["invalid_bio_summary"]["sentences_with_invalid_bio"] == 0


def test_group3_combined_e01_to_e06_and_max_examples_cap() -> None:
    combined: list[dict] = []
    next_sid = 0
    for case_id, gold_spec, pred_spec, *_ in GROUP3_CASES[:7]:
        for row in _make_rows(case_id, gold_spec, pred_spec):
            row["sentence_id"] = next_sid
            next_sid += 1
            combined.append(row)

    report = analyze_span_errors(combined, ENTITY_TYPES_4)
    assert report["totals"] == {"tp": 0, "fp": 7, "fn": 7}
    assert report["fn_by_category"] == {"boundary_error": 4, "type_error": 2, "missed": 1}
    assert report["fp_by_category"] == {"boundary_error": 4, "type_error": 2, "spurious": 1}
    assert report["false_negative_by_type"] == {"AGE": 0, "DATE": 0, "JOB": 6, "NAME": 1}
    assert report["false_positive_by_type"] == {"AGE": 1, "DATE": 0, "JOB": 4, "NAME": 2}
    assert len(report["examples"]) == 7

    # Cap at 20 examples even when 25 error sentences are supplied (default max_examples=20).
    many_errors = [
        {
            "sentence_id": i,
            "tokens": [f"w_{i}"],
            "gold_labels": ["B-NAME"],
            "pred_labels": ["O"],
        }
        for i in range(25)
    ]
    capped = analyze_span_errors(many_errors, ENTITY_TYPES_4)
    assert capped["totals"]["fn"] == 25
    assert len(capped["examples"]) == 20


def test_t012b_f01_analyze_span_errors_hard_caps_token_examples_at_20() -> None:
    """Regression test (T012B-F01): both max_examples=20 and max_examples=21 return <= 20 examples."""
    rows_21 = [
        {
            "sentence_id": i,
            "tokens": [f"tok_{i}", "."],
            "gold_labels": ["B-NAME", "O"],
            "pred_labels": ["O", "O"],
        }
        for i in range(21)
    ]
    for requested in (20, 21, 50):
        report = analyze_span_errors(rows_21, ENTITY_TYPES_4, max_examples=requested)
        assert report["totals"] == {"tp": 0, "fp": 0, "fn": 21}
        assert report["fn_by_category"] == {"boundary_error": 0, "type_error": 0, "missed": 21}
        assert sum(report["fn_by_category"].values()) == 21
        assert len(report["examples"]) == 20
        assert all("tokens" in ex for ex in report["examples"])

    zero_cap = analyze_span_errors(rows_21, ENTITY_TYPES_4, max_examples=0)
    assert zero_cap["totals"]["fn"] == 21
    assert zero_cap["examples"] == []


# ---------------------------------------------------------------------------
# Group 4: OOV strict entity metrics using train-only vocabulary (O01 - O07)
# ---------------------------------------------------------------------------

_OOV_TOK = {"K1": "tok_quen_1", "K2": "tok_quen_2", "U": "tok_la_1"}
_OOV_TRAIN_ROWS = [
    (["tok_quen_1", "tok_quen_2"], ["O", "O"]),
]

GROUP4_CASES = [
    ("O01", "K1 U K2", "B-JOB I-JOB O", "B-JOB O O", (0, 0, 1), (0.0, 0.0, 0.0)),
    ("O02", "K1 U K2", "B-JOB O O", "B-JOB I-JOB O", (0, 1, 0), (0.0, 0.0, 0.0)),
    ("O03", "K1 U", "B-JOB I-JOB", "B-JOB I-JOB", (1, 1, 1), (1.0, 1.0, 1.0)),
    ("O04", "K1 U K2", "B-JOB I-JOB O", "O B-JOB I-JOB", (0, 1, 1), (0.0, 0.0, 0.0)),
    ("O05", "K1 U", "B-JOB I-JOB", "B-AGE I-AGE", (0, 1, 1), (0.0, 0.0, 0.0)),
    ("O06", "K1 U K2", "O B-NAME O", "O I-NAME O", (0, 0, 1), (0.0, 0.0, 0.0)),
    ("O07", "K1 K2", "B-AGE I-AGE", "B-AGE I-AGE", (0, 0, 0), (0.0, 0.0, 0.0)),
]


def _make_oov_row(sid: int, tok_spec: str, gold_spec: str, pred_spec: str) -> dict:
    return {
        "sentence_id": sid,
        "tokens": [_OOV_TOK[key] for key in tok_spec.split()],
        "gold_labels": gold_spec.split(),
        "pred_labels": pred_spec.split(),
    }


@pytest.mark.parametrize(
    ("case_id", "tok_spec", "gold_spec", "pred_spec", "exp_counts", "exp_scores"),
    GROUP4_CASES,
)
def test_group4_oov_strict_o01_to_o07(
    case_id: str,
    tok_spec: str,
    gold_spec: str,
    pred_spec: str,
    exp_counts: tuple[int, int, int],
    exp_scores: tuple[float, float, float],
) -> None:
    vocab = set(build_word_vocab(_OOV_TRAIN_ROWS))
    vocab_before = set(vocab)
    row = _make_oov_row(0, tok_spec, gold_spec, pred_spec)
    report = compute_oov_strict_metrics([row], vocab, ENTITY_TYPES_4)
    _assert_prf(report["micro"], exp_counts, exp_scores)
    # Train vocabulary must remain immutable (dev/OOV token U never added).
    assert vocab == vocab_before == {"tok_quen_1", "tok_quen_2"}


def test_group4_oov_combined_o01_to_o07() -> None:
    vocab = build_word_vocab(_OOV_TRAIN_ROWS)
    assert vocab == frozenset({"tok_quen_1", "tok_quen_2"})
    combined_rows = [
        _make_oov_row(sid, tok_spec, gold_spec, pred_spec)
        for sid, (_, tok_spec, gold_spec, pred_spec, _, _) in enumerate(GROUP4_CASES)
    ]

    report = compute_oov_strict_metrics(combined_rows, vocab, ENTITY_TYPES_4)
    _assert_prf(report["micro"], (1, 4, 5), (1 / 4, 1 / 5, 2 / 9))
    _assert_prf(report["per_type"]["JOB"], (1, 3, 4), (1 / 3, 1 / 4, 2 / 7))
    _assert_prf(report["per_type"]["AGE"], (0, 1, 0), (0.0, 0.0, 0.0))
    _assert_prf(report["per_type"]["NAME"], (0, 0, 1), (0.0, 0.0, 0.0))
    _assert_prf(report["per_type"]["DATE"], (0, 0, 0), (0.0, 0.0, 0.0))
    assert report["invalid_bio_summary"]["invalid_bio_transitions"] == 1
    assert report["invalid_bio_summary"]["sentences_with_invalid_bio"] == 1


def test_metrics_fail_fast_on_unknown_entity_type_and_bad_args() -> None:
    bad_type_row = [
        {
            "sentence_id": 0,
            "tokens": ["a"],
            "gold_labels": ["B-LOCATION"],
            "pred_labels": ["B-LOCATION"],
        }
    ]
    with pytest.raises(ValueError, match="not present in entity_types"):
        compute_strict_metrics(bad_type_row, ENTITY_TYPES_4)
    with pytest.raises(ValueError, match="not present in entity_types"):
        analyze_span_errors(bad_type_row, ENTITY_TYPES_4)
    with pytest.raises(ValueError, match="not present in entity_types"):
        compute_oov_strict_metrics(bad_type_row, {"a"}, ENTITY_TYPES_4)

    with pytest.raises(ValueError, match="bool"):
        validate_predictions(
            [{"sentence_id": 0, "tokens": ["a"], "gold_labels": ["O"], "pred_labels": ["O"]}],
            [(["a"], ["O"])],
            ["O"],
            allow_reordered="true",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="Duplicate entity type"):
        compute_strict_metrics(
            [{"sentence_id": 0, "tokens": ["a"], "gold_labels": ["O"], "pred_labels": ["O"]}],
            ["JOB", "JOB"],
        )


# ---------------------------------------------------------------------------
# Group 5: Handover publishing, provenance, crash recovery, and LF/raw SHA (H01 - H08)
# ---------------------------------------------------------------------------

_TYPES_10 = [
    "AGE",
    "DATE",
    "GENDER",
    "JOB",
    "LOCATION",
    "NAME",
    "ORGANIZATION",
    "PATIENT_ID",
    "SYMPTOM_AND_DISEASE",
    "TRANSPORTATION",
]
_FIXTURE_VINAI_REV = "fixture_vinai_rev_000000000000000000000000"
_FIXTURE_CODE_COMMIT = "6feb4b2af8beb588a34d7744c00c8ae37f1f01b4"

_H5_EXPECTED_SHAS = {
    "train": "104b009c466de826f53386c8a595ff223cf3f5233073906eb30d35c23608ade8",
    "dev": "3f756ca9ff3d7ca2b65d5473a5630ea60f07e5e4d987c15d75c616b64b522dcf",
    "test": "a41902125db8c50e1ad7b8a76d7f20455574aa95027a6fecb157b81d6c15573e",
    "r01_pred": "6c1dd99412acaf9f9438eea9d1282c5111fe23e51deaef194c02f521a106e2dc",
    "r02_pred": "d9b19d63e45c82731369bf9fe164eaf31002f43ba57327fdc50910e86a84c279",
    "r01_ckpt": "beff52fb990a0fae3850480f91e65df1cf117a98a1225b8883ef9be7159491da",
    "r02_ckpt": "06fbe3d71ad05ed0cd205a503b4cd24829150aba89dff7c16af60defea61e367",
}
_H5_GEN = {
    "r01": "r01:beff52fb990a:6c1dd99412ac",
    "r02": "r02:06fbe3d71ad0:d9b19d63e45c",
}


def _build_group5_splits(split_dir: Path) -> dict[str, Path]:
    import json as _json

    split_dir.mkdir(parents=True, exist_ok=True)
    train_lines = []
    for i, ent in enumerate(_TYPES_10):
        if ent == "GENDER":
            obj = {"words": [f"train_{i:02}_a"], "tags": ["B-GENDER"]}
        else:
            obj = {"words": [f"train_{i:02}_a", f"train_{i:02}_b"], "tags": [f"B-{ent}", f"I-{ent}"]}
        train_lines.append(_json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
    train_lines.append(_json.dumps({"words": ["train_o"], "tags": ["O"]}, ensure_ascii=False, separators=(",", ":")))

    train_p = split_dir / "train_word.json"
    dev_p = split_dir / "dev_word.json"
    test_p = split_dir / "test_word.json"

    train_p.write_bytes(("\n".join(train_lines) + "\n").encode("utf-8"))
    dev_p.write_bytes(b'{"words":["dev_a","dev_b"],"tags":["B-JOB","O"]}\n')
    test_p.write_bytes(b'{"words":["q_fixture","z_fixture"],"tags":["B-JOB","O"]}\n')

    assert sha256_file(train_p) == _H5_EXPECTED_SHAS["train"]
    assert sha256_file(dev_p) == _H5_EXPECTED_SHAS["dev"]
    assert sha256_file(test_p) == _H5_EXPECTED_SHAS["test"]
    return {"train": train_p, "dev": dev_p, "test": test_p}


def _seed_group5_run(
    root: Path,
    run_id: str,
    *,
    code_snapshot_id: str,
    config_sha256: str,
    pred_bytes: bytes,
    ckpt_bytes: bytes,
    micro_job_perfect: bool,
) -> dict[str, Path]:
    ckpt_dir = root / "checkpoints" / "phobert" / run_id
    test_dir = root / "results" / "phobert" / run_id / "test"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    best_p = ckpt_dir / "best.pt"
    best_p.write_bytes(ckpt_bytes)
    ckpt_sha = sha256_file(best_p)

    preds_p = test_dir / "predictions.jsonl"
    preds_p.write_bytes(pred_bytes)
    pred_sha = sha256_canonical_lf(preds_p)

    gen_id = f"{run_id}:{ckpt_sha[:12]}:{pred_sha[:12]}"
    per_type = {
        ent: {"precision": 0.0, "recall": 0.0, "f1": 0.0, "correct": 0, "predicted": 0, "gold": 0}
        for ent in _TYPES_10
    }
    if micro_job_perfect:
        score_block = {"precision": 1.0, "recall": 1.0, "f1": 1.0, "correct": 1, "predicted": 1, "gold": 1}
    else:
        score_block = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "correct": 0, "predicted": 0, "gold": 1}
    per_type["JOB"] = dict(score_block)

    save_json(
        ckpt_dir / "training_summary.json",
        {
            "run_id": run_id,
            "code_snapshot_id": code_snapshot_id,
            "config_sha256": config_sha256,
            "code_commit": _FIXTURE_CODE_COMMIT,
            "precision": "fp16",
            "global_optimizer_steps": 12,
            "amp_skipped_steps": 1,
            "resumed_from_epoch": None,
            "hardware_changed": False,
            "train_split_sha256": _H5_EXPECTED_SHAS["train"],
            "dev_split_sha256": _H5_EXPECTED_SHAS["dev"],
            "trainable_parameters": 1000,
            "training_environment": {
                "python_version": "3.11.9",
                "torch_version": "2.11.0+cu130",
                "transformers_version": "4.57.6",
                "device_type": "cuda",
                "gpu_name": "Tesla T4",
                "precision": "fp16",
            },
        },
    )
    save_json(
        ckpt_dir / "validation_metrics.json",
        {
            "run_id": run_id,
            "code_snapshot_id": code_snapshot_id,
            "config_sha256": config_sha256,
            "best_epoch": 1,
            "best_dev_f1": 0.75,
        },
    )
    source_metrics_p = test_dir / "metrics.json"
    save_json(
        source_metrics_p,
        {
            "model_id": "phobert_base_v1_linear_seed42",
            "config_id": "default",
            "run_id": run_id,
            "code_snapshot_id": code_snapshot_id,
            "config_sha256": config_sha256,
            "dataset": "PhoNER_COVID19",
            "dataset_level": "word",
            "split": "official test",
            "sentences": 1,
            "gold_support_field": "gold",
            "evaluation_protocol": "entity_level_strict_iob2_micro_f1",
            "micro": dict(score_block),
            "per_type": per_type,
            "invalid_bio_summary": {
                "invalid_bio_transitions": 0,
                "sentences_with_invalid_bio": 0,
                "total_sentences": 1,
            },
            "checkpoint_sha256": ckpt_sha,
            "test_split_sha256": _H5_EXPECTED_SHAS["test"],
            "predictions_sha256": pred_sha,
            "publish_generation_id": gen_id,
            "source_metrics_path": f"results/phobert/{run_id}/test/metrics.json",
            "predictions_path": f"results/phobert/{run_id}/test/predictions.jsonl",
            "evaluation_environment": {
                "python_version": "3.11.10",
                "torch_version": "2.15.0+cpu",
                "transformers_version": "4.57.6",
                "device_type": "cpu",
                "gpu_name": None,
            },
        },
    )
    lock_p = ckpt_dir / "official_lock.json"
    save_json(
        lock_p,
        {
            "locked_run_id": run_id,
            "locked_checkpoint_path": f"checkpoints/phobert/{run_id}/best.pt",
            "locked_checkpoint_sha256": ckpt_sha,
            "locked_official_test_sha256": _H5_EXPECTED_SHAS["test"],
            "vinai_source_revision": _FIXTURE_VINAI_REV,
        },
    )
    return {
        "best": best_p,
        "predictions": preds_p,
        "source_metrics": source_metrics_p,
        "lock": lock_p,
        "validation_metrics": ckpt_dir / "validation_metrics.json",
    }


def _select_group5_run(root: Path, run_id: str, ckpt_sha: str) -> Path:
    lock_rel = f"checkpoints/phobert/{run_id}/official_lock.json"
    lock_p = root / lock_rel
    sel_p = root / "checkpoints" / "phobert" / "official_test_selection.json"
    save_json(
        sel_p,
        {
            "selected_run_id": run_id,
            "approved_official_lock_path": lock_rel,
            "approved_official_lock_sha256": sha256_canonical_lf(lock_p),
            "approved_checkpoint_sha256": ckpt_sha,
            "approved_official_test_sha256": _H5_EXPECTED_SHAS["test"],
            "vinai_source_revision": _FIXTURE_VINAI_REV,
        },
    )
    return sel_p


def _stub_ckpt_loader(meta_by_run: dict[str, dict]) -> callable:
    def _loader(best_path: Path) -> dict:
        run_id = best_path.parent.name
        return dict(meta_by_run[run_id])

    return _loader


def _init_project_root_marker(root: Path) -> None:
    (root / "configs" / "phobert").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname='fixture'\n", encoding="utf-8")
    (root / "configs" / "phobert" / "default.yaml").write_text("seed: 42\n", encoding="utf-8")


def test_group5_handover_h01_to_h08(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root_p = tmp_path / "proj_P"
    root_x = tmp_path / "artifacts_X"
    _init_project_root_marker(root_p)
    splits = _build_group5_splits(tmp_path / "splits")

    r01_pred_bytes = b'{"sentence_id":0,"tokens":["q_fixture","z_fixture"],"gold_labels":["B-JOB","O"],"pred_labels":["B-JOB","O"]}\n'
    r02_pred_bytes = b'{"sentence_id":0,"tokens":["q_fixture","z_fixture"],"gold_labels":["B-JOB","O"],"pred_labels":["O","O"]}\n'
    r01_ckpt_bytes = b"fixture-best-r01\r\nv1\n"
    r02_ckpt_bytes = b"fixture-best-r02\r\nv1\n"

    meta_by_run = {
        "r01": {
            "run_id": "r01",
            "code_snapshot_id": "a" * 64,
            "config_sha256": "c" * 64,
            "trainable_parameters": 1000,
            "best_epoch": 1,
            "model_config": {
                "pretrained_model_name": "vinai/phobert-base",
                "pretrained_revision": "01daacda68afe13d83023d16ec647239e344a1e6",
                "tokenizer_class": "PhobertTokenizer",
                "license": "MIT",
                "max_length": 256,
                "doc_stride": 64,
                "allow_oversized_word_truncation": False,
            },
            "train_config": {"seed": 42},
        },
        "r02": {
            "run_id": "r02",
            "code_snapshot_id": "b" * 64,
            "config_sha256": "d" * 64,
            "trainable_parameters": 1000,
            "best_epoch": 1,
            "model_config": {
                "pretrained_model_name": "vinai/phobert-base",
                "pretrained_revision": "01daacda68afe13d83023d16ec647239e344a1e6",
                "tokenizer_class": "PhobertTokenizer",
                "license": "MIT",
                "max_length": 256,
                "doc_stride": 64,
                "allow_oversized_word_truncation": False,
            },
            "train_config": {"seed": 42},
        },
    }
    pinned_splits = {k: _H5_EXPECTED_SHAS[k] for k in ("train", "dev", "test")}
    ckpt_loader = _stub_ckpt_loader(meta_by_run)

    # --- H01: Publish on default root P twice (idempotent byte-exact mirror & generation ID) ---
    monkeypatch.setenv("NER_PROJECT_ROOT", str(root_p))
    monkeypatch.delenv("NER_ARTIFACT_ROOT", raising=False)
    assert artifact_root() == root_p.resolve()

    r01_files = _seed_group5_run(
        root_p,
        "r01",
        code_snapshot_id="a" * 64,
        config_sha256="c" * 64,
        pred_bytes=r01_pred_bytes,
        ckpt_bytes=r01_ckpt_bytes,
        micro_job_perfect=True,
    )
    _select_group5_run(root_p, "r01", _H5_EXPECTED_SHAS["r01_ckpt"])
    source_bytes_r01 = r01_files["source_metrics"].read_bytes()
    source_sha_r01 = sha256_canonical_lf(r01_files["source_metrics"])

    res1 = build_handover_artifacts(
        "r01",
        artifact_root(),
        splits,
        pinned_split_sha256=pinned_splits,
        pinned_vinai_revision=_FIXTURE_VINAI_REV,
        checkpoint_metadata_loader=ckpt_loader,
    )
    res2 = build_handover_artifacts(
        "r01",
        artifact_root(),
        splits,
        pinned_split_sha256=pinned_splits,
        pinned_vinai_revision=_FIXTURE_VINAI_REV,
        checkpoint_metadata_loader=ckpt_loader,
    )
    handover_p = root_p / "handover" / "phobert"
    assert not list(handover_p.glob("*.tmp"))
    assert (handover_p / "metrics.json").read_bytes() == source_bytes_r01
    assert sha256_canonical_lf(handover_p / "metrics.json") == source_sha_r01
    assert res1["publish_generation_id"] == res2["publish_generation_id"] == _H5_GEN["r01"]
    manifest_g1 = res2["manifest"]
    assert manifest_g1["paths_relative_to"] == "project root"
    assert manifest_g1["test_sentences"] == 1
    assert manifest_g1["verified_environment"]["code_commit"] == _FIXTURE_CODE_COMMIT
    assert manifest_g1["verified_environment"]["training_environment"]["python_version"] == "3.11.9"
    assert manifest_g1["verified_environment"]["training_environment"]["precision"] == "fp16"
    assert manifest_g1["verified_environment"]["evaluation_environment"]["python_version"] == "3.11.10"
    model_g1 = manifest_g1["models"][0]
    assert model_g1["precision"] == "fp16"
    assert model_g1["global_optimizer_steps"] == 12
    assert model_g1["amp_skipped_steps"] == 1
    assert model_g1["resumed_from_epoch"] is None
    assert model_g1["hardware_changed"] is False
    assert model_g1["metrics_sha256"] == model_g1["source_metrics_sha256"] == source_sha_r01
    assert model_g1["predictions_sha256"] == _H5_EXPECTED_SHAS["r01_pred"]
    assert model_g1["checkpoint_sha256"] == _H5_EXPECTED_SHAS["r01_ckpt"]
    # Zero synthetic tokens leaked into handover pair.
    combined_handover_text = (
        (handover_p / "metrics.json").read_text(encoding="utf-8")
        + (handover_p / "manifest.json").read_text(encoding="utf-8")
    )
    for forbidden in ("q_fixture", "z_fixture", "dev_a", "train_00_a"):
        assert forbidden not in combined_handover_text
    verify_published_handover(handover_p, root_p)
    loaded_m, loaded_mf = load_verified_handover_pair(handover_p, root_p)
    assert loaded_m["publish_generation_id"] == _H5_GEN["r01"]
    assert loaded_mf["models"][0]["publish_generation_id"] == _H5_GEN["r01"]

    # Snapshot G1 bytes on P for preservation assertions in H02-H05.
    g1_metrics_bytes = (handover_p / "metrics.json").read_bytes()
    g1_manifest_bytes = (handover_p / "manifest.json").read_bytes()

    # --- H02: Relocated NER_ARTIFACT_ROOT=X preserves sentinel & handover under P ---
    sentinel_p = handover_p / "sentinel.txt"
    sentinel_p.write_bytes(b"keep-me-intact\n")
    monkeypatch.setenv("NER_ARTIFACT_ROOT", str(root_x))
    assert artifact_root() == root_x.resolve()

    r01_x_files = _seed_group5_run(
        root_x,
        "r01",
        code_snapshot_id="a" * 64,
        config_sha256="c" * 64,
        pred_bytes=r01_pred_bytes,
        ckpt_bytes=r01_ckpt_bytes,
        micro_job_perfect=True,
    )
    _select_group5_run(root_x, "r01", _H5_EXPECTED_SHAS["r01_ckpt"])
    res_x = build_handover_artifacts(
        "r01",
        artifact_root(),
        splits,
        pinned_split_sha256=pinned_splits,
        pinned_vinai_revision=_FIXTURE_VINAI_REV,
        checkpoint_metadata_loader=ckpt_loader,
    )
    assert res_x["publish_generation_id"] == _H5_GEN["r01"]
    assert (root_x / "handover" / "phobert" / "metrics.json").read_bytes() == r01_x_files["source_metrics"].read_bytes()
    assert str(root_x.resolve()) not in (root_x / "handover" / "phobert" / "manifest.json").read_text(encoding="utf-8")
    assert sentinel_p.read_bytes() == b"keep-me-intact\n"
    assert (handover_p / "metrics.json").read_bytes() == g1_metrics_bytes
    assert (handover_p / "manifest.json").read_bytes() == g1_manifest_bytes
    sentinel_p.unlink()

    # Switch back to root P for H03-H08.
    monkeypatch.delenv("NER_ARTIFACT_ROOT", raising=False)

    # --- H03: Mixed provenance (r02 with r01 validation_metrics.json) rejected, G1 intact ---
    r02_files = _seed_group5_run(
        root_p,
        "r02",
        code_snapshot_id="b" * 64,
        config_sha256="d" * 64,
        pred_bytes=r02_pred_bytes,
        ckpt_bytes=r02_ckpt_bytes,
        micro_job_perfect=False,
    )
    _select_group5_run(root_p, "r02", _H5_EXPECTED_SHAS["r02_ckpt"])
    r02_val_backup = r02_files["validation_metrics"].read_bytes()
    r02_files["validation_metrics"].write_bytes(r01_files["validation_metrics"].read_bytes())
    with pytest.raises(ValueError, match="Provenance"):
        build_handover_artifacts(
            "r02",
            root_p,
            splits,
            pinned_split_sha256=pinned_splits,
            pinned_vinai_revision=_FIXTURE_VINAI_REV,
            checkpoint_metadata_loader=ckpt_loader,
        )
    assert (handover_p / "metrics.json").read_bytes() == g1_metrics_bytes
    assert (handover_p / "manifest.json").read_bytes() == g1_manifest_bytes
    assert not list(handover_p.glob("*.tmp"))
    r02_files["validation_metrics"].write_bytes(r02_val_backup)

    # --- H04: Swapped predictions.jsonl on same split (r02 bytes placed in r01) rejected ---
    _select_group5_run(root_p, "r01", _H5_EXPECTED_SHAS["r01_ckpt"])
    r01_files["predictions"].write_bytes(r02_pred_bytes)
    with pytest.raises(ValueError, match="predictions.jsonl canonical LF SHA-256 mismatch"):
        build_handover_artifacts(
            "r01",
            root_p,
            splits,
            pinned_split_sha256=pinned_splits,
            pinned_vinai_revision=_FIXTURE_VINAI_REV,
            checkpoint_metadata_loader=ckpt_loader,
        )
    assert (handover_p / "metrics.json").read_bytes() == g1_metrics_bytes
    assert (handover_p / "manifest.json").read_bytes() == g1_manifest_bytes
    assert not list(handover_p.glob("*.tmp"))
    r01_files["predictions"].write_bytes(r01_pred_bytes)

    # --- H05: Staging failure (corrupted 1 byte of staged metrics tmp) preserves G1 & cleans tmp ---
    _select_group5_run(root_p, "r02", _H5_EXPECTED_SHAS["r02_ckpt"])
    r02_source_bytes = r02_files["source_metrics"].read_bytes()

    def _corrupt_staged_metrics(metrics_tmp: Path, _manifest_tmp: Path) -> None:
        raw = bytearray(metrics_tmp.read_bytes())
        raw[0] = ord(" ")
        metrics_tmp.write_bytes(bytes(raw))

    with pytest.raises(ValueError, match="Staged metrics.json bytes differ"):
        build_handover_artifacts(
            "r02",
            root_p,
            splits,
            pinned_split_sha256=pinned_splits,
            pinned_vinai_revision=_FIXTURE_VINAI_REV,
            checkpoint_metadata_loader=ckpt_loader,
            post_stage_hook=_corrupt_staged_metrics,
        )
    assert (handover_p / "metrics.json").read_bytes() == g1_metrics_bytes
    assert (handover_p / "manifest.json").read_bytes() == g1_manifest_bytes
    assert not list(handover_p.glob("*.tmp"))
    assert r02_files["source_metrics"].read_bytes() == r02_source_bytes

    # --- H06: Interrupted between 2 os.replace calls (manifest G2, mirror G1, stale .tmp) ---
    res_g2 = build_handover_artifacts(
        "r02",
        root_p,
        splits,
        pinned_split_sha256=pinned_splits,
        pinned_vinai_revision=_FIXTURE_VINAI_REV,
        checkpoint_metadata_loader=ckpt_loader,
    )
    assert res_g2["publish_generation_id"] == _H5_GEN["r02"]
    g2_manifest_bytes = (handover_p / "manifest.json").read_bytes()

    # Roll mirror back to G1 while manifest stays G2, and plant stale .tmp file.
    (handover_p / "metrics.json").write_bytes(g1_metrics_bytes)
    stale_tmp = handover_p / ".metrics.json.99999.stale.tmp"
    stale_tmp.write_bytes(b"stale")

    with pytest.raises(ValueError):
        verify_published_handover(handover_p, root_p)
    with pytest.raises(ValueError, match="INCOMPLETE_PUBLISH"):
        load_verified_handover_pair(handover_p, root_p, allow_source_fallback=False)

    # allow_source_fallback=True returns verified G2 from immutable source without modifying disk.
    fb_metrics, fb_manifest = load_verified_handover_pair(handover_p, root_p, allow_source_fallback=True)
    assert fb_metrics["publish_generation_id"] == _H5_GEN["r02"]
    assert fb_manifest["models"][0]["publish_generation_id"] == _H5_GEN["r02"]
    assert (handover_p / "metrics.json").read_bytes() == g1_metrics_bytes  # disk untouched!

    # If source fallback itself is tampered, both fallback reader and recovery must reject.
    tampered_source = r02_source_bytes.replace(b'"default"', b'"tamperd"')
    r02_files["source_metrics"].write_bytes(tampered_source)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_handover_pair(handover_p, root_p, allow_source_fallback=True)
    with pytest.raises(ValueError, match="tampered"):
        recover_handover_publish(handover_p, root_p)
    r02_files["source_metrics"].write_bytes(r02_source_bytes)

    # Recover cleanly: preserves manifest G2 bytes, restores mirror to source G2, removes stale .tmp.
    rec_metrics, rec_manifest = recover_handover_publish(handover_p, root_p)
    assert rec_metrics["publish_generation_id"] == _H5_GEN["r02"]
    assert rec_manifest["models"][0]["publish_generation_id"] == _H5_GEN["r02"]
    assert (handover_p / "manifest.json").read_bytes() == g2_manifest_bytes
    assert (handover_p / "metrics.json").read_bytes() == r02_source_bytes
    assert not list(handover_p.glob("*.tmp"))
    verify_published_handover(handover_p, root_p)
    assert load_verified_handover_pair(handover_p, root_p)[0]["publish_generation_id"] == _H5_GEN["r02"]

    # --- H07: Post-publish verifier failure (mirror corrupted after both replaces) -> RuntimeError ---
    def _corrupt_mirror_after_replace(h_dir: Path) -> None:
        raw = bytearray((h_dir / "metrics.json").read_bytes())
        raw[-2] = ord(" ")
        (h_dir / "metrics.json").write_bytes(bytes(raw))

    with pytest.raises(RuntimeError, match="Post-publish handover verification failed"):
        build_handover_artifacts(
            "r02",
            root_p,
            splits,
            pinned_split_sha256=pinned_splits,
            pinned_vinai_revision=_FIXTURE_VINAI_REV,
            checkpoint_metadata_loader=ckpt_loader,
            post_replace_hook=_corrupt_mirror_after_replace,
        )
    with pytest.raises(ValueError):
        verify_published_handover(handover_p, root_p)
    with pytest.raises(ValueError, match="INCOMPLETE_PUBLISH"):
        load_verified_handover_pair(handover_p, root_p, allow_source_fallback=False)

    # --- H08: LF vs raw SHA-256 distinction on test split, binary checkpoint, and predictions ---
    _select_group5_run(root_p, "r01", _H5_EXPECTED_SHAS["r01_ckpt"])
    orig_test_bytes = splits["test"].read_bytes()
    crlf_test_bytes = orig_test_bytes.replace(b"\n", b"\r\n")
    splits["test"].write_bytes(crlf_test_bytes)
    assert sha256_file(splits["test"]) == "78b862fd396ede1b631116a73c624ba2eafb039a4e347fb42f9965d42fa9e6d7"
    with pytest.raises(ValueError, match="Test split raw SHA-256 mismatch"):
        build_handover_artifacts(
            "r01",
            root_p,
            splits,
            pinned_split_sha256=pinned_splits,
            pinned_vinai_revision=_FIXTURE_VINAI_REV,
            checkpoint_metadata_loader=ckpt_loader,
        )
    splits["test"].write_bytes(orig_test_bytes)

    lf_ckpt_bytes = r01_ckpt_bytes.replace(b"\r\n", b"\n")
    r01_files["best"].write_bytes(lf_ckpt_bytes)
    assert sha256_file(r01_files["best"]) == "09207a449fd627d22fa5d58cd8675c1dadcd9ab61d44153aa25f038f4f376d8f"
    with pytest.raises(ValueError, match="Checkpoint raw SHA-256 mismatch"):
        build_handover_artifacts(
            "r01",
            root_p,
            splits,
            pinned_split_sha256=pinned_splits,
            pinned_vinai_revision=_FIXTURE_VINAI_REV,
            checkpoint_metadata_loader=ckpt_loader,
        )
    r01_files["best"].write_bytes(r01_ckpt_bytes)

    crlf_pred_bytes = r01_pred_bytes.replace(b"\n", b"\r\n")
    r01_files["predictions"].write_bytes(crlf_pred_bytes)
    assert sha256_file(r01_files["predictions"]) == "5183e989dd9cd9cacb73b749b4da5bf550fb2dc0ef5d25b28baefdbdca8ba4ca"
    assert sha256_canonical_lf(r01_files["predictions"]) == _H5_EXPECTED_SHAS["r01_pred"]
    res_h08 = build_handover_artifacts(
        "r01",
        root_p,
        splits,
        pinned_split_sha256=pinned_splits,
        pinned_vinai_revision=_FIXTURE_VINAI_REV,
        checkpoint_metadata_loader=ckpt_loader,
    )
    assert res_h08["publish_generation_id"] == _H5_GEN["r01"]
    # Normal JSONL writer always produces strict UTF-8 LF (no CR bytes).
    fresh_jsonl = tmp_path / "fresh_lf.jsonl"
    save_jsonl(fresh_jsonl, read_prediction_rows(r01_files["predictions"]))
    assert b"\r" not in fresh_jsonl.read_bytes()


def test_t013_f03_f04_f10_handover_verifier_refs_io_cleanup_and_precision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression tests for T013-F03 (checkpoint/predictions refs), T013-F04 (fsync/write cleanup),
    and T013-F10 (precision & resume metadata in handover manifest).
    """
    import json
    import os
    from ner.models.phobert import evaluate as eval_mod

    root = tmp_path / "proj"
    _init_project_root_marker(root)
    splits = _build_group5_splits(tmp_path / "splits")
    pinned_splits = {k: _H5_EXPECTED_SHAS[k] for k in ("train", "dev", "test")}

    r01_pred_bytes = b'{"sentence_id":0,"tokens":["q_fixture","z_fixture"],"gold_labels":["B-JOB","O"],"pred_labels":["B-JOB","O"]}\n'
    r02_pred_bytes = b'{"sentence_id":0,"tokens":["q_fixture","z_fixture"],"gold_labels":["B-JOB","O"],"pred_labels":["O","O"]}\n'
    r01_ckpt_bytes = b"fixture-best-r01\r\nv1\n"
    r02_ckpt_bytes = b"fixture-best-r02\r\nv1\n"

    meta_by_run = {
        "r01": {
            "run_id": "r01",
            "code_snapshot_id": "a" * 64,
            "config_sha256": "c" * 64,
            "trainable_parameters": 1000,
            "best_epoch": 1,
            "model_config": {
                "pretrained_model_name": "vinai/phobert-base",
                "pretrained_revision": "01daacda68afe13d83023d16ec647239e344a1e6",
                "tokenizer_class": "PhobertTokenizer",
                "license": "MIT",
                "max_length": 256,
                "doc_stride": 64,
                "allow_oversized_word_truncation": False,
            },
            "train_config": {"seed": 42},
        },
        "r02": {
            "run_id": "r02",
            "code_snapshot_id": "b" * 64,
            "config_sha256": "d" * 64,
            "trainable_parameters": 1000,
            "best_epoch": 2,
            "model_config": {
                "pretrained_model_name": "vinai/phobert-base",
                "pretrained_revision": "01daacda68afe13d83023d16ec647239e344a1e6",
                "tokenizer_class": "PhobertTokenizer",
                "license": "MIT",
                "max_length": 256,
                "doc_stride": 64,
                "allow_oversized_word_truncation": False,
            },
            "train_config": {"seed": 42},
        },
    }
    ckpt_loader = _stub_ckpt_loader(meta_by_run)
    r01_files = _seed_group5_run(
        root,
        "r01",
        code_snapshot_id="a" * 64,
        config_sha256="c" * 64,
        pred_bytes=r01_pred_bytes,
        ckpt_bytes=r01_ckpt_bytes,
        micro_job_perfect=True,
    )
    _select_group5_run(root, "r01", _H5_EXPECTED_SHAS["r01_ckpt"])
    build_handover_artifacts(
        "r01",
        root,
        splits,
        pinned_split_sha256=pinned_splits,
        pinned_vinai_revision=_FIXTURE_VINAI_REV,
        checkpoint_metadata_loader=ckpt_loader,
    )
    h_dir = root / "handover" / "phobert"
    g1_metrics = (h_dir / "metrics.json").read_bytes()
    g1_manifest = (h_dir / "manifest.json").read_bytes()

    # Seed r02 with resumed_from_epoch=1 and precision="fp32".
    _seed_group5_run(
        root,
        "r02",
        code_snapshot_id="b" * 64,
        config_sha256="d" * 64,
        pred_bytes=r02_pred_bytes,
        ckpt_bytes=r02_ckpt_bytes,
        micro_job_perfect=False,
    )
    r02_summary_p = root / "checkpoints" / "phobert" / "r02" / "training_summary.json"
    r02_summary = json.loads(r02_summary_p.read_text(encoding="utf-8"))
    r02_summary["precision"] = "fp32"
    r02_summary["training_environment"]["precision"] = "fp32"
    r02_summary["resumed_from_epoch"] = 1
    r02_summary["hardware_changed"] = True
    save_json(r02_summary_p, r02_summary)
    _select_group5_run(root, "r02", _H5_EXPECTED_SHAS["r02_ckpt"])

    # T013-F03 (a): Staged manifest pointing checkpoint_path to missing file -> rejected pre-commit!
    def _tamper_missing_ckpt(_m_tmp: Path, mf_tmp: Path) -> None:
        mf = json.loads(mf_tmp.read_text(encoding="utf-8"))
        mf["models"][0]["checkpoint_path"] = "checkpoints/phobert/r02/missing_best.pt"
        mf_tmp.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Referenced checkpoint file missing"):
        build_handover_artifacts(
            "r02",
            root,
            splits,
            pinned_split_sha256=pinned_splits,
            pinned_vinai_revision=_FIXTURE_VINAI_REV,
            checkpoint_metadata_loader=ckpt_loader,
            post_stage_hook=_tamper_missing_ckpt,
        )
    assert (h_dir / "metrics.json").read_bytes() == g1_metrics
    assert (h_dir / "manifest.json").read_bytes() == g1_manifest
    assert list(h_dir.glob("*.tmp")) == []

    # T013-F03 (b): Staged manifest with altered checkpoint_sha256 (even with matching gen_id) -> rejected!
    def _tamper_bad_ckpt_sha(_m_tmp: Path, mf_tmp: Path) -> None:
        mf = json.loads(mf_tmp.read_text(encoding="utf-8"))
        bad_sha = "9" * 64
        mf["models"][0]["checkpoint_sha256"] = bad_sha
        mf_tmp.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        build_handover_artifacts(
            "r02",
            root,
            splits,
            pinned_split_sha256=pinned_splits,
            pinned_vinai_revision=_FIXTURE_VINAI_REV,
            checkpoint_metadata_loader=ckpt_loader,
            post_stage_hook=_tamper_bad_ckpt_sha,
        )
    assert (h_dir / "metrics.json").read_bytes() == g1_metrics
    assert (h_dir / "manifest.json").read_bytes() == g1_manifest
    assert list(h_dir.glob("*.tmp")) == []

    # T013-F03 (c): Post-stage hook corrupting actual checkpoint file on disk -> raw SHA mismatch pre-commit!
    r02_best_p = root / "checkpoints" / "phobert" / "r02" / "best.pt"

    def _mutate_ckpt_on_disk(_m_tmp: Path, _mf_tmp: Path) -> None:
        r02_best_p.write_bytes(b"tampered-ckpt-bytes\n")

    with pytest.raises(ValueError, match="Referenced checkpoint raw SHA-256 mismatch"):
        build_handover_artifacts(
            "r02",
            root,
            splits,
            pinned_split_sha256=pinned_splits,
            pinned_vinai_revision=_FIXTURE_VINAI_REV,
            checkpoint_metadata_loader=ckpt_loader,
            post_stage_hook=_mutate_ckpt_on_disk,
        )
    r02_best_p.write_bytes(r02_ckpt_bytes)
    assert (h_dir / "metrics.json").read_bytes() == g1_metrics
    assert (h_dir / "manifest.json").read_bytes() == g1_manifest
    assert list(h_dir.glob("*.tmp")) == []

    # T013-F03 (d): Staged manifest pointing predictions_path to missing file -> rejected pre-commit!
    def _tamper_missing_preds(_m_tmp: Path, mf_tmp: Path) -> None:
        mf = json.loads(mf_tmp.read_text(encoding="utf-8"))
        mf["models"][0]["predictions_path"] = "results/phobert/r02/test/no_such_preds.jsonl"
        mf_tmp.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Referenced predictions file missing"):
        build_handover_artifacts(
            "r02",
            root,
            splits,
            pinned_split_sha256=pinned_splits,
            pinned_vinai_revision=_FIXTURE_VINAI_REV,
            checkpoint_metadata_loader=ckpt_loader,
            post_stage_hook=_tamper_missing_preds,
        )
    assert (h_dir / "metrics.json").read_bytes() == g1_metrics
    assert (h_dir / "manifest.json").read_bytes() == g1_manifest
    assert list(h_dir.glob("*.tmp")) == []

    # T013-F03 (e): verify_published_handover also detects missing/tampered checkpoint on G1!
    r01_files["best"].write_bytes(b"corrupted-after-publish\n")
    with pytest.raises(ValueError, match="Referenced checkpoint raw SHA-256 mismatch"):
        verify_published_handover(h_dir, root)
    r01_files["best"].write_bytes(r01_ckpt_bytes)
    verify_published_handover(h_dir, root)

    # T013-F04 (a): OSError on the 2nd os.fsync (manifest temp file) leaves G1 intact and ZERO .tmp files!
    real_fsync = os.fsync
    fsync_calls = {"n": 0}

    def _fail_second_fsync(fd: int) -> None:
        fsync_calls["n"] += 1
        if fsync_calls["n"] == 2:
            raise OSError("simulated fsync error on manifest staging")
        real_fsync(fd)

    monkeypatch.setattr(eval_mod.os, "fsync", _fail_second_fsync)
    with pytest.raises(OSError, match="simulated fsync error"):
        build_handover_artifacts(
            "r02",
            root,
            splits,
            pinned_split_sha256=pinned_splits,
            pinned_vinai_revision=_FIXTURE_VINAI_REV,
            checkpoint_metadata_loader=ckpt_loader,
        )
    monkeypatch.setattr(eval_mod.os, "fsync", real_fsync)
    assert (h_dir / "metrics.json").read_bytes() == g1_metrics
    assert (h_dir / "manifest.json").read_bytes() == g1_manifest
    assert list(h_dir.glob("*.tmp")) == []

    # T013-F04 (b): Direct helper write/flush failure removes temp file before re-raising.
    tmp_dir = tmp_path / "io_fail"

    class _FailingHandle:
        def __init__(self, inner) -> None:
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

        def write(self, data: bytes) -> int:
            self._inner.write(data[:1])
            raise OSError("simulated write failure")

    orig_open = Path.open

    def _patched_open(self: Path, *args, **kwargs):
        handle = orig_open(self, *args, **kwargs)
        if self.parent == tmp_dir and self.name.endswith(".tmp"):
            return _FailingHandle(handle)
        return handle

    monkeypatch.setattr(Path, "open", _patched_open)
    with pytest.raises(OSError, match="simulated write failure"):
        eval_mod._write_temp_file_bytes(tmp_dir, "manifest.json", b"payload")
    monkeypatch.setattr(Path, "open", orig_open)
    assert list(tmp_dir.glob("*.tmp")) == []

    # T013-F10: Missing precision in training_summary.json is rejected; valid precision + resumed_from_epoch propagate.
    no_prec = dict(r02_summary)
    no_prec.pop("precision")
    no_prec["training_environment"] = {
        k: v for k, v in r02_summary["training_environment"].items() if k != "precision"
    }
    save_json(r02_summary_p, no_prec)
    with pytest.raises(ValueError, match="precision"):
        build_handover_artifacts(
            "r02",
            root,
            splits,
            pinned_split_sha256=pinned_splits,
            pinned_vinai_revision=_FIXTURE_VINAI_REV,
            checkpoint_metadata_loader=ckpt_loader,
        )
    assert (h_dir / "manifest.json").read_bytes() == g1_manifest

    save_json(r02_summary_p, r02_summary)
    published_r02 = build_handover_artifacts(
        "r02",
        root,
        splits,
        pinned_split_sha256=pinned_splits,
        pinned_vinai_revision=_FIXTURE_VINAI_REV,
        checkpoint_metadata_loader=ckpt_loader,
    )
    mf_r02 = published_r02["manifest"]
    assert mf_r02["verified_environment"]["training_environment"]["precision"] == "fp32"
    assert mf_r02["models"][0]["precision"] == "fp32"
    assert mf_r02["models"][0]["resumed_from_epoch"] == 1
    assert mf_r02["models"][0]["hardware_changed"] is True
    assert mf_r02["models"][0]["global_optimizer_steps"] == 12
    assert mf_r02["models"][0]["amp_skipped_steps"] == 1
