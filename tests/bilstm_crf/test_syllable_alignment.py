"""Unit tests for syllable-level BiLSTM-CRF config and common-coordinate projection."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ner.models.bilstm_crf.syllable_eval import evaluate_word_vs_syllable, project_word_labels_to_syllable
from ner.models.bilstm_crf.trainer import prepare_data


def test_project_word_labels_to_syllable_exact():
    word_tokens = ["Bệnh_nhân", "ở", "Bệnh_viện", "Bạch_Mai", "."]
    word_labels = ["O", "O", "B-ORGANIZATION", "I-ORGANIZATION", "O"]
    syl_tokens = ["Bệnh", "nhân", "ở", "Bệnh", "viện", "Bạch", "Mai", "."]
    proj, ok = project_word_labels_to_syllable(word_tokens, word_labels, syl_tokens)
    assert ok is True
    assert proj == [
        "O",
        "O",
        "O",
        "B-ORGANIZATION",
        "I-ORGANIZATION",
        "I-ORGANIZATION",
        "I-ORGANIZATION",
        "O",
    ]


def test_project_word_labels_to_syllable_detects_mismatch():
    proj, ok = project_word_labels_to_syllable(
        ["Hà_Nội"], ["B-LOCATION"], ["Hà", "Nộii"]
    )
    assert ok is False
    assert proj == ["B-LOCATION", "I-LOCATION"]


def test_syllable_config_loads_syllable_split(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    row = {"words": ["Bệnh", "viện", "Bạch", "Mai", "."], "tags": ["B-ORGANIZATION", "I-ORGANIZATION", "I-ORGANIZATION", "I-ORGANIZATION", "O"]}
    for name in ("train_syllable.json", "dev_syllable.json"):
        (data_dir / name).write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    cfg = yaml.safe_load(Path("configs/bilstm_crf/syllable_full.yaml").read_text(encoding="utf-8"))
    assert cfg["split_level"] == "syllable"
    prepared = prepare_data(cfg, data_dir, mode="train")
    assert len(prepared["train_loader"].dataset) == 1
    assert "B-ORGANIZATION" in prepared["labels"]


def test_evaluate_word_vs_syllable_synthetic(tmp_path: Path):
    word_test = tmp_path / "test_word.json"
    syl_test = tmp_path / "test_syllable.json"
    word_pred = tmp_path / "word_pred.jsonl"
    syl_pred = tmp_path / "syl_pred.jsonl"

    word_rows = [
        {"words": ["Bệnh_viện", "Bạch_Mai"], "tags": ["B-ORGANIZATION", "I-ORGANIZATION"]},
        {"words": ["Tại", "Hà_Nội"], "tags": ["O", "B-LOCATION"]},
    ]
    syl_rows = [
        {"words": ["Bệnh", "viện", "Bạch", "Mai"], "tags": ["B-ORGANIZATION", "I-ORGANIZATION", "I-ORGANIZATION", "I-ORGANIZATION"]},
        {"words": ["Tại", "Hà", "Nội"], "tags": ["O", "B-LOCATION", "I-LOCATION"]},
    ]
    word_test.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in word_rows) + "\n", encoding="utf-8")
    syl_test.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in syl_rows) + "\n", encoding="utf-8")

    w_preds = [
        {"sentence_id": 0, "tokens": word_rows[0]["words"], "gold_labels": word_rows[0]["tags"], "pred_labels": ["B-ORGANIZATION", "I-ORGANIZATION"]},
        {"sentence_id": 1, "tokens": word_rows[1]["words"], "gold_labels": word_rows[1]["tags"], "pred_labels": ["O", "O"]},
    ]
    s_preds = [
        {"sentence_id": 0, "tokens": syl_rows[0]["words"], "gold_labels": syl_rows[0]["tags"], "pred_labels": syl_rows[0]["tags"]},
        {"sentence_id": 1, "tokens": syl_rows[1]["words"], "gold_labels": syl_rows[1]["tags"], "pred_labels": syl_rows[1]["tags"]},
    ]
    word_pred.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in w_preds) + "\n", encoding="utf-8")
    syl_pred.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in s_preds) + "\n", encoding="utf-8")

    comp = evaluate_word_vs_syllable(
        word_test_path=word_test,
        syllable_test_path=syl_test,
        word_pred_path=word_pred,
        syllable_pred_path=syl_pred,
    )
    assert comp["common_syllable_test_all_3000"]["sentences"] == 2
    assert comp["common_syllable_test_all_3000"]["syllable_full"]["micro"]["f1"] == 1.0
    assert comp["common_syllable_test_all_3000"]["word_full_projected_to_syllable"]["micro"]["f1"] < 1.0
    assert comp["common_syllable_test_exact_gold"]["sentences"] == 2
