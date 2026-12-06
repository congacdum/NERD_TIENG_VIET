"""Cross-pipeline integration tests for BiLSTM-CRF, PhoBERT, and Shared Evaluation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch
from seqeval.metrics import f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

import ner
import ner.evaluation as shared_eval
import ner.models.bilstm_crf as bilstm_pkg
import ner.models.phobert as phobert_pkg
from ner.models.bilstm_crf import paths as bilstm_paths
from ner.models.bilstm_crf.ablation_analysis import oov_entity_metrics
from ner.models.bilstm_crf.dataset import build_vocabs
from ner.models.bilstm_crf.evaluate import load_checkpoint
from ner.models.bilstm_crf.model import BiLSTMCRF
from ner.models.bilstm_crf.predict import predict_tokens as bilstm_predict_tokens
from ner.models.bilstm_crf.utils import entities as bilstm_entities
from ner.models.bilstm_crf.utils import metrics as bilstm_metrics
from ner.models.phobert import paths as phobert_paths


def test_active_package_import_tree():
    ner_root = Path(ner.__file__).resolve().parent
    for mod in (bilstm_pkg, phobert_pkg, shared_eval):
        mod_path = Path(mod.__file__).resolve()
        assert ner_root in mod_path.parents, f"{mod.__name__} imported from {mod_path}, expected under {ner_root}"


def test_strict_iob2_span_and_metrics_parity_across_all_pipelines():
    cases = [
        (["B-NAME", "I-NAME", "O", "B-LOCATION"], [("NAME", 0, 2), ("LOCATION", 3, 4)]),
        (["I-LOCATION", "I-LOCATION"], []),
        (["O", "I-LOCATION"], []),
        (["O", "I-LOCATION", "I-LOCATION"], []),
        (["B-NAME", "I-LOCATION", "I-LOCATION"], [("NAME", 0, 1)]),
        (["O", "I-NAME", "B-NAME", "I-NAME", "I-LOCATION", "B-DATE"], [("NAME", 2, 4), ("DATE", 5, 6)]),
    ]
    for tags, expected in cases:
        assert bilstm_entities(tags) == expected
        assert phobert_pkg.extract_strict_iob2_entities(tags) == expected
        assert shared_eval.extract_iob2_strict_entities(tags) == expected

    gold_seqs = [
        ["B-NAME", "I-NAME", "O", "B-LOCATION", "I-LOCATION"],
        ["O", "B-DATE", "I-DATE", "O"],
        ["B-ORGANIZATION", "O", "B-AGE"],
    ]
    pred_seqs = [
        ["B-NAME", "O", "O", "I-LOCATION", "I-LOCATION"],
        ["I-DATE", "B-DATE", "I-DATE", "O"],
        ["B-ORGANIZATION", "I-NAME", "B-AGE"],
    ]
    entity_types = ["AGE", "DATE", "LOCATION", "NAME", "ORGANIZATION"]
    rows = [
        {"sentence_id": idx, "tokens": [f"t{i}" for i in range(len(g))], "gold_labels": g, "pred_labels": p}
        for idx, (g, p) in enumerate(zip(gold_seqs, pred_seqs))
    ]

    bilstm_res = bilstm_metrics(rows, entity_types)["micro"]
    phobert_res = phobert_pkg.compute_strict_metrics(rows, entity_types)["micro"]
    eval_res = shared_eval.compute_metrics(rows, entity_types=entity_types)["micro"]

    seq_p = precision_score(gold_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
    seq_r = recall_score(gold_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
    seq_f1 = f1_score(gold_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)

    for res in (bilstm_res, phobert_res, eval_res):
        assert abs(res["precision"] - seq_p) < 1e-12
        assert abs(res["recall"] - seq_r) < 1e-12
        assert abs(res["f1"] - seq_f1) < 1e-12
        assert res["correct"] == eval_res["correct"]
        assert res["predicted"] == eval_res["predicted"]
        assert res["gold"] == eval_res["gold"]


def test_prediction_contract_compatible_with_phobert_and_shared_evaluator():
    official_pairs = [
        (["Bệnh_nhân", "ở", "Hà_Nội", "."], ["O", "O", "B-LOCATION", "O"]),
        (["Anh", "Nam", "khám", "ngày", "10/05", "."], ["O", "B-NAME", "O", "O", "B-DATE", "O"]),
    ]
    official_eval_rows = [
        {"sentence_id": i, "tokens": w, "gold_labels": t}
        for i, (w, t) in enumerate(official_pairs)
    ]
    pred_rows = [
        {
            "sentence_id": 0,
            "tokens": ["Bệnh_nhân", "ở", "Hà_Nội", "."],
            "gold_labels": ["O", "O", "B-LOCATION", "O"],
            "pred_labels": ["O", "O", "I-LOCATION", "O"],
        },
        {
            "sentence_id": 1,
            "tokens": ["Anh", "Nam", "khám", "ngày", "10/05", "."],
            "gold_labels": ["O", "B-NAME", "O", "O", "B-DATE", "O"],
            "pred_labels": ["O", "B-NAME", "O", "O", "B-DATE", "O"],
        },
    ]

    phobert_valid = phobert_pkg.validate_predictions(pred_rows, official_pairs, shared_eval.PHONER_MANIFEST_LABELS)
    aligned, report = shared_eval.align_and_validate(
        official_eval_rows,
        pred_rows,
        allowed_labels=shared_eval.PHONER_MANIFEST_LABELS,
        strict_bio=False,
    )
    assert len(phobert_valid) == len(aligned) == 2
    assert not report.has_blocking_errors
    assert report.bio_violation_count == 1


def test_oov_strict_metrics_parity_between_bilstm_and_phobert():
    rows = [
        {"sentence_id": 0, "tokens": ["known", "oov_a"], "gold_labels": ["B-NAME", "I-NAME"], "pred_labels": ["B-NAME", "I-NAME"]},
        {"sentence_id": 1, "tokens": ["oov_b", "known"], "gold_labels": ["O", "O"], "pred_labels": ["I-NAME", "O"]},
        {"sentence_id": 2, "tokens": ["oov_c"], "gold_labels": ["B-LOCATION"], "pred_labels": ["B-NAME"]},
    ]
    word_vocab = {"<PAD>": 0, "<UNK>": 1, "known": 2}
    entity_types = ["LOCATION", "NAME"]

    bilstm_oov = oov_entity_metrics(rows, word_vocab, entity_types)
    phobert_oov = phobert_pkg.compute_oov_strict_metrics(rows, {"known"}, entity_types)

    assert bilstm_oov["micro"] == phobert_oov["micro"]
    assert bilstm_oov["per_type"] == phobert_oov["per_type"]


def test_handover_artifacts_compatible_with_compare_models_and_label_schema():
    root = phobert_paths.project_root()
    bilstm_manifest = json.loads((root / "handover/bilstm_crf/manifest.json").read_text(encoding="utf-8"))
    phobert_manifest = json.loads((root / "handover/phobert/manifest.json").read_text(encoding="utf-8"))

    bilstm_labels = bilstm_manifest["models"][0]["label_schema"]["labels"]
    phobert_labels = phobert_manifest["models"][0]["label_schema"]["labels"]
    assert len(bilstm_labels) == len(phobert_labels) == 20
    assert bilstm_labels == phobert_labels == list(shared_eval.PHONER_MANIFEST_LABELS)

    model_metrics = {
        "BiLSTM-CRF (Full)": json.loads((root / "handover/bilstm_crf/full_metrics.json").read_text(encoding="utf-8")),
        "BiLSTM-CRF (No Char)": json.loads((root / "handover/bilstm_crf/no_char_metrics.json").read_text(encoding="utf-8")),
        "PhoBERT-base v1": json.loads((root / "handover/phobert/metrics.json").read_text(encoding="utf-8")),
    }
    comparison = shared_eval.compare_models(model_metrics)
    assert len(comparison["overall"]) == 3
    assert len(comparison["per_type"]) == 10


def test_paths_resolution_consistency(tmp_path, monkeypatch):
    assert bilstm_paths.project_root() == phobert_paths.project_root()
    assert bilstm_paths.data_directory() == phobert_paths.data_directory()
    assert bilstm_paths.artifact_root() == phobert_paths.artifact_root()

    fake_data = tmp_path / "data_custom"
    fake_art = tmp_path / "art_custom"
    monkeypatch.setenv("NER_DATA_DIR", str(fake_data))
    monkeypatch.setenv("NER_ARTIFACT_ROOT", str(fake_art))
    assert bilstm_paths.data_directory() == phobert_paths.data_directory() == fake_data.resolve()
    assert bilstm_paths.artifact_root() == phobert_paths.artifact_root() == fake_art.resolve()


def test_bilstm_predict_tokens_and_cli_json(tmp_path):
    rows = [(["Bệnh_nhân", "ở", "Hà_Nội", "."], ["O", "O", "B-LOCATION", "O"])]
    words, chars, label_to_id = build_vocabs(rows)
    labels = sorted(label_to_id)
    cfg = {
        "word_dim": 8,
        "char_dim": 5,
        "char_filters": 7,
        "hidden_dim": 6,
        "dropout": 0.0,
        "constrain_bio": True,
        "use_char_cnn": True,
    }
    model = BiLSTMCRF(len(words), len(chars), labels, **cfg)
    ckpt = tmp_path / "mini.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "words": words,
            "chars": chars,
            "labels": labels,
            "model_config": cfg,
        },
        ckpt,
    )
    loaded, saved = load_checkpoint(ckpt, "cpu")
    res = bilstm_predict_tokens(loaded, saved, ["Bệnh_nhân", "ở", "Hà_Nội", "."], device="cpu")
    assert len(res["pred_labels"]) == 4
    assert all(tag in labels for tag in res["pred_labels"])
    assert isinstance(res["entities"], list)

    stdout = subprocess.check_output(
        [
            sys.executable,
            "-B",
            "-m",
            "ner.models.bilstm_crf.predict",
            "--checkpoint",
            str(ckpt),
            "--text",
            "Bệnh_nhân ở Hà_Nội .",
            "--device",
            "cpu",
            "--json",
        ],
        text=True,
        encoding="utf-8",
    )
    cli_payload = json.loads(stdout)
    assert cli_payload["tokens"] == ["Bệnh_nhân", "ở", "Hà_Nội", "."]
    assert len(cli_payload["pred_labels"]) == 4
    assert isinstance(cli_payload["entities"], list)
