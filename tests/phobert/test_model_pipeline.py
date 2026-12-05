"""Offline end-to-end tests for PhoBERT NER model, trainer, AMP, resume, evaluate isolation, and CLI.

Covers every item in ARCHITECTURE.md section 6.2 (test_model_pipeline.py) using a tiny offline
``RobertaConfig`` and synthetic slow-BPE ``PhobertTokenizer`` (zero network calls, zero VinAI data).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader
from transformers import PhobertTokenizer, RobertaConfig, RobertaModel

from ner.models.phobert.alignment import IGNORE_INDEX, PhoBERTNERDataset, collate_windows
from ner.models.phobert.dataset import (
    HISTORICAL_BASELINE_CRLF_SHA256_REF,
    OFFICIAL_SPLIT_RAW_SHA256_LF,
    build_label_schema,
    extract_entity_types,
)
from ner.models.phobert.evaluate import (
    evaluate_checkpoint,
    main as evaluate_main,
    predict_rows,
)
from ner.models.phobert.io_utils import (
    compute_code_snapshot_id,
    save_json,
    save_jsonl,
    set_seed,
    sha256_canonical_lf,
    sha256_file,
)
from ner.models.phobert.model import (
    PhoBERTNER,
    compute_tokenizer_fingerprint,
    load_inference_bundle,
    load_resume_state,
    save_best_checkpoint,
    save_resume_state,
)
from ner.models.phobert.paths import load_yaml_config
from ner.models.phobert.predict import main as predict_main, predict_tokens
from ner.models.phobert.trainer import (
    build_adamw_param_groups,
    evaluate_loader,
    fit,
    initialize_model,
    initialize_runtime,
    main as trainer_main,
    prepare_data,
    resolve_run_dir,
    run as trainer_run,
    train_epoch,
    verify_runtime_provenance,
)


def _live_expected_provenance(cfg_sha: str, train_p: Path, dev_p: Path) -> dict[str, str]:
    import ner.models.phobert as pkg

    pkg_dir = Path(pkg.__file__).resolve().parent
    return {
        "expected_package_dir": str(pkg_dir),
        "expected_code_snapshot_id": compute_code_snapshot_id(pkg_dir),
        "expected_config_sha256": cfg_sha,
        "expected_train_sha256": sha256_file(train_p),
        "expected_dev_sha256": sha256_file(dev_p),
    }


def _create_tiny_phobert_tokenizer(tok_dir: Path) -> PhobertTokenizer:
    """Create a real offline PhobertTokenizer from tiny vocab.txt and bpe.codes."""
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab_tokens = [
        "Bệnh_nhân",
        "ở",
        "Hà_Nội",
        "Đà_Nẵng",
        "Nam",
        "30",
        "tuổi",
        "bác_sĩ",
        "tại",
        ".",
        ",",
        "a",
        "b",
        "c",
    ]
    vocab_lines = [f"{tok} {100 - idx}" for idx, tok in enumerate(vocab_tokens)]
    (tok_dir / "vocab.txt").write_text("\n".join(vocab_lines) + "\n", encoding="utf-8")
    (tok_dir / "bpe.codes").write_text("a b\n", encoding="utf-8")
    tok = PhobertTokenizer(
        vocab_file=str(tok_dir / "vocab.txt"),
        merges_file=str(tok_dir / "bpe.codes"),
    )
    tok.save_pretrained(str(tok_dir))
    return PhobertTokenizer.from_pretrained(str(tok_dir), local_files_only=True)


def _make_tiny_model(vocab_size: int, num_labels: int, *, dropout: float = 0.1) -> PhoBERTNER:
    cfg = RobertaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        type_vocab_size=1,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
    )
    encoder = RobertaModel(cfg, add_pooling_layer=True)
    return PhoBERTNER(encoder=encoder, num_labels=num_labels, dropout=dropout)


def _seed_synthetic_splits(data_dir: Path) -> tuple[Path, Path, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    train_p = data_dir / "train_word.json"
    dev_p = data_dir / "dev_word.json"
    test_p = data_dir / "test_word.json"

    save_jsonl(
        train_p,
        [
            {"words": ["Bệnh_nhân", "ở", "Hà_Nội", "."], "tags": ["O", "O", "B-LOCATION", "O"]},
            {"words": ["Nam", ",", "30", "tuổi", "."], "tags": ["B-GENDER", "O", "B-AGE", "O", "O"]},
            {"words": ["bác_sĩ", "tại", "Đà_Nẵng", "."], "tags": ["B-JOB", "O", "B-LOCATION", "O"]},
            {"words": ["Bệnh_nhân", "30", "tuổi", "."], "tags": ["O", "B-AGE", "O", "O"]},
        ],
    )
    save_jsonl(
        dev_p,
        [
            {"words": ["Bệnh_nhân", "ở", "Đà_Nẵng", "."], "tags": ["O", "O", "B-LOCATION", "O"]},
            {"words": ["bác_sĩ", "Nam", "."], "tags": ["B-JOB", "B-GENDER", "O"]},
        ],
    )
    save_jsonl(
        test_p,
        [
            {"words": ["Bệnh_nhân", "tại", "Hà_Nội", "."], "tags": ["O", "O", "B-LOCATION", "O"]},
            {"words": ["Nam", "30", "tuổi", "."], "tags": ["B-GENDER", "B-AGE", "O", "O"]},
        ],
    )
    return train_p, dev_p, test_p


def _seed_project_and_config(root: Path) -> tuple[Path, str]:
    (root / "configs" / "phobert").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    cfg_path = root / "configs" / "phobert" / "default.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "model_id: phobert_tiny_test",
                "config_id: default",
                "pretrained_model_name: vinai/phobert-base",
                'pretrained_revision: "01daacda68afe13d83023d16ec647239e344a1e6"',
                "license: MIT",
                "seed: 42",
                "max_length: 32",
                "doc_stride: 8",
                "allow_oversized_word_truncation: false",
                "batch_size: 2",
                "eval_batch_size: 2",
                "epochs: 2",
                "patience: 3",
                "learning_rate: 1.0e-3",
                "weight_decay: 0.01",
                "warmup_ratio: 0.1",
                "grad_clip: 1.0",
                "dropout: 0.1",
                "use_amp: false",
                "max_consecutive_amp_skips: 5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _, cfg_sha = load_yaml_config(cfg_path)
    return cfg_path, cfg_sha


class _FakeCPUScaler:
    """Deterministic GradScaler double on CPU to test exact T005-F03 AMP overflow/reset/stop."""

    def __init__(self, initial_scale: float = 1024.0) -> None:
        self._scale = initial_scale
        self._found_inf = False
        self.step_calls = 0
        self.skipped_steps = 0

    def is_enabled(self) -> bool:
        return True

    def get_scale(self) -> float:
        return self._scale

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        self._found_inf = False
        for group in optimizer.param_groups:
            for param in group["params"]:
                if param.grad is not None and not bool(torch.isfinite(param.grad).all().item()):
                    self._found_inf = True
                    return

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        self.step_calls += 1
        if self._found_inf:
            self.skipped_steps += 1
        else:
            optimizer.step()

    def update(self) -> None:
        if self._found_inf:
            self._scale *= 0.5
        self._found_inf = False

    def state_dict(self) -> dict[str, Any]:
        return {"scale": self._scale}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._scale = float(state["scale"])


def test_tiny_model_gradients_flow_and_zero_valid_labels_no_nan(tmp_path: Path) -> None:
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok")
    model = _make_tiny_model(len(tok) + 4, num_labels=5)
    model.train()

    # Normal batch: gradients flow into both encoder and linear classifier.
    input_ids = torch.tensor([[0, 4, 5, 2], [0, 6, 2, 1]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.long)
    labels = torch.tensor([[IGNORE_INDEX, 1, 0, IGNORE_INDEX], [IGNORE_INDEX, 2, IGNORE_INDEX, IGNORE_INDEX]])

    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    assert out["loss"] is not None and torch.isfinite(out["loss"])
    out["loss"].backward()
    assert model.classifier.weight.grad is not None and torch.isfinite(model.classifier.weight.grad).all()
    assert (
        model.encoder.embeddings.word_embeddings.weight.grad is not None
        and torch.isfinite(model.encoder.embeddings.word_embeddings.weight.grad).all()
    )

    # Batch with 0 valid labels (all -100) must produce finite 0.0 loss (NO NaN) and finite grads.
    model.zero_grad(set_to_none=True)
    all_ignored = torch.full_like(labels, IGNORE_INDEX)
    out_zero = model(input_ids=input_ids, attention_mask=attention_mask, labels=all_ignored)
    assert out_zero["loss"] is not None and torch.isfinite(out_zero["loss"])
    assert float(out_zero["loss"].item()) == 0.0
    out_zero["loss"].backward()
    assert model.classifier.weight.grad is not None and torch.isfinite(model.classifier.weight.grad).all()


def test_non_finite_loss_and_fp32_grad_halt_immediately(tmp_path: Path) -> None:
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok")
    rows = [(["Bệnh_nhân", "ở", "Hà_Nội"], ["O", "O", "B-LOCATION"])]
    labels, label_to_id = build_label_schema(rows)
    ds = PhoBERTNERDataset(rows, tok, with_labels=True, label_to_id=label_to_id, max_length=32, doc_stride=8)
    loader = DataLoader(ds, batch_size=1, collate_fn=lambda b: collate_windows(b, tok.pad_token_id))

    # Case 1: Non-finite loss -> immediate RuntimeError in both fp32 and AMP.
    model = _make_tiny_model(len(tok) + 4, len(labels))
    with torch.no_grad():
        model.classifier.bias.fill_(float("nan"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    with pytest.raises(RuntimeError, match="Non-finite training loss"):
        train_epoch(model, loader, opt, sched, device=torch.device("cpu"), use_amp=False)
    with pytest.raises(RuntimeError, match="Non-finite training loss"):
        train_epoch(model, loader, opt, sched, device=torch.device("cpu"), use_amp=True, scaler=_FakeCPUScaler())

    # Case 2: Non-finite gradient in fp32 -> immediate RuntimeError before step; weights unchanged.
    model2 = _make_tiny_model(len(tok) + 4, len(labels))
    before_w = model2.classifier.weight.detach().clone()
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda _: 1.0)

    def _inject_nan_grad(_batch_idx: int, m: PhoBERTNER) -> None:
        assert m.classifier.weight.grad is not None
        m.classifier.weight.grad[0, 0] = float("nan")

    with pytest.raises(RuntimeError, match="Non-finite gradient detected in fp32"):
        train_epoch(
            model2,
            loader,
            opt2,
            sched2,
            device=torch.device("cpu"),
            use_amp=False,
            post_backward_hook=_inject_nan_grad,
        )
    assert torch.equal(model2.classifier.weight.detach(), before_w)


def test_amp_skip_step_recover_reset_zero_and_stop_on_5th_consecutive_skip(tmp_path: Path) -> None:
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok")
    rows = [(["Bệnh_nhân", "ở", "Hà_Nội"], ["O", "O", "B-LOCATION"])] * 6
    labels, label_to_id = build_label_schema(rows)
    ds = PhoBERTNERDataset(rows, tok, with_labels=True, label_to_id=label_to_id, max_length=32, doc_stride=8)
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=lambda b: collate_windows(b, tok.pad_token_id))

    # Scenario A: 4 consecutive Inf skips -> weights/LR/steps frozen & scale halved 4x;
    # batch 4 & 5 are finite -> weights update, steps advance, consecutive_amp_skips resets to 0!
    set_seed(42)
    model = _make_tiny_model(len(tok) + 4, len(labels))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: max(0.1, 1.0 - 0.1 * step))
    scaler = _FakeCPUScaler(initial_scale=1024.0)
    w0 = model.classifier.weight.detach().clone()
    lr0 = opt.param_groups[0]["lr"]

    # Run 4-batch loader of all-Inf first to assert weights/LR/steps stay strictly frozen.
    ds4 = PhoBERTNERDataset(rows[:4], tok, with_labels=True, label_to_id=label_to_id, max_length=32, doc_stride=8)
    loader4 = DataLoader(ds4, batch_size=1, shuffle=False, collate_fn=lambda b: collate_windows(b, tok.pad_token_id))

    def _always_inf(_idx: int, m: PhoBERTNER) -> None:
        assert m.classifier.weight.grad is not None
        m.classifier.weight.grad.fill_(float("inf"))

    stats4 = train_epoch(
        model,
        loader4,
        opt,
        sched,
        device=torch.device("cpu"),
        use_amp=True,
        scaler=scaler,
        max_consecutive_amp_skips=5,
        post_backward_hook=_always_inf,
    )
    assert stats4["amp_skipped_steps"] == 4
    assert stats4["consecutive_amp_skips"] == 4
    assert stats4["global_optimizer_steps"] == 0
    assert scaler.get_scale() == 1024.0 / (2**4)
    assert opt.param_groups[0]["lr"] == lr0
    assert torch.equal(model.classifier.weight.detach(), w0)

    # Now a finite step runs BEFORE reaching 5 -> weights update & consecutive_amp_skips resets to 0!
    ds1 = PhoBERTNERDataset(rows[:1], tok, with_labels=True, label_to_id=label_to_id, max_length=32, doc_stride=8)
    loader1 = DataLoader(ds1, batch_size=1, shuffle=False, collate_fn=lambda b: collate_windows(b, tok.pad_token_id))
    stats_rec = train_epoch(
        model,
        loader1,
        opt,
        sched,
        device=torch.device("cpu"),
        use_amp=True,
        scaler=scaler,
        max_consecutive_amp_skips=5,
        global_optimizer_steps=stats4["global_optimizer_steps"],
        amp_skipped_steps=stats4["amp_skipped_steps"],
        consecutive_amp_skips=stats4["consecutive_amp_skips"],
    )
    assert stats_rec["consecutive_amp_skips"] == 0
    assert stats_rec["global_optimizer_steps"] == 1
    assert stats_rec["amp_skipped_steps"] == 4
    assert not torch.equal(model.classifier.weight.detach(), w0)
    assert opt.param_groups[0]["lr"] != lr0

    # Scenario B: 5th consecutive Inf skip halts IMMEDIATELY with RuntimeError!
    with pytest.raises(RuntimeError, match="consecutive_amp_skips=5"):
        train_epoch(
            model,
            loader,
            opt,
            sched,
            device=torch.device("cpu"),
            use_amp=True,
            scaler=_FakeCPUScaler(),
            max_consecutive_amp_skips=5,
            post_backward_hook=_always_inf,
        )


def test_resume_parity_weights_only_code_snapshot_guard_and_hardware_diff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "repo"
    cfg_path, cfg_sha = _seed_project_and_config(root)
    train_p, dev_p, _ = _seed_synthetic_splits(tmp_path / "data")
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok")
    monkeypatch.setenv("NER_PROJECT_ROOT", str(root))
    monkeypatch.setenv("NER_ARTIFACT_ROOT", str(root))

    def _builder() -> PhoBERTNER:
        set_seed(42)
        return _make_tiny_model(len(tok) + 4, num_labels=5)

    exp_prov = _live_expected_provenance(cfg_sha, train_p, dev_p)

    # Run A: 2 continuous epochs in r_cont.
    cont = trainer_run(
        config_path=cfg_path,
        data_dir=tmp_path / "data",
        run_id="r_cont",
        mode="train",
        device="cpu",
        expected_provenance=exp_prov,
        tokenizer_override=tok,
        model_builder=_builder,
        max_epochs_override=2,
        art_root=root,
    )
    assert cont["summary"]["precision"] == "fp32"
    assert cont["summary"]["training_environment"]["precision"] == "fp32"
    assert cont["summary"]["resumed_from_epoch"] is None
    assert cont["summary"]["runtime_provenance"]["provenance_verified"] is True

    # Run B: epoch 1 only -> save last_state.pt -> resume epoch 2 in r_res.
    res1 = trainer_run(
        config_path=cfg_path,
        data_dir=tmp_path / "data",
        run_id="r_res",
        mode="train",
        device="cpu",
        expected_provenance=exp_prov,
        tokenizer_override=tok,
        model_builder=_builder,
        max_epochs_override=1,
        art_root=root,
    )
    assert res1["summary"]["resumed_from_epoch"] is None
    assert res1["summary"]["precision"] == "fp32"
    resume_file = res1["run_dir"] / "last_state.pt"
    raw_resume = torch.load(resume_file, map_location="cpu", weights_only=True)
    assert raw_resume["rng_states"]["torch_cpu_rng"].device.type == "cpu"
    assert raw_resume["rng_states"]["torch_cpu_rng"].dtype == torch.uint8
    assert raw_resume["rng_states"]["dataloader_generator_rng"].device.type == "cpu"
    assert raw_resume["rng_states"]["dataloader_generator_rng"].dtype == torch.uint8

    res2 = trainer_run(
        config_path=cfg_path,
        data_dir=tmp_path / "data",
        run_id="r_res",
        mode="train",
        device="cpu",
        resume=True,
        expected_provenance=exp_prov,
        tokenizer_override=tok,
        model_builder=_builder,
        max_epochs_override=2,
        art_root=root,
    )
    assert res2["summary"]["resumed_from_epoch"] == 1
    assert res2["summary"]["precision"] == "fp32"
    assert res2["summary"]["hardware_changed"] is False

    # Exact parity between continuous 2-epoch run and 1+1 resumed run!
    assert res2["summary"]["history"] == cont["summary"]["history"]
    assert res2["summary"]["global_optimizer_steps"] == cont["summary"]["global_optimizer_steps"]
    assert res2["summary"]["best_dev_f1"] == cont["summary"]["best_dev_f1"]

    b_cont = torch.load(cont["run_dir"] / "best.pt", map_location="cpu", weights_only=True)
    b_res = torch.load(res2["run_dir"] / "best.pt", map_location="cpu", weights_only=True)
    for key in b_cont["model_state"]:
        assert torch.allclose(b_cont["model_state"][key], b_res["model_state"][key], atol=1e-7)

    # Non-resumed duplicate run_id refuses to overwrite existing artifacts.
    with pytest.raises(FileExistsError, match="already contains artifacts"):
        trainer_run(
            config_path=cfg_path,
            data_dir=tmp_path / "data",
            run_id="r_res",
            mode="train",
            device="cpu",
            resume=False,
            expected_provenance=exp_prov,
            tokenizer_override=tok,
            model_builder=_builder,
            max_epochs_override=1,
            art_root=root,
        )

    # Direct load_resume_state checks: AdamW step stays on CPU, rejects code_snapshot_id mismatch,
    # rejects corrupted file, and flags hardware_changed=True on gpu_name or cuda_version diff.
    model = _builder()
    opt = torch.optim.AdamW(build_adamw_param_groups(model, 0.01), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    gen = torch.Generator(device="cpu")

    saved_prov = dict(raw_resume["provenance"])
    bad_snap_prov = dict(saved_prov)
    bad_snap_prov["code_snapshot_id"] = "0" * 64
    with pytest.raises(ValueError, match="code_snapshot_id"):
        load_resume_state(resume_file, bad_snap_prov, "cpu", model, opt, sched, train_generator=gen)

    corrupt_resume = tmp_path / "corrupt.pt"
    corrupt_resume.write_bytes(b"not-a-valid-torch-archive")
    with pytest.raises(ValueError, match="failed to load resume checkpoint"):
        load_resume_state(corrupt_resume, saved_prov, "cpu", model, opt, sched, train_generator=gen)

    # Hardware diff detection on gpu_name or cuda_version.
    diff_hw_prov = dict(saved_prov)
    diff_hw_prov["gpu_name"] = "Tesla T4"
    diff_hw_prov["cuda_version"] = "13.0"
    restored = load_resume_state(resume_file, diff_hw_prov, "cpu", model, opt, sched, train_generator=gen)
    assert restored["hardware_changed"] is True
    assert restored["resume_hardware_diff"] is not None
    # Native AdamW device policy: every parameter state["step"] remains on CPU.
    for state in opt.state.values():
        if "step" in state and isinstance(state["step"], torch.Tensor):
            assert state["step"].device.type == "cpu"


def test_verify_runtime_provenance_negative_cases_block_before_epoch_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ner.models.phobert as pkg

    root = tmp_path / "repo"
    cfg_path, cfg_sha = _seed_project_and_config(root)
    train_p, dev_p, _ = _seed_synthetic_splits(tmp_path / "data")
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok")
    monkeypatch.setenv("NER_PROJECT_ROOT", str(root))
    monkeypatch.setenv("NER_ARTIFACT_ROOT", str(root))

    pkg_dir = Path(pkg.__file__).resolve().parent
    snap_id = compute_code_snapshot_id(pkg_dir)
    base_prov = {
        "expected_package_dir": str(pkg_dir),
        "expected_code_snapshot_id": snap_id,
        "expected_config_sha256": cfg_sha,
        "expected_train_sha256": sha256_file(train_p),
        "expected_dev_sha256": sha256_file(dev_p),
    }
    # Positive pass.
    verified = verify_runtime_provenance(
        expected_package_dir=pkg_dir,
        expected_code_snapshot_id=snap_id,
        config_path=cfg_path,
        expected_config_sha256=cfg_sha,
        train_path=train_p,
        expected_train_sha256=sha256_file(train_p),
        dev_path=dev_p,
        expected_dev_sha256=sha256_file(dev_p),
    )
    assert verified["code_snapshot_id"] == snap_id

    # Negative 1: Wrong import origin -> halted BEFORE epoch 1 (0 checkpoints written).
    bad_origin = dict(base_prov)
    bad_origin["expected_package_dir"] = str(tmp_path / "wrong_pkg_dir")
    with pytest.raises(ValueError, match="import origin mismatch"):
        trainer_run(
            config_path=cfg_path,
            data_dir=tmp_path / "data",
            run_id="r_bad_origin",
            mode="train",
            device="cpu",
            expected_provenance=bad_origin,
            tokenizer_override=tok,
            model_builder=lambda: _make_tiny_model(len(tok) + 4, 5),
            art_root=root,
        )
    assert not (root / "checkpoints" / "phobert" / "r_bad_origin").exists()

    # Negative 2: Wrong config SHA -> halted BEFORE epoch 1 (0 checkpoints written).
    bad_cfg = dict(base_prov)
    bad_cfg["expected_config_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="Config SHA-256 mismatch"):
        trainer_run(
            config_path=cfg_path,
            data_dir=tmp_path / "data",
            run_id="r_bad_cfg",
            mode="train",
            device="cpu",
            expected_provenance=bad_cfg,
            tokenizer_override=tok,
            model_builder=lambda: _make_tiny_model(len(tok) + 4, 5),
            art_root=root,
        )
    assert not (root / "checkpoints" / "phobert" / "r_bad_cfg").exists()


def test_evaluate_loader_always_restores_model_training_mode(tmp_path: Path) -> None:
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok")
    rows = [(["Bệnh_nhân", "ở", "Hà_Nội"], ["O", "O", "B-LOCATION"])]
    labels, _ = build_label_schema(rows)
    ent_types = extract_entity_types(labels)
    ds = PhoBERTNERDataset(rows, tok, with_labels=False, max_length=32, doc_stride=8)
    loader = DataLoader(ds, batch_size=1, collate_fn=lambda b: collate_windows(b, tok.pad_token_id))
    model = _make_tiny_model(len(tok) + 4, len(labels))

    model.train(True)
    evaluate_loader(
        model,
        loader,
        device=torch.device("cpu"),
        sentence_lengths=ds.sentence_lengths,
        official_rows=rows,
        labels=labels,
        entity_types=ent_types,
    )
    assert model.training is True

    # Even when an exception fires during forward, finally: restores model.training!
    class _FailingModel(torch.nn.Module):
        def forward(self, **_kwargs):
            raise RuntimeError("boom")

    failing = _FailingModel()
    failing.train(True)
    with pytest.raises(RuntimeError, match="boom"):
        evaluate_loader(
            failing,  # type: ignore[arg-type]
            loader,
            device=torch.device("cpu"),
            sentence_lengths=ds.sentence_lengths,
            official_rows=rows,
            labels=labels,
            entity_types=ent_types,
        )
    assert failing.training is True


def test_evaluate_checkpoint_8_isolation_negative_cases_and_positive_official_test(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "repo"
    cfg_path, cfg_sha = _seed_project_and_config(root)
    train_p, dev_p, test_p = _seed_synthetic_splits(tmp_path / "data")
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok")
    monkeypatch.setenv("NER_PROJECT_ROOT", str(root))
    monkeypatch.setenv("NER_ARTIFACT_ROOT", str(root))
    monkeypatch.setenv("NER_DATA_DIR", str(tmp_path / "data"))

    # Create checkpoints for _smoke/s01, r01, and r02.
    def _save_run_ckpt(run_dir: Path, run_id: str, seed_val: int) -> tuple[Path, str]:
        set_seed(seed_val)
        labels = ["B-AGE", "B-GENDER", "B-JOB", "B-LOCATION", "O"]
        model = _make_tiny_model(len(tok) + 4, len(labels))
        return save_best_checkpoint(
            model,
            tok,
            run_dir,
            run_id=run_id,
            code_snapshot_id="a" * 64,
            config_sha256=cfg_sha,
            labels=labels,
            model_config={
                "pretrained_model_name": "vinai/phobert-base",
                "pretrained_revision": "01daacda68afe13d83023d16ec647239e344a1e6",
                "tokenizer_class": "PhobertTokenizer",
                "license": "MIT",
                "dropout": 0.1,
                "max_length": 32,
                "doc_stride": 8,
                "allow_oversized_word_truncation": False,
            },
            train_config={"model_id": "phobert_tiny_test", "config_id": "default", "seed": seed_val},
            best_epoch=1,
            validation_metrics={"micro": {"f1": 0.5}},
        )

    smoke_ckpt, _ = _save_run_ckpt(root / "checkpoints" / "phobert" / "_smoke" / "s01", "s01", 1)
    r01_ckpt, r01_sha = _save_run_ckpt(root / "checkpoints" / "phobert" / "r01", "r01", 2)
    r02_ckpt, r02_sha = _save_run_ckpt(root / "checkpoints" / "phobert" / "r02", "r02", 3)

    test_sha = sha256_file(test_p)
    dev_sha = sha256_file(dev_p)

    # Build official locks for r01 & r02, and independent approved_selection locking r01.
    lock_r01_p = root / "checkpoints" / "phobert" / "r01" / "official_lock.json"
    save_json(
        lock_r01_p,
        {
            "locked_run_id": "r01",
            "locked_checkpoint_path": "checkpoints/phobert/r01/best.pt",
            "locked_checkpoint_sha256": r01_sha,
            "locked_official_test_sha256": test_sha,
        },
    )
    lock_r02_p = root / "checkpoints" / "phobert" / "r02" / "official_lock.json"
    save_json(
        lock_r02_p,
        {
            "locked_run_id": "r02",
            "locked_checkpoint_path": "checkpoints/phobert/r02/best.pt",
            "locked_checkpoint_sha256": r02_sha,
            "locked_official_test_sha256": test_sha,
        },
    )
    sel_p = root / "checkpoints" / "phobert" / "official_test_selection.json"
    save_json(
        sel_p,
        {
            "selected_run_id": "r01",
            "approved_official_lock_path": "checkpoints/phobert/r01/official_lock.json",
            "approved_official_lock_sha256": sha256_canonical_lf(lock_r01_p),
            "approved_checkpoint_sha256": r01_sha,
            "approved_official_test_sha256": test_sha,
            "vinai_source_revision": "fixture_rev",
        },
    )

    smoke_out = root / "checkpoints" / "phobert" / "_smoke" / "s01" / "eval"

    # Neg 1: smoke reading test_word.json directly -> ValueError before write.
    with pytest.raises(ValueError, match="forbidden"):
        evaluate_checkpoint(
            smoke_ckpt, test_p, smoke_out, split_name="dev", eval_mode="smoke",
            pinned_official_test_sha256=test_sha, art_root=root,
        )
    assert not smoke_out.exists()

    # Neg 2: smoke reading renamed copy of test_word.json (same SHA!) -> ValueError before write.
    disguised_test = tmp_path / "disguised_dev.json"
    disguised_test.write_bytes(test_p.read_bytes())
    with pytest.raises(ValueError, match="official test raw SHA-256"):
        evaluate_checkpoint(
            smoke_ckpt, disguised_test, smoke_out, split_name="dev", eval_mode="smoke",
            pinned_official_test_sha256=test_sha, art_root=root,
        )
    assert not smoke_out.exists()

    # Neg 3: smoke writing to handover/ or results/ -> ValueError before write.
    for bad_dir in (root / "handover" / "phobert", root / "results" / "phobert" / "s01" / "test"):
        with pytest.raises(ValueError, match="cannot write"):
            evaluate_checkpoint(
                smoke_ckpt, dev_p, bad_dir, split_name="dev", eval_mode="smoke",
                pinned_official_test_sha256=test_sha, art_root=root,
            )
        assert not bad_dir.exists()

    # Neg 4: dev mode reading test_word.json -> ValueError before write.
    dev_out = root / "results" / "phobert" / "r01" / "dev"
    with pytest.raises(ValueError, match="forbidden"):
        evaluate_checkpoint(
            r01_ckpt, test_p, dev_out, split_name="dev", eval_mode="dev",
            pinned_official_test_sha256=test_sha, art_root=root,
        )
    assert not dev_out.exists()

    # Neg 5: official_test with missing SHA OR _smoke checkpoint -> ValueError before write.
    r01_test_out = root / "results" / "phobert" / "r01" / "test"
    with pytest.raises(ValueError, match="expected_data_sha256"):
        evaluate_checkpoint(
            r01_ckpt, test_p, r01_test_out, split_name="test", eval_mode="official_test",
            expected_data_sha256=None, expected_checkpoint_sha256=r01_sha,
            official_lock_path=lock_r01_p, approved_selection_path=sel_p,
            pinned_official_test_sha256=test_sha, art_root=root,
        )
    with pytest.raises(ValueError, match="Smoke checkpoint"):
        evaluate_checkpoint(
            smoke_ckpt, test_p, r01_test_out, split_name="test", eval_mode="official_test",
            expected_data_sha256=test_sha, expected_checkpoint_sha256=r01_sha,
            official_lock_path=lock_r01_p, approved_selection_path=sel_p,
            pinned_official_test_sha256=test_sha, art_root=root,
        )
    assert not r01_test_out.exists()

    # Neg 6: official_test passing dev_word.json WITH dev's own valid SHA -> ValueError before load/write.
    with pytest.raises(ValueError, match="does not match pinned official test SHA"):
        evaluate_checkpoint(
            r01_ckpt, dev_p, r01_test_out, split_name="test", eval_mode="official_test",
            expected_data_sha256=dev_sha, expected_checkpoint_sha256=r01_sha,
            official_lock_path=lock_r01_p, approved_selection_path=sel_p,
            pinned_official_test_sha256=test_sha, art_root=root,
        )
    assert not r01_test_out.exists()

    # Neg 7: official_test passing r02 checkpoint WITH r02's own valid SHA while lock is r01 -> ValueError.
    with pytest.raises(ValueError, match="Checkpoint path mismatch"):
        evaluate_checkpoint(
            r02_ckpt, test_p, r01_test_out, split_name="test", eval_mode="official_test",
            expected_data_sha256=test_sha, expected_checkpoint_sha256=r02_sha,
            official_lock_path=lock_r01_p, approved_selection_path=sel_p,
            pinned_official_test_sha256=test_sha, art_root=root,
        )
    assert not r01_test_out.exists()

    # Neg 8: approved_selection locks r01, caller supplies ENTIRE valid bundle (lock+ckpt+SHA+out) of r02!
    r02_test_out = root / "results" / "phobert" / "r02" / "test"
    with pytest.raises(ValueError, match="official_lock_path mismatch"):
        evaluate_checkpoint(
            r02_ckpt, test_p, r02_test_out, split_name="test", eval_mode="official_test",
            expected_data_sha256=test_sha, expected_checkpoint_sha256=r02_sha,
            official_lock_path=lock_r02_p, approved_selection_path=sel_p,
            pinned_official_test_sha256=test_sha, art_root=root,
        )
    assert not r02_test_out.exists()

    # Positive official_test for approved r01 writes predictions.jsonl, error_summary.json, metrics.json
    # with pre-recorded predictions_sha256 and publish_generation_id!
    res_ok = evaluate_checkpoint(
        r01_ckpt, test_p, r01_test_out, split_name="test", eval_mode="official_test",
        expected_data_sha256=test_sha, expected_checkpoint_sha256=r01_sha,
        official_lock_path=lock_r01_p, approved_selection_path=sel_p,
        pinned_official_test_sha256=test_sha, art_root=root,
    )
    assert res_ok["metrics"]["split"] == "official test"
    assert res_ok["metrics"]["sentences"] == 2
    pred_sha = sha256_canonical_lf(res_ok["predictions_path"])
    assert res_ok["metrics"]["predictions_sha256"] == pred_sha
    assert res_ok["metrics"]["publish_generation_id"] == f"r01:{r01_sha[:12]}:{pred_sha[:12]}"


def test_predict_cli_offline_determinism_and_tokenizer_fingerprint_integrity(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok_src")
    labels = ["B-AGE", "B-LOCATION", "O"]
    set_seed(123)
    model = _make_tiny_model(len(tok) + 4, len(labels), dropout=0.3)

    run_dir = tmp_path / "ckpt_run"
    best_p, _ = save_best_checkpoint(
        model,
        tok,
        run_dir,
        run_id="cli_r01",
        code_snapshot_id="a" * 64,
        config_sha256="c" * 64,
        labels=labels,
        model_config={
            "pretrained_model_name": "vinai/phobert-base",
            "pretrained_revision": "01daacda68afe13d83023d16ec647239e344a1e6",
            "tokenizer_class": "PhobertTokenizer",
            "license": "MIT",
            "dropout": 0.3,
            "max_length": 32,
            "doc_stride": 8,
            "allow_oversized_word_truncation": False,
        },
        train_config={"seed": 123},
        best_epoch=1,
        validation_metrics={"micro": {"f1": 0.0}},
    )

    # Running real predict.main twice offline must produce 100% identical outputs (Dropout off!).
    rc1 = predict_main(["--checkpoint", str(best_p), "--text", "Bệnh_nhân ở Hà_Nội .", "--json"])
    out1 = json.loads(capsys.readouterr().out)
    rc2 = predict_main(["--checkpoint", str(best_p), "--text", "Bệnh_nhân ở Hà_Nội .", "--json"])
    out2 = json.loads(capsys.readouterr().out)
    assert rc1 == rc2 == 0
    assert out1 == out2
    assert out1["tokens"] == ["Bệnh_nhân", "ở", "Hà_Nội", "."]
    assert len(out1["pred_labels"]) == 4

    # Valid-format replacement of vocab.txt that breaks tokenizer_fingerprint must fail fast!
    tok_dir = run_dir / "tokenizer"
    vocab_p = tok_dir / "vocab.txt"
    orig_vocab = vocab_p.read_bytes()
    vocab_p.write_bytes(orig_vocab + b"extra_word 1\n")
    with pytest.raises(ValueError, match="Tokenizer file integrity mismatch"):
        load_inference_bundle(best_p, device="cpu")
    vocab_p.write_bytes(orig_vocab)

    # Missing bpe.codes must fail fast with clear FileNotFoundError.
    bpe_p = tok_dir / "bpe.codes"
    orig_bpe = bpe_p.read_bytes()
    bpe_p.unlink()
    with pytest.raises(FileNotFoundError, match="bpe.codes"):
        compute_tokenizer_fingerprint(tok_dir)
    with pytest.raises(FileNotFoundError, match="bpe.codes"):
        load_inference_bundle(best_p, device="cpu")
    bpe_p.write_bytes(orig_bpe)


def test_t013_f01_train_requires_provenance_and_single_read_yaml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression test (T013-F01): mode='train' enforces provenance, rejects missing keys,
    reads YAML once (no TOCTOU double-read), and halts if config mutates between check and train.
    """
    from ner.models.phobert import trainer as trainer_mod

    root = tmp_path / "repo"
    cfg_path, cfg_sha = _seed_project_and_config(root)
    train_p, dev_p, _ = _seed_synthetic_splits(tmp_path / "data")
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok")
    monkeypatch.setenv("NER_PROJECT_ROOT", str(root))
    monkeypatch.setenv("NER_ARTIFACT_ROOT", str(root))

    base_prov = _live_expected_provenance(cfg_sha, train_p, dev_p)

    # 1. mode='train' without expected_provenance is rejected BEFORE model init/training.
    with pytest.raises(ValueError, match="requires expected_provenance"):
        trainer_run(
            config_path=cfg_path,
            data_dir=tmp_path / "data",
            run_id="r_no_prov",
            mode="train",
            device="cpu",
            tokenizer_override=tok,
            model_builder=lambda: _make_tiny_model(len(tok) + 4, 5),
            art_root=root,
        )
    assert not (root / "checkpoints" / "phobert" / "r_no_prov").exists()

    # 2. Missing any required provenance key (API and CLI) halts before training.
    for dropped_key in list(base_prov.keys()):
        incomplete = {k: v for k, v in base_prov.items() if k != dropped_key}
        with pytest.raises(ValueError, match="missing required keys"):
            trainer_run(
                config_path=cfg_path,
                data_dir=tmp_path / "data",
                run_id="r_missing_key",
                mode="train",
                device="cpu",
                expected_provenance=incomplete,
                tokenizer_override=tok,
                model_builder=lambda: _make_tiny_model(len(tok) + 4, 5),
                art_root=root,
            )
    with pytest.raises(ValueError, match="missing required keys"):
        trainer_main(
            [
                "--config",
                str(cfg_path),
                "--data-dir",
                str(tmp_path / "data"),
                "--run-id",
                "r_cli_missing",
                "--mode",
                "train",
                "--expected-source-root",
                base_prov["expected_package_dir"],
            ]
        )
    assert not (root / "checkpoints" / "phobert" / "r_cli_missing").exists()

    # 3. Two-read TOCTOU probe: 1st read returns tampered config/SHA, 2nd returns approved config/SHA.
    # Because trainer.run parses and hashes in a SINGLE read, it must reject on read #1 before initialize_runtime!
    real_cfg, real_sha = load_yaml_config(cfg_path)
    tampered_cfg = dict(real_cfg, learning_rate=0.99, epochs=99)
    read_calls = {"n": 0}
    init_calls = {"n": 0}

    def _toctou_loader_bad_first(_p: Path) -> tuple[dict[str, Any], str]:
        read_calls["n"] += 1
        if read_calls["n"] == 1:
            return tampered_cfg, "e" * 64
        return dict(real_cfg), real_sha

    real_init = trainer_mod.initialize_runtime

    def _spy_init(cfg, **kwargs):
        init_calls["n"] += 1
        return real_init(cfg, **kwargs)

    monkeypatch.setattr(trainer_mod, "load_yaml_config", _toctou_loader_bad_first)
    monkeypatch.setattr(trainer_mod, "initialize_runtime", _spy_init)
    with pytest.raises(ValueError, match="Config SHA-256 mismatch"):
        trainer_run(
            config_path=cfg_path,
            data_dir=tmp_path / "data",
            run_id="r_toctou",
            mode="train",
            device="cpu",
            expected_provenance=base_prov,
            tokenizer_override=tok,
            model_builder=lambda: _make_tiny_model(len(tok) + 4, 5),
            art_root=root,
        )
    assert read_calls["n"] == 1
    assert init_calls["n"] == 0
    assert not (root / "checkpoints" / "phobert" / "r_toctou").exists()

    # 4. Single-read positive check: read #1 returns verified config; read #2 is NEVER called!
    observed_cfgs: list[dict[str, Any]] = []
    read_calls["n"] = 0

    def _single_read_loader(_p: Path) -> tuple[dict[str, Any], str]:
        read_calls["n"] += 1
        if read_calls["n"] == 1:
            return dict(real_cfg), real_sha
        raise AssertionError("YAML config was read more than once!")

    def _capture_init(cfg, **kwargs):
        observed_cfgs.append(dict(cfg))
        return real_init(cfg, **kwargs)

    monkeypatch.setattr(trainer_mod, "load_yaml_config", _single_read_loader)
    monkeypatch.setattr(trainer_mod, "initialize_runtime", _capture_init)
    ok_res = trainer_run(
        config_path=cfg_path,
        data_dir=tmp_path / "data",
        run_id="r_single_read",
        mode="train",
        device="cpu",
        expected_provenance=base_prov,
        tokenizer_override=tok,
        model_builder=lambda: _make_tiny_model(len(tok) + 4, 5),
        max_epochs_override=1,
        art_root=root,
    )
    assert read_calls["n"] == 1
    assert observed_cfgs[0]["learning_rate"] == real_cfg["learning_rate"]
    rp = ok_res["summary"]["runtime_provenance"]
    assert rp["provenance_verified"] is True
    assert rp["actual_config_path"] == str(cfg_path.resolve())
    assert rp["actual_train_path"] == str(train_p.resolve())
    assert rp["actual_dev_path"] == str(dev_p.resolve())
    assert rp["config_sha256"] == real_sha

    # 5. Config mutated on disk between standalone verification and train run -> stops before train!
    monkeypatch.setattr(trainer_mod, "load_yaml_config", load_yaml_config)
    monkeypatch.setattr(trainer_mod, "initialize_runtime", real_init)
    verify_runtime_provenance(
        expected_package_dir=base_prov["expected_package_dir"],
        expected_code_snapshot_id=base_prov["expected_code_snapshot_id"],
        config_path=cfg_path,
        expected_config_sha256=cfg_sha,
        train_path=train_p,
        expected_train_sha256=base_prov["expected_train_sha256"],
        dev_path=dev_p,
        expected_dev_sha256=base_prov["expected_dev_sha256"],
    )
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8").replace("learning_rate: 1.0e-3", "learning_rate: 5.0e-3"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Config SHA-256 mismatch"):
        trainer_run(
            config_path=cfg_path,
            data_dir=tmp_path / "data",
            run_id="r_mutated_cfg",
            mode="train",
            device="cpu",
            expected_provenance=base_prov,
            tokenizer_override=tok,
            model_builder=lambda: _make_tiny_model(len(tok) + 4, 5),
            art_root=root,
        )
    assert not (root / "checkpoints" / "phobert" / "r_mutated_cfg").exists()

    # 6. Smoke mode continues to work without expected_provenance and records precision='fp32'.
    smoke_res = trainer_run(
        config_path=cfg_path,
        data_dir=tmp_path / "data",
        run_id="smoke_ok_01",
        mode="smoke",
        device="cpu",
        tokenizer_override=tok,
        model_builder=lambda: _make_tiny_model(len(tok) + 4, 5),
        art_root=root,
    )
    assert smoke_res["run_dir"].parent.name == "_smoke"
    assert smoke_res["summary"]["precision"] == "fp32"
    assert smoke_res["summary"]["resumed_from_epoch"] is None
    assert smoke_res["summary"]["runtime_provenance"]["provenance_verified"] is False


def test_t013_f02_official_test_cli_fixed_selection_and_no_overwrite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression test (T013-F02): CLI rejects alternate selection path & swapped r02 bundle,
    and re-running official_test on completed r01 refuses overwrite with bytes 100% preserved.
    """
    from ner.models.phobert import evaluate as eval_mod

    root = tmp_path / "repo"
    _, cfg_sha = _seed_project_and_config(root)
    _, _, test_p = _seed_synthetic_splits(tmp_path / "data")
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok")
    monkeypatch.setenv("NER_PROJECT_ROOT", str(root))
    monkeypatch.setenv("NER_ARTIFACT_ROOT", str(root))
    monkeypatch.setenv("NER_DATA_DIR", str(tmp_path / "data"))

    labels = ["B-AGE", "B-GENDER", "B-JOB", "B-LOCATION", "O"]

    def _save(run_id: str, seed_val: int) -> tuple[Path, str]:
        set_seed(seed_val)
        m = _make_tiny_model(len(tok) + 4, len(labels))
        return save_best_checkpoint(
            m,
            tok,
            root / "checkpoints" / "phobert" / run_id,
            run_id=run_id,
            code_snapshot_id="a" * 64,
            config_sha256=cfg_sha,
            labels=labels,
            model_config={
                "pretrained_model_name": "vinai/phobert-base",
                "pretrained_revision": "01daacda68afe13d83023d16ec647239e344a1e6",
                "tokenizer_class": "PhobertTokenizer",
                "license": "MIT",
                "dropout": 0.1,
                "max_length": 32,
                "doc_stride": 8,
                "allow_oversized_word_truncation": False,
            },
            train_config={"seed": seed_val},
            best_epoch=1,
            validation_metrics={"micro": {"f1": 0.5}},
        )

    r01_ckpt, r01_sha = _save("r01", 10)
    r02_ckpt, r02_sha = _save("r02", 20)
    test_sha = sha256_file(test_p)

    lock_r01 = root / "checkpoints" / "phobert" / "r01" / "official_lock.json"
    save_json(
        lock_r01,
        {
            "locked_run_id": "r01",
            "locked_checkpoint_path": "checkpoints/phobert/r01/best.pt",
            "locked_checkpoint_sha256": r01_sha,
            "locked_official_test_sha256": test_sha,
        },
    )
    lock_r02 = root / "checkpoints" / "phobert" / "r02" / "official_lock.json"
    save_json(
        lock_r02,
        {
            "locked_run_id": "r02",
            "locked_checkpoint_path": "checkpoints/phobert/r02/best.pt",
            "locked_checkpoint_sha256": r02_sha,
            "locked_official_test_sha256": test_sha,
        },
    )
    # Fixed production selection pins r01.
    fixed_sel = root / "checkpoints" / "phobert" / "official_test_selection.json"
    save_json(
        fixed_sel,
        {
            "selected_run_id": "r01",
            "approved_official_lock_path": "checkpoints/phobert/r01/official_lock.json",
            "approved_official_lock_sha256": sha256_canonical_lf(lock_r01),
            "approved_checkpoint_sha256": r01_sha,
            "approved_official_test_sha256": test_sha,
            "vinai_source_revision": "fixture_rev",
        },
    )
    # Alternate forged selection pointing to r02.
    alt_sel = tmp_path / "alt_selection_r02.json"
    save_json(
        alt_sel,
        {
            "selected_run_id": "r02",
            "approved_official_lock_path": "checkpoints/phobert/r02/official_lock.json",
            "approved_official_lock_sha256": sha256_canonical_lf(lock_r02),
            "approved_checkpoint_sha256": r02_sha,
            "approved_official_test_sha256": test_sha,
            "vinai_source_revision": "fixture_rev",
        },
    )

    load_calls = {"n": 0}
    real_loader = eval_mod.load_inference_bundle

    def _spy_loader(*args, **kwargs):
        load_calls["n"] += 1
        return real_loader(*args, **kwargs)

    monkeypatch.setattr(eval_mod, "load_inference_bundle", _spy_loader)

    r02_out = root / "results" / "phobert" / "r02" / "test"
    # Case A: CLI rejects --approved-selection-path override with exit code 2 before model load/write.
    with pytest.raises(SystemExit) as exc_info:
        evaluate_main(
            [
                "--checkpoint",
                str(r02_ckpt),
                "--data-file",
                str(test_p),
                "--output-dir",
                str(r02_out),
                "--split",
                "test",
                "--eval-mode",
                "official_test",
                "--expected-data-sha256",
                test_sha,
                "--expected-checkpoint-sha256",
                r02_sha,
                "--official-lock-path",
                str(lock_r02),
                "--approved-selection-path",
                str(alt_sel),
            ]
        )
    assert exc_info.value.code == 2
    assert load_calls["n"] == 0
    assert not r02_out.exists()

    # Case B: CLI with full r02 bundle (no override flag) reads fixed selection (r01) and halts before load!
    with pytest.raises(ValueError, match="official_lock_path mismatch"):
        evaluate_main(
            [
                "--checkpoint",
                str(r02_ckpt),
                "--data-file",
                str(test_p),
                "--output-dir",
                str(r02_out),
                "--split",
                "test",
                "--eval-mode",
                "official_test",
                "--expected-data-sha256",
                test_sha,
                "--expected-checkpoint-sha256",
                r02_sha,
                "--official-lock-path",
                str(lock_r02),
            ]
        )
    assert load_calls["n"] == 0
    assert not r02_out.exists()

    # Case C: First valid official_test on r01 succeeds; second call MUST refuse overwrite BEFORE load!
    r01_out = root / "results" / "phobert" / "r01" / "test"
    evaluate_checkpoint(
        r01_ckpt,
        test_p,
        r01_out,
        split_name="test",
        eval_mode="official_test",
        expected_data_sha256=test_sha,
        expected_checkpoint_sha256=r01_sha,
        official_lock_path=lock_r01,
        pinned_official_test_sha256=test_sha,
        art_root=root,
    )
    assert load_calls["n"] == 1
    first_preds = (r01_out / "predictions.jsonl").read_bytes()
    first_metrics = (r01_out / "metrics.json").read_bytes()
    first_errors = (r01_out / "error_summary.json").read_bytes()

    with pytest.raises(FileExistsError, match="one-time"):
        evaluate_checkpoint(
            r01_ckpt,
            test_p,
            r01_out,
            split_name="test",
            eval_mode="official_test",
            expected_data_sha256=test_sha,
            expected_checkpoint_sha256=r01_sha,
            official_lock_path=lock_r01,
            pinned_official_test_sha256=test_sha,
            art_root=root,
        )
    assert load_calls["n"] == 1  # never re-loaded model!
    assert (r01_out / "predictions.jsonl").read_bytes() == first_preds
    assert (r01_out / "metrics.json").read_bytes() == first_metrics
    assert (r01_out / "error_summary.json").read_bytes() == first_errors


def test_t013_f05_run_id_isolation_and_crlf_test_sha_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression test (T013-F05): reject drive-prefixed/dot/reserved run_ids and CRLF official test SHA."""
    from ner.models.phobert import trainer as trainer_mod

    root = tmp_path / "repo"
    bad_ids = [
        "",
        ".",
        "..",
        "C:escape",
        "D:outside",
        "C:" + chr(92) + "escape",
        "a/b",
        "a\\b",
        "_smoke",
        "_hf_cache",
        "_private",
        "run..x",
        "run.",
        "CON",
        "nul.txt",
        "bad name",
    ]
    for mode in ("smoke", "overfit", "train"):
        for bad_id in bad_ids:
            with pytest.raises(ValueError, match="Invalid run_id"):
                resolve_run_dir(bad_id, mode=mode, art_root=root)

    smoke_p = resolve_run_dir("smoke_01", mode="smoke", art_root=root)
    assert smoke_p.parent == (root / "checkpoints" / "phobert" / "_smoke").resolve()
    train_dir = resolve_run_dir("base_v1_r01", mode="train", art_root=root)
    assert train_dir.parent == (root / "checkpoints" / "phobert").resolve()

    # Mock SHA returning historical CRLF baseline test SHA and raw LF test SHA on synthetic file names;
    # confirm prepare_data halts BEFORE _parse_jsonl_bytes without ever touching the real test file.
    train_p, dev_p, _ = _seed_synthetic_splits(tmp_path / "data")
    train_raw = train_p.read_bytes()
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok")
    parser_called = {"n": 0}

    def _forbidden_parser(_raw: bytes, _label: Path):
        parser_called["n"] += 1
        raise AssertionError("_parse_jsonl_bytes must NOT be called when test SHA is detected!")

    monkeypatch.setattr(trainer_mod, "_parse_jsonl_bytes", _forbidden_parser)
    for bad_sha in (
        HISTORICAL_BASELINE_CRLF_SHA256_REF["test"],
        OFFICIAL_SPLIT_RAW_SHA256_LF["test"],
    ):
        monkeypatch.setattr(
            trainer_mod,
            "sha256_bytes",
            lambda data, target=train_raw, digest=bad_sha: (
                digest if data == target else "1" * 64
            ),
        )
        with pytest.raises(ValueError, match="official test split SHA-256"):
            prepare_data(train_p, dev_p, tok, {"max_length": 32, "doc_stride": 8}, mode="train")
        assert parser_called["n"] == 0


def test_t013_f06_reject_string_false_truncation_flag_in_predict_and_evaluate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression test (T013-F06): string 'false' must NOT coerce via bool() to True."""
    from ner.models.phobert import evaluate as eval_mod

    root = tmp_path / "repo"
    _, cfg_sha = _seed_project_and_config(root)
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok")
    labels = ["B-LOCATION", "O"]
    model = _make_tiny_model(len(tok) + 4, len(labels))

    # Build a synthetic word splitting into > 6 subwords (max_length=8 -> max_content=6).
    oversized_word = "abcabcabc"
    assert len(tok.tokenize(oversized_word)) > 6

    # 1. Direct predict_tokens API with strict bool False fails on oversized word,
    #    and string "false" MUST fail on model_config bool validation (never silently truncate!).
    with pytest.raises(ValueError, match="exceeds window budget"):
        predict_tokens(
            model,
            tok,
            [oversized_word],
            labels,
            {"max_length": 8, "doc_stride": 2, "allow_oversized_word_truncation": False},
        )
    with pytest.raises(ValueError, match="allow_oversized_word_truncation.*must be a bool"):
        predict_tokens(
            model,
            tok,
            [oversized_word],
            labels,
            {"max_length": 8, "doc_stride": 2, "allow_oversized_word_truncation": "false"},
        )

    # 2. Direct predict_rows API rejects string "false".
    with pytest.raises(ValueError, match="allow_oversized_word_truncation.*must be a bool"):
        predict_rows(
            model,
            tok,
            [([oversized_word], ["O"])],
            labels=labels,
            max_length=8,
            doc_stride=2,
            allow_oversized_word_truncation="false",  # type: ignore[arg-type]
        )

    # 3. Hand-tampered checkpoint carrying string "false" is rejected by load_inference_bundle,
    #    predict.main, AND evaluate_checkpoint!
    run_dir = root / "checkpoints" / "phobert" / "_smoke" / "s_bad_bool"
    best_p, _ = save_best_checkpoint(
        model,
        tok,
        run_dir,
        run_id="s_bad_bool",
        code_snapshot_id="a" * 64,
        config_sha256=cfg_sha,
        labels=labels,
        model_config={"max_length": 8, "doc_stride": 2, "allow_oversized_word_truncation": False},
        train_config={"seed": 42},
        best_epoch=1,
        validation_metrics={"micro": {"f1": 0.0}},
    )
    raw_ckpt = torch.load(best_p, map_location="cpu", weights_only=True)
    raw_ckpt["model_config"]["allow_oversized_word_truncation"] = "false"
    torch.save(raw_ckpt, best_p)

    with pytest.raises(ValueError, match="allow_oversized_word_truncation.*must be a bool"):
        load_inference_bundle(best_p, device="cpu")
    with pytest.raises(ValueError, match="allow_oversized_word_truncation.*must be a bool"):
        predict_main(["--checkpoint", str(best_p), "--text", oversized_word, "--json"])

    dev_p = tmp_path / "dev_oversized.json"
    save_jsonl(dev_p, [{"words": [oversized_word], "tags": ["O"]}])
    out_dir = run_dir / "eval"
    with pytest.raises(ValueError, match="allow_oversized_word_truncation.*must be a bool"):
        evaluate_checkpoint(
            best_p, dev_p, out_dir, split_name="dev", eval_mode="smoke", art_root=root
        )
    assert not out_dir.exists()

    # 4. Even if load_inference_bundle is bypassed/mocked to return string "false", evaluate_checkpoint rejects it!
    monkeypatch.setattr(
        eval_mod,
        "load_inference_bundle",
        lambda *_a, **_kw: {
            "model": model,
            "tokenizer": tok,
            "labels": labels,
            "model_config": {
                "max_length": 8,
                "doc_stride": 2,
                "allow_oversized_word_truncation": "false",
            },
            "checkpoint_metadata": {
                "run_id": "s_bad_bool",
                "code_snapshot_id": "a" * 64,
                "config_sha256": cfg_sha,
                "train_config": {},
            },
        },
    )
    with pytest.raises(ValueError, match="allow_oversized_word_truncation.*must be a bool"):
        evaluate_checkpoint(
            best_p, dev_p, out_dir, split_name="dev", eval_mode="smoke", art_root=root
        )
    assert not out_dir.exists()


def test_t013_f07_predict_cli_subprocess_redirected_cp1252_and_utf8(tmp_path: Path) -> None:
    """Regression test (T013-F07): redirected CLI stdout handles Vietnamese under both CP1252 and UTF-8."""
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok_sub")
    labels = ["B-LOCATION", "O"]
    set_seed(7)
    model = _make_tiny_model(len(tok) + 4, len(labels))
    best_p, _ = save_best_checkpoint(
        model,
        tok,
        tmp_path / "ckpt_sub",
        run_id="sub_r01",
        code_snapshot_id="a" * 64,
        config_sha256="c" * 64,
        labels=labels,
        model_config={"max_length": 32, "doc_stride": 8, "allow_oversized_word_truncation": False},
        train_config={"seed": 7},
        best_epoch=1,
        validation_metrics={"micro": {"f1": 0.0}},
    )

    src_root = str(Path(__file__).resolve().parents[2] / "src")
    sample_text = "Bệnh_nhân ở Đà_Nẵng ."

    # Subprocess with legacy CP1252 pipe (PYTHONUTF8=0, PYTHONIOENCODING=cp1252) --json
    env_cp1252 = dict(os.environ)
    env_cp1252["PYTHONPATH"] = src_root
    env_cp1252["PYTHONIOENCODING"] = "cp1252"
    env_cp1252["PYTHONUTF8"] = "0"
    proc_json_cp = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "ner.models.phobert.predict",
            "--checkpoint",
            str(best_p),
            "--text",
            sample_text,
            "--json",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env_cp1252,
        check=False,
    )
    assert proc_json_cp.returncode == 0, proc_json_cp.stderr.decode("utf-8", errors="replace")
    parsed_cp = json.loads(proc_json_cp.stdout.decode("cp1252"))
    parsed_utf = json.loads(proc_json_cp.stdout.decode("utf-8"))
    assert parsed_cp == parsed_utf
    assert parsed_cp["tokens"] == ["Bệnh_nhân", "ở", "Đà_Nẵng", "."]
    assert len(parsed_cp["pred_labels"]) == 4

    # Subprocess with legacy CP1252 pipe in plain-text mode (no --json) also emits clean UTF-8 without crash.
    proc_txt_cp = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "ner.models.phobert.predict",
            "--checkpoint",
            str(best_p),
            "--text",
            sample_text,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env_cp1252,
        check=False,
    )
    assert proc_txt_cp.returncode == 0, proc_txt_cp.stderr.decode("utf-8", errors="replace")
    decoded_txt = proc_txt_cp.stdout.decode("utf-8")
    assert "Bệnh_nhân\t" in decoded_txt and "Đà_Nẵng\t" in decoded_txt

    # Subprocess with UTF-8 pipe emits literal UTF-8 Vietnamese JSON.
    env_utf8 = dict(env_cp1252)
    env_utf8["PYTHONIOENCODING"] = "utf-8"
    proc_json_utf8 = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "ner.models.phobert.predict",
            "--checkpoint",
            str(best_p),
            "--text",
            sample_text,
            "--json",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env_utf8,
        check=False,
    )
    assert proc_json_utf8.returncode == 0, proc_json_utf8.stderr.decode("utf-8", errors="replace")
    raw_utf8 = proc_json_utf8.stdout.decode("utf-8")
    assert "Bệnh_nhân" in raw_utf8 and "Đà_Nẵng" in raw_utf8
    assert json.loads(raw_utf8) == parsed_cp


def test_t013_f08_adamw_param_groups_exclude_bias_and_layernorm(tmp_path: Path) -> None:
    """Regression test (T013-F08): bias and LayerNorm parameters receive weight_decay=0.0."""
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok_wd")
    model, optimizer, _, _ = initialize_model(
        {"learning_rate": 3.0e-5, "weight_decay": 0.01, "warmup_ratio": 0.1, "use_amp": False},
        num_labels=5,
        total_training_steps=10,
        device=torch.device("cpu"),
        model_builder=lambda: _make_tiny_model(len(tok) + 4, 5),
    )
    assert len(optimizer.param_groups) == 2
    wd_by_param_id: dict[int, float] = {}
    for group in optimizer.param_groups:
        for param in group["params"]:
            assert id(param) not in wd_by_param_id
            wd_by_param_id[id(param)] = float(group["weight_decay"])

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert len(wd_by_param_id) == len(trainable)

    saw_ln_weight = False
    saw_ln_bias = False
    saw_cls_bias = False
    saw_cls_weight = False
    for name, param in trainable:
        wd = wd_by_param_id[id(param)]
        if "LayerNorm.weight" in name:
            saw_ln_weight = True
            assert wd == 0.0, f"{name} should have weight_decay=0.0, got {wd}"
        elif "LayerNorm.bias" in name:
            saw_ln_bias = True
            assert wd == 0.0, f"{name} should have weight_decay=0.0, got {wd}"
        elif name == "classifier.bias" or name.endswith(".bias"):
            if name == "classifier.bias":
                saw_cls_bias = True
            assert wd == 0.0, f"{name} should have weight_decay=0.0, got {wd}"
        else:
            if name == "classifier.weight":
                saw_cls_weight = True
            assert wd == 0.01, f"{name} should have weight_decay=0.01, got {wd}"
    assert saw_ln_weight and saw_ln_bias and saw_cls_bias and saw_cls_weight


def test_t013_f09_f10_resume_honors_prior_early_stop_with_zero_new_steps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression test (T013-F09 & T013-F10): resuming checkpoint at stale_epochs >= patience
    runs 0 train_epoch calls / 0 new optimizer steps and records precision & resumed_from_epoch.
    """
    from ner.models.phobert import trainer as trainer_mod

    root = tmp_path / "repo"
    cfg_path, cfg_sha = _seed_project_and_config(root)
    train_p, dev_p, _ = _seed_synthetic_splits(tmp_path / "data")
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok_es")
    monkeypatch.setenv("NER_PROJECT_ROOT", str(root))
    monkeypatch.setenv("NER_ARTIFACT_ROOT", str(root))
    exp_prov = _live_expected_provenance(cfg_sha, train_p, dev_p)

    def _builder() -> PhoBERTNER:
        set_seed(42)
        return _make_tiny_model(len(tok) + 4, num_labels=5)

    # Run 1 epoch to generate a legitimate best.pt & last_state.pt.
    first = trainer_run(
        config_path=cfg_path,
        data_dir=tmp_path / "data",
        run_id="r_es_done",
        mode="train",
        device="cpu",
        expected_provenance=exp_prov,
        tokenizer_override=tok,
        model_builder=_builder,
        max_epochs_override=1,
        art_root=root,
    )
    run_dir = first["run_dir"]
    best_before = (run_dir / "best.pt").read_bytes()
    steps_before = first["summary"]["global_optimizer_steps"]
    assert steps_before > 0

    # Set early_stopping.stale_epochs = patience (3) inside last_state.pt (simulating saved early-stop state).
    resume_p = run_dir / "last_state.pt"
    state = torch.load(resume_p, map_location="cpu", weights_only=True)
    state["early_stopping"]["stale_epochs"] = 3
    torch.save(state, resume_p)

    train_calls = {"n": 0}
    real_train_epoch = trainer_mod.train_epoch

    def _spy_train_epoch(*args, **kwargs):
        train_calls["n"] += 1
        return real_train_epoch(*args, **kwargs)

    monkeypatch.setattr(trainer_mod, "train_epoch", _spy_train_epoch)

    resumed = trainer_run(
        config_path=cfg_path,
        data_dir=tmp_path / "data",
        run_id="r_es_done",
        mode="train",
        device="cpu",
        resume=True,
        expected_provenance=exp_prov,
        tokenizer_override=tok,
        model_builder=_builder,
        max_epochs_override=5,
        art_root=root,
    )
    assert train_calls["n"] == 0
    summary = resumed["summary"]
    assert summary["stopped_early"] is True
    assert summary["stale_epochs"] == 3
    assert summary["global_optimizer_steps"] == steps_before
    assert summary["resumed_from_epoch"] == 1
    assert summary["completed_epochs"] == 1
    assert summary["precision"] == "fp32"
    assert summary["training_environment"]["precision"] == "fp32"
    assert (run_dir / "best.pt").read_bytes() == best_before


def test_t013_f01_single_read_split_bytes_block_toctou_swap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression test (T013-F01): train/dev SHA is computed on the exact bytes parsed into rows."""
    from ner.models.phobert import trainer as trainer_mod
    from ner.models.phobert.io_utils import sha256_bytes as real_sha256_bytes

    root = tmp_path / "repo"
    cfg_path, cfg_sha = _seed_project_and_config(root)
    train_p, dev_p, _ = _seed_synthetic_splits(tmp_path / "data")
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok_split_toctou")
    monkeypatch.setenv("NER_PROJECT_ROOT", str(root))
    monkeypatch.setenv("NER_ARTIFACT_ROOT", str(root))

    orig_train_bytes = train_p.read_bytes()
    orig_dev_bytes = dev_p.read_bytes()
    orig_train_sha = real_sha256_bytes(orig_train_bytes)
    orig_dev_sha = real_sha256_bytes(orig_dev_bytes)

    swapped_train_bytes = (
        b'{"words": ["a", "b", "c"], "tags": ["O", "O", "B-LOCATION"]}\n'
    )
    swapped_dev_bytes = (
        b'{"words": ["c", "b"], "tags": ["B-LOCATION", "O"]}\n'
    )
    assert real_sha256_bytes(swapped_train_bytes) != orig_train_sha
    assert real_sha256_bytes(swapped_dev_bytes) != orig_dev_sha

    # Case A: Hook swaps BOTH train_word.json and dev_word.json on disk immediately after hashing
    # inside standalone prepare_data -> rows MUST still match the verified OLD bytes & digest!
    def _swap_on_hash(data: bytes) -> str:
        digest = real_sha256_bytes(data)
        if data == orig_train_bytes:
            train_p.write_bytes(swapped_train_bytes)
        elif data == orig_dev_bytes:
            dev_p.write_bytes(swapped_dev_bytes)
        return digest

    monkeypatch.setattr(trainer_mod, "sha256_bytes", _swap_on_hash)
    bundle = prepare_data(
        train_p,
        dev_p,
        tok,
        {"max_length": 32, "doc_stride": 8, "allow_oversized_word_truncation": False},
        mode="train",
        expected_train_sha256=orig_train_sha,
        expected_dev_sha256=orig_dev_sha,
    )
    monkeypatch.setattr(trainer_mod, "sha256_bytes", real_sha256_bytes)
    assert bundle["train_split_sha256"] == orig_train_sha
    assert bundle["dev_split_sha256"] == orig_dev_sha
    assert len(bundle["train_rows"]) == 4  # original 4 rows, NOT 1 swapped row!
    assert len(bundle["dev_rows"]) == 2    # original 2 rows, NOT 1 swapped row!
    assert bundle["train_rows"][0][0] == ["Bệnh_nhân", "ở", "Hà_Nội", "."]
    assert bundle["dev_rows"][0][0] == ["Bệnh_nhân", "ở", "Đà_Nẵng", "."]

    # Case B: File already swapped on disk BEFORE prepare_data runs with pinned old SHA -> ValueError!
    with pytest.raises(ValueError, match="Train split raw SHA-256 mismatch"):
        prepare_data(
            train_p,
            dev_p,
            tok,
            {"max_length": 32, "doc_stride": 8, "allow_oversized_word_truncation": False},
            mode="train",
            expected_train_sha256=orig_train_sha,
            expected_dev_sha256=orig_dev_sha,
        )
    train_p.write_bytes(orig_train_bytes)
    with pytest.raises(ValueError, match="Dev split raw SHA-256 mismatch"):
        prepare_data(
            train_p,
            dev_p,
            tok,
            {"max_length": 32, "doc_stride": 8, "allow_oversized_word_truncation": False},
            mode="train",
            expected_train_sha256=orig_train_sha,
            expected_dev_sha256=orig_dev_sha,
        )
    dev_p.write_bytes(orig_dev_bytes)

    # Case C: Default public verify_runtime_provenance NEVER leaks raw split bytes/rows into return dict.
    exp_prov = _live_expected_provenance(cfg_sha, train_p, dev_p)
    pub_verified = verify_runtime_provenance(
        expected_package_dir=exp_prov["expected_package_dir"],
        expected_code_snapshot_id=exp_prov["expected_code_snapshot_id"],
        config_path=cfg_path,
        expected_config_sha256=cfg_sha,
        train_path=train_p,
        expected_train_sha256=orig_train_sha,
        dev_path=dev_p,
        expected_dev_sha256=orig_dev_sha,
    )
    assert "_train_bytes" not in pub_verified and "_dev_bytes" not in pub_verified
    assert "train_rows" not in pub_verified and "dev_rows" not in pub_verified

    # Case D: Mid-run swap inside initialize_runtime (AFTER verify_runtime_provenance passed,
    # BEFORE prepare_data starts) -> trainer.run NEVER reopens train/dev; trains on verified OLD bytes!
    real_init = trainer_mod.initialize_runtime

    def _swap_files_after_verify(cfg, **kwargs):
        train_p.write_bytes(swapped_train_bytes)
        dev_p.write_bytes(swapped_dev_bytes)
        return real_init(cfg, **kwargs)

    monkeypatch.setattr(trainer_mod, "initialize_runtime", _swap_files_after_verify)
    res_mid = trainer_run(
        config_path=cfg_path,
        data_dir=tmp_path / "data",
        run_id="r_mid_swap",
        mode="train",
        device="cpu",
        expected_provenance=exp_prov,
        tokenizer_override=tok,
        model_builder=lambda: _make_tiny_model(len(tok) + 4, 5),
        max_epochs_override=1,
        art_root=root,
    )
    monkeypatch.setattr(trainer_mod, "initialize_runtime", real_init)
    assert res_mid["summary"]["train_split_sha256"] == orig_train_sha
    assert res_mid["summary"]["dev_split_sha256"] == orig_dev_sha
    assert res_mid["summary"]["train_sentences"] == 4
    assert res_mid["summary"]["dev_sentences"] == 2
    # Summary JSON must never contain raw split bytes or raw sentence text.
    summary_text = (res_mid["run_dir"] / "training_summary.json").read_text(encoding="utf-8")
    assert "Bệnh_nhân" not in summary_text and "_train_bytes" not in summary_text

    # Case E: Next trainer.run sees the already-swapped files on disk -> halts BEFORE epoch 1!
    with pytest.raises(ValueError, match="Train split raw SHA-256 mismatch"):
        trainer_run(
            config_path=cfg_path,
            data_dir=tmp_path / "data",
            run_id="r_post_swap_fail",
            mode="train",
            device="cpu",
            expected_provenance=exp_prov,
            tokenizer_override=tok,
            model_builder=lambda: _make_tiny_model(len(tok) + 4, 5),
            max_epochs_override=1,
            art_root=root,
        )
    assert not (root / "checkpoints" / "phobert" / "r_post_swap_fail").exists()


def _create_dir_link(link_path: Path, target_dir: Path) -> None:
    """Create a directory junction on Windows (no admin needed) or symlink on POSIX."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(target_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    else:
        os.symlink(target_dir, link_path, target_is_directory=True)


def _remove_dir_link(link_path: Path) -> None:
    if not os.path.lexists(link_path):
        return
    if os.name == "nt":
        os.rmdir(link_path)
    else:
        os.unlink(link_path)


def test_t013_f05_rejects_junction_or_symlink_escape_and_allows_relocated_artifact_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression test (T013-F05): junctions/symlinks escaping artifact_root are rejected before write,
    while relocating the entire NER_ARTIFACT_ROOT to another valid root still works.
    """
    proj_root = tmp_path / "proj"
    cfg_path, _ = _seed_project_and_config(proj_root)
    _seed_synthetic_splits(tmp_path / "data")
    tok = _create_tiny_phobert_tokenizer(tmp_path / "tok_junc")

    outside = tmp_path / "outside_sibling"
    outside.mkdir(parents=True, exist_ok=True)
    sentinel = outside / "sentinel.txt"
    sentinel.write_bytes(b"untouched\n")

    monkeypatch.setenv("NER_PROJECT_ROOT", str(proj_root))
    monkeypatch.setenv("NER_ARTIFACT_ROOT", str(proj_root))

    # 1. Junction at checkpoints/phobert/_smoke pointing outside artifact_root -> rejected before write!
    smoke_link = proj_root / "checkpoints" / "phobert" / "_smoke"
    _create_dir_link(smoke_link, outside)
    try:
        with pytest.raises(ValueError, match="symlink|junction|escapes"):
            resolve_run_dir("smoke_01", mode="smoke", art_root=proj_root)
        with pytest.raises(ValueError, match="symlink|junction|escapes"):
            resolve_run_dir("train_01", mode="train", art_root=proj_root)
        with pytest.raises(ValueError, match="symlink|junction|escapes"):
            trainer_run(
                config_path=cfg_path,
                data_dir=tmp_path / "data",
                run_id="smoke_01",
                mode="smoke",
                device="cpu",
                tokenizer_override=tok,
                model_builder=lambda: _make_tiny_model(len(tok) + 4, 5),
                art_root=proj_root,
            )
        assert not (outside / "smoke_01").exists()
        assert sentinel.read_bytes() == b"untouched\n"
    finally:
        _remove_dir_link(smoke_link)

    # 2. Junction at checkpoints/phobert/_smoke/<run_id> pointing outside artifact_root -> rejected!
    smoke_link.mkdir(parents=True, exist_ok=True)
    run_link = smoke_link / "smoke_02"
    _create_dir_link(run_link, outside)
    try:
        with pytest.raises(ValueError, match="symlink|junction|escapes"):
            resolve_run_dir("smoke_02", mode="smoke", art_root=proj_root)
        assert sentinel.read_bytes() == b"untouched\n"
    finally:
        _remove_dir_link(run_link)
        smoke_link.rmdir()

    # 3. Junction at checkpoints/phobert pointing outside artifact_root -> rejected for both modes!
    phobert_ckpt_link = proj_root / "checkpoints" / "phobert"
    phobert_ckpt_link.rmdir()
    _create_dir_link(phobert_ckpt_link, outside)
    try:
        for mode in ("smoke", "overfit", "train"):
            with pytest.raises(ValueError, match="symlink|junction|escapes"):
                resolve_run_dir("valid_run_01", mode=mode, art_root=proj_root)
        assert not (outside / "valid_run_01").exists()
        assert sentinel.read_bytes() == b"untouched\n"
    finally:
        _remove_dir_link(phobert_ckpt_link)

    # 4. Positive control: relocating the ENTIRE NER_ARTIFACT_ROOT to a separate valid root succeeds!
    relocated = tmp_path / "relocated_artifacts"
    relocated.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("NER_ARTIFACT_ROOT", str(relocated))

    rel_smoke = resolve_run_dir("smoke_rel_01", mode="smoke")
    rel_train = resolve_run_dir("train_rel_01", mode="train")
    assert rel_smoke == (relocated / "checkpoints" / "phobert" / "_smoke" / "smoke_rel_01").resolve()
    assert rel_train == (relocated / "checkpoints" / "phobert" / "train_rel_01").resolve()

    res_rel = trainer_run(
        config_path=cfg_path,
        data_dir=tmp_path / "data",
        run_id="smoke_rel_01",
        mode="smoke",
        device="cpu",
        tokenizer_override=tok,
        model_builder=lambda: _make_tiny_model(len(tok) + 4, 5),
    )
    assert res_rel["run_dir"] == rel_smoke
    assert (rel_smoke / "training_summary.json").is_file()
    assert not (proj_root / "checkpoints" / "phobert").exists()
    assert sentinel.read_bytes() == b"untouched\n"
