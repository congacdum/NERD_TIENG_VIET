"""Evaluation, strict official-test isolation, and atomic/recoverable handover publishing.

Implements ARCHITECTURE.md sections 4 and 5.5 (T005-F05, T005-F07) and T-012a Group 5 (H01-H08):
- ``predict_rows``: gold-free window decoding across batches with ``model.eval()`` restored in ``finally:``.
- ``evaluate_checkpoint``: enforces all mode/data/checkpoint/output/lock/selection preconditions
  BEFORE loading weights, running inference, or creating any directory/file; records immutable
  ``predictions_sha256`` and ``publish_generation_id`` into ``metrics.json`` upon completion.
- ``build_handover_artifacts``, ``verify_staged_handover_pair``, ``verify_published_handover``,
  ``load_verified_handover_pair``, and ``recover_handover_publish``: single atomic commit point
  on ``manifest.json``, byte-exact mirror copy, swap/provenance rejection, crash-tolerant reader,
  and deterministic recovery.
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Mapping, Sequence

import torch
from torch.utils.data import DataLoader

from .alignment import (
    PhoBERTNERDataset,
    collate_windows,
    extract_batch_window_predictions,
    finalize_split_predictions,
)
from .dataset import (
    HISTORICAL_BASELINE_CRLF_SHA256_REF,
    OFFICIAL_SPLIT_RAW_SHA256_LF,
    VINAI_PHONER_COMMIT_SHA,
    build_label_schema,
    extract_entity_types,
    read_jsonl,
)
from .io_utils import (
    save_json,
    save_jsonl,
    sha256_bytes,
    sha256_canonical_lf,
    sha256_file,
    strict_json_dumps,
    strict_json_loads,
)
from .metrics import (
    analyze_span_errors,
    compute_strict_metrics,
    validate_predictions,
)
from .model import load_inference_bundle, validate_model_config
from .paths import (
    artifact_root,
    data_directory,
    read_json,
    read_prediction_rows,
)
from .trainer import collect_environment_info, validate_run_id

_HEX_CHARS = frozenset("0123456789abcdef")

CHECKSUM_SPEC: dict[str, str] = {
    "phobert_generated_text_json": (
        "sha256 on canonical UTF-8 LF bytes "
        "(verify via git cat-file blob HEAD:<path> if working tree uses CRLF checkout)"
    ),
    "binary_and_external_splits": "sha256 on exact raw bytes",
}


_VALID_PRECISIONS: frozenset[str] = frozenset({"fp16", "fp32"})
_OFFICIAL_TEST_OUTPUT_FILES: tuple[str, ...] = (
    "predictions.jsonl",
    "metrics.json",
    "error_summary.json",
)


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}: {value!r}")
    return value


def _require_non_neg_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an int >= 0, got {value!r}")
    return value


def _require_optional_positive_int(name: str, value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be None or an int >= 1, got {value!r}")
    return value


def _require_precision(name: str, value: Any) -> str:
    if not isinstance(value, str) or value not in _VALID_PRECISIONS:
        raise ValueError(
            f"{name} must be one of {sorted(_VALID_PRECISIONS)}, got {value!r}"
        )
    return value


def _is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _rel_posix(path: Path, base: Path) -> str:
    return path.resolve().relative_to(base.resolve()).as_posix()


def _resolve_safe_relative_path(raw_value: Any, root: Path, field_name: str) -> Path:
    if not isinstance(raw_value, str) or not raw_value or raw_value.strip() != raw_value:
        raise ValueError(f"Invalid relative {field_name}: {raw_value!r}")
    if "\\" in raw_value or "\x00" in raw_value:
        raise ValueError(f"Non-POSIX path forbidden in {field_name}: {raw_value!r}")
    win_p = PureWindowsPath(raw_value)
    posix_p = Path(raw_value)
    if posix_p.is_absolute() or win_p.is_absolute() or win_p.drive or win_p.root:
        raise ValueError(f"Absolute or drive-qualified path forbidden in {field_name}: {raw_value!r}")
    if any(part in ("", ".", "..") for part in raw_value.split("/")):
        raise ValueError(f"Path traversal or empty segment forbidden in {field_name}: {raw_value!r}")
    resolved = (root / raw_value).resolve()
    if not _is_within(resolved, root) or resolved == root.resolve():
        raise ValueError(f"{field_name} escapes artifact root: {raw_value!r}")
    return resolved


def _read_and_hash_json_canonical_lf(path: Path) -> tuple[Any, str]:
    raw_bytes = path.read_bytes()
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        line_no = raw_bytes[: exc.start].count(b"\n") + 1
        raise ValueError(f"{path}:{line_no}: invalid UTF-8 encoding: {exc}") from exc
    canonical = decoded.replace("\r\n", "\n").replace("\r", "\n")
    digest = sha256_bytes(canonical.encode("utf-8"))
    parsed = strict_json_loads(canonical, context=str(path))
    return parsed, digest


def _make_publish_generation_id(run_id: str, checkpoint_sha256: str, predictions_sha256: str) -> str:
    return f"{run_id}:{checkpoint_sha256[:12]}:{predictions_sha256[:12]}"


def _write_temp_file_bytes(directory: Path, target_name: str, payload: bytes) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    tmp_path = directory / f".{target_name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp_path.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


def _write_stdout_utf8(text: str) -> None:
    payload = text if text.endswith("\n") else text + "\n"
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is not None:
        sys.stdout.flush()
        buffer.write(payload.encode("utf-8"))
        buffer.flush()
        return
    sys.stdout.write(payload)
    sys.stdout.flush()


def predict_rows(
    model: torch.nn.Module,
    tokenizer: Any,
    rows: Sequence[tuple[Sequence[str], Sequence[str]]],
    *,
    labels: Sequence[str],
    max_length: int = 256,
    doc_stride: int = 64,
    allow_oversized_word_truncation: bool = False,
    eval_batch_size: int = 32,
    device: str | torch.device = "cpu",
    use_amp: bool = False,
) -> list[dict[str, Any]]:
    """Run gold-free window inference over ``rows`` and merge word-level predictions."""
    _require_bool("allow_oversized_word_truncation", allow_oversized_word_truncation)
    _require_bool("use_amp", use_amp)
    dataset = PhoBERTNERDataset(
        rows,
        tokenizer,
        with_labels=False,
        max_length=max_length,
        doc_stride=doc_stride,
        allow_oversized_word_truncation=allow_oversized_word_truncation,
    )
    pad_token_id = int(tokenizer.pad_token_id)
    loader = DataLoader(
        dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_windows(batch, pad_token_id=pad_token_id),
    )

    target_device = torch.device(device)
    autocast_enabled = bool(use_amp and target_device.type == "cuda")
    was_training = model.training
    grouped: dict[int, list[tuple[int, str]]] = {}
    expected_ids = set(dataset.sentence_lengths.keys())

    try:
        model.eval()
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(target_device)
                attention_mask = batch["attention_mask"].to(target_device)
                with torch.amp.autocast(
                    device_type=target_device.type,
                    dtype=torch.float16,
                    enabled=autocast_enabled,
                ):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask)["logits"]
                assert logits is not None
                extract_batch_window_predictions(
                    logits,
                    batch,
                    labels,
                    grouped,
                    expected_sentence_ids=expected_ids,
                )
    finally:
        model.train(was_training)

    merged = finalize_split_predictions(dataset.sentence_lengths, grouped)
    return [
        {
            "sentence_id": sid,
            "tokens": list(rows[sid][0]),
            "gold_labels": list(rows[sid][1]),
            "pred_labels": merged[sid],
        }
        for sid in range(len(rows))
    ]


def _check_not_official_test_file(
    data_resolved: Path,
    official_test_resolved: Path,
    forbidden_shas: set[str],
    *,
    eval_mode: str,
) -> str:
    if data_resolved == official_test_resolved or data_resolved.name == "test_word.json":
        raise ValueError(
            f"eval_mode={eval_mode!r} is strictly forbidden from reading official test file: {data_resolved}"
        )
    actual_sha = sha256_file(data_resolved)
    if actual_sha in forbidden_shas:
        raise ValueError(
            f"eval_mode={eval_mode!r} detected official test raw SHA-256 ({actual_sha}) in {data_resolved}; refused"
        )
    return actual_sha


def evaluate_checkpoint(
    checkpoint: str | Path,
    data_file: str | Path,
    output_dir: str | Path,
    *,
    split_name: str,
    eval_mode: str,
    expected_data_sha256: str | None = None,
    expected_checkpoint_sha256: str | None = None,
    official_lock: Mapping[str, Any] | None = None,
    official_lock_path: str | Path | None = None,
    approved_selection: Mapping[str, Any] | None = None,
    approved_selection_path: str | Path | None = None,
    official_test_path: str | Path | None = None,
    pinned_official_test_sha256: str = OFFICIAL_SPLIT_RAW_SHA256_LF["test"],
    device: str | torch.device = "cpu",
    eval_batch_size: int = 32,
    use_amp: bool = False,
    art_root: Path | None = None,
    eval_environment: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint with strict pre-inference isolation and immutable provenance output."""
    if eval_mode not in {"smoke", "dev", "official_test"}:
        raise ValueError(
            f"Invalid eval_mode={eval_mode!r}; expected one of 'smoke', 'dev', 'official_test'"
        )
    _require_bool("use_amp", use_amp)

    ckpt_resolved = Path(checkpoint).resolve()
    data_resolved = Path(data_file).resolve()
    out_resolved = Path(output_dir).resolve()
    if not ckpt_resolved.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_resolved}")
    if not data_resolved.is_file():
        raise FileNotFoundError(f"Data split file not found: {data_resolved}")

    active_root = (art_root if art_root is not None else artifact_root()).resolve()
    smoke_root = (active_root / "checkpoints" / "phobert" / "_smoke").resolve()
    results_root = (active_root / "results" / "phobert").resolve()
    handover_dir = (active_root / "handover" / "phobert").resolve()
    official_test_resolved = (
        Path(official_test_path).resolve()
        if official_test_path is not None
        else (data_directory() / "test_word.json").resolve()
    )
    forbidden_test_shas = {
        OFFICIAL_SPLIT_RAW_SHA256_LF["test"],
        HISTORICAL_BASELINE_CRLF_SHA256_REF["test"],
        pinned_official_test_sha256,
    }

    selected_run_id: str | None = None
    actual_data_sha: str
    actual_ckpt_sha: str
    canonical_split_name: str

    # --- Precondition gate: execute ALL checks BEFORE loading model, running inference, or writing files ---
    if eval_mode == "smoke":
        if split_name not in {"smoke", "dev"}:
            raise ValueError(
                f"eval_mode='smoke' only accepts split_name in {{'smoke', 'dev'}}, got {split_name!r}"
            )
        actual_data_sha = _check_not_official_test_file(
            data_resolved, official_test_resolved, forbidden_test_shas, eval_mode="smoke"
        )
        if _is_within(out_resolved, handover_dir) or _is_within(out_resolved, results_root):
            raise ValueError(
                f"eval_mode='smoke' cannot write into handover/ or results/: {out_resolved}"
            )
        if out_resolved == smoke_root or not _is_within(out_resolved, smoke_root):
            raise ValueError(
                f"eval_mode='smoke' output_dir must be strictly inside {smoke_root}, got {out_resolved}"
            )
        actual_ckpt_sha = sha256_file(ckpt_resolved)
        canonical_split_name = split_name

    elif eval_mode == "dev":
        if split_name != "dev":
            raise ValueError(f"eval_mode='dev' requires split_name='dev', got {split_name!r}")
        actual_data_sha = _check_not_official_test_file(
            data_resolved, official_test_resolved, forbidden_test_shas, eval_mode="dev"
        )
        if _is_within(out_resolved, handover_dir):
            raise ValueError(f"eval_mode='dev' cannot write into handover/: {out_resolved}")
        ckpt_root = (active_root / "checkpoints" / "phobert").resolve()
        in_results_dev = (
            _is_within(out_resolved, results_root)
            and out_resolved.name == "dev"
            and out_resolved.parent.parent == results_root
        )
        in_ckpt_dev_eval = (
            _is_within(out_resolved, ckpt_root)
            and out_resolved.name == "dev_eval"
            and out_resolved.parent.parent == ckpt_root
            and not _is_within(out_resolved, smoke_root)
        )
        if not (in_results_dev or in_ckpt_dev_eval):
            raise ValueError(
                f"eval_mode='dev' output_dir must be results/phobert/<run_id>/dev or "
                f"checkpoints/phobert/<run_id>/dev_eval, got {out_resolved}"
            )
        validate_run_id(out_resolved.parent.name)
        actual_ckpt_sha = sha256_file(ckpt_resolved)
        canonical_split_name = "dev"

    else:
        # eval_mode == "official_test" (T005-F05: Step 0 + 5 hard constraints before load/inference/write)
        if split_name not in {"test", "official test"}:
            raise ValueError(
                f"eval_mode='official_test' requires split_name 'test' or 'official test', got {split_name!r}"
            )
        canonical_split_name = "official test"

        # Step 0: Load independent approved_selection and cross-verify caller's official_lock against it.
        if approved_selection is None:
            sel_path = (
                Path(approved_selection_path)
                if approved_selection_path is not None
                else active_root / "checkpoints" / "phobert" / "official_test_selection.json"
            )
            if not sel_path.is_file():
                raise ValueError(
                    f"Missing independent T-015 selection record: {sel_path}"
                )
            selection_data = read_json(sel_path)
        else:
            selection_data = dict(approved_selection)

        required_sel_keys = (
            "selected_run_id",
            "approved_official_lock_path",
            "approved_official_lock_sha256",
            "approved_checkpoint_sha256",
            "approved_official_test_sha256",
            "vinai_source_revision",
        )
        missing_sel = [key for key in required_sel_keys if key not in selection_data]
        if missing_sel:
            raise ValueError(f"approved_selection missing required keys: {missing_sel}")

        if official_lock_path is None:
            raise ValueError(
                "official_lock_path is required for eval_mode='official_test' to verify lock SHA-256"
            )
        lock_path_resolved = Path(official_lock_path).resolve()
        if not lock_path_resolved.is_file():
            raise ValueError(f"official_lock_path does not exist: {lock_path_resolved}")

        expected_lock_path = _resolve_safe_relative_path(
            selection_data["approved_official_lock_path"],
            active_root,
            "approved_official_lock_path",
        )
        if lock_path_resolved != expected_lock_path:
            raise ValueError(
                f"official_lock_path mismatch vs approved_selection: "
                f"caller={lock_path_resolved} != approved={expected_lock_path}"
            )
        disk_lock_data, actual_lock_sha = _read_and_hash_json_canonical_lf(lock_path_resolved)
        if actual_lock_sha != selection_data["approved_official_lock_sha256"]:
            raise ValueError(
                f"official_lock SHA-256 mismatch vs approved_selection: "
                f"observed={actual_lock_sha} != approved={selection_data['approved_official_lock_sha256']}"
            )
        if not isinstance(disk_lock_data, Mapping):
            raise ValueError(f"{lock_path_resolved}: official_lock must be a JSON object")
        if official_lock is not None and dict(official_lock) != dict(disk_lock_data):
            raise ValueError(
                "Caller-supplied official_lock mapping does not match verified official_lock file"
            )
        lock_data = dict(disk_lock_data)

        raw_selected_run = selection_data["selected_run_id"]
        if not isinstance(raw_selected_run, str):
            raise ValueError(f"approved_selection.selected_run_id must be a str, got {raw_selected_run!r}")
        selected_run_id = validate_run_id(raw_selected_run)
        if lock_data.get("locked_run_id") != selected_run_id:
            raise ValueError(
                f"official_lock.locked_run_id={lock_data.get('locked_run_id')!r} != "
                f"approved_selection.selected_run_id={selected_run_id!r}"
            )
        if lock_data.get("locked_checkpoint_sha256") != selection_data["approved_checkpoint_sha256"]:
            raise ValueError("official_lock.locked_checkpoint_sha256 mismatch vs approved_selection")
        if lock_data.get("locked_official_test_sha256") != selection_data["approved_official_test_sha256"]:
            raise ValueError("official_lock.locked_official_test_sha256 mismatch vs approved_selection")

        # Constraint 1: Explicit 64-hex SHA arguments required.
        if not _is_valid_sha256(expected_data_sha256):
            raise ValueError(
                f"expected_data_sha256 must be a 64-char hex SHA-256, got {expected_data_sha256!r}"
            )
        if not _is_valid_sha256(expected_checkpoint_sha256):
            raise ValueError(
                f"expected_checkpoint_sha256 must be a 64-char hex SHA-256, got {expected_checkpoint_sha256!r}"
            )

        # Constraint 2: Bind data_file to pinned official test SHA and filename.
        approved_test_sha = str(selection_data["approved_official_test_sha256"])
        if (
            expected_data_sha256 != approved_test_sha
            or approved_test_sha != pinned_official_test_sha256
        ):
            raise ValueError(
                f"expected_data_sha256 ({expected_data_sha256}) does not match pinned official test SHA ({pinned_official_test_sha256})"
            )
        if data_resolved.name != "test_word.json":
            raise ValueError(
                f"eval_mode='official_test' requires filename 'test_word.json', got {data_resolved.name!r}"
            )
        actual_data_sha = sha256_file(data_resolved)
        if actual_data_sha != expected_data_sha256:
            raise ValueError(
                f"Observed raw SHA-256 of {data_resolved} ({actual_data_sha}) != expected ({expected_data_sha256})"
            )

        # Constraint 3: Bind checkpoint to exact locked run checkpoint (never _smoke or another run).
        if _is_within(ckpt_resolved, smoke_root):
            raise ValueError(f"Smoke checkpoint is forbidden in official_test: {ckpt_resolved}")
        locked_ckpt_rel = lock_data.get("locked_checkpoint_path")
        if not isinstance(locked_ckpt_rel, str) or not locked_ckpt_rel:
            raise ValueError("official_lock missing 'locked_checkpoint_path'")
        expected_ckpt_path = (active_root / locked_ckpt_rel).resolve()
        canonical_run_ckpt = (active_root / "checkpoints" / "phobert" / selected_run_id / "best.pt").resolve()
        if ckpt_resolved != expected_ckpt_path or ckpt_resolved != canonical_run_ckpt:
            raise ValueError(
                f"Checkpoint path mismatch: caller={ckpt_resolved}, locked={expected_ckpt_path}, "
                f"approved_run={canonical_run_ckpt}"
            )
        if expected_checkpoint_sha256 != lock_data["locked_checkpoint_sha256"]:
            raise ValueError(
                f"expected_checkpoint_sha256 ({expected_checkpoint_sha256}) != "
                f"locked_checkpoint_sha256 ({lock_data['locked_checkpoint_sha256']})"
            )
        actual_ckpt_sha = sha256_file(ckpt_resolved)
        if actual_ckpt_sha != expected_checkpoint_sha256:
            raise ValueError(
                f"Observed raw SHA-256 of checkpoint ({actual_ckpt_sha}) != expected ({expected_checkpoint_sha256})"
            )

        # Constraint 4: Bind output_dir strictly to results/phobert/<selected_run_id>/test.
        expected_out = (results_root / selected_run_id / "test").resolve()
        if _is_within(out_resolved, handover_dir) or out_resolved != expected_out:
            raise ValueError(
                f"eval_mode='official_test' output_dir must be {expected_out}, got {out_resolved}"
            )

        # Enforce strictly one-time official_test execution: refuse overwrite BEFORE model load.
        existing_official = [
            fname for fname in _OFFICIAL_TEST_OUTPUT_FILES if (out_resolved / fname).exists()
        ]
        if existing_official:
            raise FileExistsError(
                f"Official test output already exists in {out_resolved} ({existing_official}). "
                "Official test evaluation is strictly one-time and will not overwrite completed files."
            )

    # Constraint 5: Load inference bundle and cross-verify checkpoint run_id BEFORE inference/writes.
    bundle = load_inference_bundle(ckpt_resolved, device=device)
    meta = bundle["checkpoint_metadata"]
    ckpt_run_id = str(meta["run_id"])
    if selected_run_id is not None and ckpt_run_id != selected_run_id:
        raise ValueError(
            f"Checkpoint internal run_id={ckpt_run_id!r} != approved selected_run_id={selected_run_id!r}"
        )

    # All preconditions passed -> read split, run inference, validate, score, and write outputs.
    official_rows = read_jsonl(data_resolved)
    labels = bundle["labels"]
    entity_types = extract_entity_types(labels)
    model_cfg = validate_model_config(bundle["model_config"])

    pred_rows = predict_rows(
        bundle["model"],
        bundle["tokenizer"],
        official_rows,
        labels=labels,
        max_length=model_cfg["max_length"],
        doc_stride=model_cfg["doc_stride"],
        allow_oversized_word_truncation=model_cfg["allow_oversized_word_truncation"],
        eval_batch_size=eval_batch_size,
        device=device,
        use_amp=use_amp,
    )
    validated_rows = validate_predictions(pred_rows, official_rows, labels, allow_reordered=False)
    strict_metrics = compute_strict_metrics(validated_rows, entity_types)
    error_summary = analyze_span_errors(validated_rows, entity_types, max_examples=20)

    out_resolved.mkdir(parents=True, exist_ok=True)
    predictions_path = out_resolved / "predictions.jsonl"
    metrics_path = out_resolved / "metrics.json"
    error_summary_path = out_resolved / "error_summary.json"

    save_jsonl(predictions_path, validated_rows)
    predictions_sha256 = sha256_canonical_lf(predictions_path)
    publish_generation_id = _make_publish_generation_id(
        ckpt_run_id, actual_ckpt_sha, predictions_sha256
    )

    train_cfg = meta.get("train_config", {})
    rel_metrics_path = (
        _rel_posix(metrics_path, active_root)
        if _is_within(metrics_path, active_root)
        else metrics_path.name
    )
    rel_preds_path = (
        _rel_posix(predictions_path, active_root)
        if _is_within(predictions_path, active_root)
        else predictions_path.name
    )

    if eval_environment is not None:
        eval_env_info = dict(eval_environment)
    else:
        eval_device = torch.device(device)
        eval_env_info = collect_environment_info(eval_device)
        eval_env_info["precision"] = (
            "fp16" if (use_amp and eval_device.type == "cuda") else "fp32"
        )

    metrics_payload: dict[str, Any] = {
        "model_id": str(train_cfg.get("model_id", "phobert_base_v1_linear_seed42")),
        "config_id": str(train_cfg.get("config_id", "default")),
        "run_id": ckpt_run_id,
        "code_snapshot_id": str(meta["code_snapshot_id"]),
        "config_sha256": str(meta["config_sha256"]),
        "dataset": "PhoNER_COVID19",
        "dataset_level": "word",
        "split": canonical_split_name,
        "sentences": int(strict_metrics["sentences"]),
        "gold_support_field": "gold",
        "evaluation_protocol": strict_metrics["evaluation_protocol"],
        "micro": strict_metrics["micro"],
        "per_type": strict_metrics["per_type"],
        "invalid_bio_summary": strict_metrics["invalid_bio_summary"],
        "checkpoint_sha256": actual_ckpt_sha,
        "test_split_sha256": actual_data_sha,
        "predictions_sha256": predictions_sha256,
        "publish_generation_id": publish_generation_id,
        "source_metrics_path": rel_metrics_path,
        "predictions_path": rel_preds_path,
        "evaluation_environment": eval_env_info,
    }

    save_json(error_summary_path, error_summary)
    save_json(metrics_path, metrics_payload)

    return {
        "metrics": metrics_payload,
        "error_summary": error_summary,
        "metrics_path": metrics_path,
        "predictions_path": predictions_path,
        "error_summary_path": error_summary_path,
    }


def _validate_handover_manifest_structure(
    manifest: Mapping[str, Any],
    art_root: Path,
) -> dict[str, Any]:
    required_top = (
        "format_version",
        "paths_relative_to",
        "checksum_spec",
        "dataset",
        "test_sentences",
        "evaluation_protocol",
        "verified_environment",
        "models",
    )
    missing = [key for key in required_top if key not in manifest]
    if missing:
        raise ValueError(f"Handover manifest missing required top-level keys: {missing}")

    if manifest["paths_relative_to"] != "project root":
        raise ValueError(
            f"manifest.paths_relative_to must be 'project root', got {manifest['paths_relative_to']!r}"
        )

    checksum_spec = manifest["checksum_spec"]
    if not isinstance(checksum_spec, Mapping) or set(checksum_spec.keys()) != set(CHECKSUM_SPEC.keys()):
        raise ValueError("manifest.checksum_spec must define both required checksum classes")

    verified_env = manifest["verified_environment"]
    if not isinstance(verified_env, Mapping):
        raise ValueError("manifest.verified_environment must be a mapping")
    for env_key in ("code_commit", "training_environment", "evaluation_environment"):
        if env_key not in verified_env:
            raise ValueError(f"manifest.verified_environment missing {env_key!r}")
    if not isinstance(verified_env["training_environment"], Mapping) or not isinstance(
        verified_env["evaluation_environment"], Mapping
    ):
        raise ValueError("training_environment and evaluation_environment must be separate mappings")

    dataset = manifest["dataset"]
    if not isinstance(dataset, Mapping):
        raise ValueError("manifest.dataset must be a mapping")
    vinai_rev = dataset.get("vinai_source_revision")
    if not isinstance(vinai_rev, str) or not vinai_rev.strip():
        raise ValueError("manifest.dataset missing non-empty 'vinai_source_revision'")
    for sha_group in ("raw_sha256_lf", "historical_baseline_crlf_sha256"):
        group_map = dataset.get(sha_group)
        if not isinstance(group_map, Mapping):
            raise ValueError(f"manifest.dataset.{sha_group} must be a mapping")
        for split_key in ("train", "dev", "test"):
            if not _is_valid_sha256(group_map.get(split_key)):
                raise ValueError(
                    f"manifest.dataset.{sha_group}[{split_key!r}] must be a 64-char hex SHA-256"
                )

    models = manifest["models"]
    if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], Mapping):
        raise ValueError("manifest.models must contain exactly one model entry")

    entry = dict(models[0])
    model_precision = _require_precision("manifest.models[0].precision", entry.get("precision"))
    train_env_precision = _require_precision(
        "manifest.verified_environment.training_environment.precision",
        verified_env["training_environment"].get("precision"),
    )
    if train_env_precision != model_precision:
        raise ValueError(
            f"manifest precision mismatch: model={model_precision!r} != "
            f"training_environment={train_env_precision!r}"
        )
    _require_non_neg_int(
        "manifest.models[0].global_optimizer_steps",
        entry.get("global_optimizer_steps"),
    )
    _require_non_neg_int(
        "manifest.models[0].amp_skipped_steps",
        entry.get("amp_skipped_steps"),
    )
    _require_optional_positive_int(
        "manifest.models[0].resumed_from_epoch",
        entry.get("resumed_from_epoch"),
    )
    _require_bool(
        "manifest.models[0].hardware_changed",
        entry.get("hardware_changed"),
    )

    # Never allow absolute artifact root paths to leak into manifest JSON.
    serialized_manifest = strict_json_dumps(manifest)
    root_str = str(art_root.resolve())
    root_posix = art_root.resolve().as_posix()
    if root_str in serialized_manifest or root_posix in serialized_manifest:
        raise ValueError("Handover manifest must not contain absolute root paths")

    return entry


def verify_staged_handover_pair(
    metrics_tmp_path: str | Path,
    manifest_tmp_path: str | Path,
    art_root: str | Path,
    *,
    expected_source_metrics_bytes: bytes | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate staged ``.tmp`` handover pair and ALL referenced artifacts BEFORE any ``os.replace`` commit."""
    root = Path(art_root).resolve()
    metrics_p = Path(metrics_tmp_path)
    manifest_p = Path(manifest_tmp_path)

    metrics_bytes = metrics_p.read_bytes()
    if expected_source_metrics_bytes is not None and metrics_bytes != expected_source_metrics_bytes:
        raise ValueError("Staged metrics.json bytes differ from immutable source metrics.json")

    metrics_data = read_json(metrics_p)
    manifest_data = read_json(manifest_p)
    if not isinstance(metrics_data, Mapping) or not isinstance(manifest_data, Mapping):
        raise ValueError("Staged handover files must be JSON objects")

    model_entry = _validate_handover_manifest_structure(manifest_data, root)

    if model_entry.get("metrics_path") != "handover/phobert/metrics.json":
        raise ValueError(
            f"manifest metrics_path must be 'handover/phobert/metrics.json', "
            f"got {model_entry.get('metrics_path')!r}"
        )

    for sha_field in (
        "metrics_sha256",
        "source_metrics_sha256",
        "checkpoint_sha256",
        "predictions_sha256",
    ):
        if not _is_valid_sha256(model_entry.get(sha_field)):
            raise ValueError(
                f"manifest {sha_field} must be a 64-char hex SHA-256, got {model_entry.get(sha_field)!r}"
            )

    run_id = model_entry.get("run_id")
    if not isinstance(run_id, str):
        raise ValueError(f"manifest run_id must be a str, got {run_id!r}")
    validate_run_id(run_id)

    actual_metrics_sha = sha256_canonical_lf(metrics_p)
    if actual_metrics_sha != model_entry["metrics_sha256"]:
        raise ValueError(
            f"Staged metrics SHA-256 ({actual_metrics_sha}) != manifest metrics_sha256 "
            f"({model_entry['metrics_sha256']})"
        )
    if model_entry["metrics_sha256"] != model_entry["source_metrics_sha256"]:
        raise ValueError("Manifest metrics_sha256 must equal source_metrics_sha256")
    if metrics_data.get("run_id") != run_id:
        raise ValueError("Staged metrics run_id does not match manifest run_id")
    if metrics_data.get("code_snapshot_id") != model_entry.get("code_snapshot_id"):
        raise ValueError("Staged metrics code_snapshot_id does not match manifest")
    if metrics_data.get("config_sha256") != model_entry.get("config_sha256"):
        raise ValueError("Staged metrics config_sha256 does not match manifest")
    if metrics_data.get("publish_generation_id") != model_entry.get("publish_generation_id"):
        raise ValueError(
            "Staged metrics publish_generation_id does not match manifest publish_generation_id"
        )
    expected_gen_id = _make_publish_generation_id(
        run_id,
        model_entry["checkpoint_sha256"],
        model_entry["predictions_sha256"],
    )
    if model_entry.get("publish_generation_id") != expected_gen_id:
        raise ValueError(
            f"Manifest publish_generation_id ({model_entry.get('publish_generation_id')!r}) "
            f"!= expected ({expected_gen_id!r})"
        )
    if metrics_data.get("sentences") != manifest_data.get("test_sentences"):
        raise ValueError("Staged metrics sentences count does not match manifest test_sentences")
    if manifest_data["dataset"]["raw_sha256_lf"]["test"] != metrics_data.get("test_split_sha256"):
        raise ValueError("Manifest dataset.raw_sha256_lf.test does not match metrics test_split_sha256")

    # Verify immutable source metrics.json (canonical UTF-8 LF checksum group).
    source_path = _resolve_safe_relative_path(
        model_entry.get("source_metrics_path"), root, "source_metrics_path"
    )
    if not source_path.is_file():
        raise ValueError(f"Immutable source metrics file missing: {source_path}")
    if sha256_canonical_lf(source_path) != model_entry["source_metrics_sha256"]:
        raise ValueError("Immutable source metrics SHA-256 does not match manifest")

    # Verify referenced checkpoint artifact (exact raw bytes checksum group).
    ckpt_path = _resolve_safe_relative_path(
        model_entry.get("checkpoint_path"), root, "checkpoint_path"
    )
    if not ckpt_path.is_file():
        raise ValueError(f"Referenced checkpoint file missing: {ckpt_path}")
    actual_ckpt_sha = sha256_file(ckpt_path)
    if actual_ckpt_sha != model_entry["checkpoint_sha256"]:
        raise ValueError(
            f"Referenced checkpoint raw SHA-256 mismatch: "
            f"observed={actual_ckpt_sha} != manifest={model_entry['checkpoint_sha256']}"
        )
    if metrics_data.get("checkpoint_sha256") != model_entry["checkpoint_sha256"]:
        raise ValueError("Staged metrics checkpoint_sha256 does not match manifest checkpoint_sha256")

    # Verify referenced predictions.jsonl artifact (canonical UTF-8 LF checksum group).
    preds_path = _resolve_safe_relative_path(
        model_entry.get("predictions_path"), root, "predictions_path"
    )
    if not preds_path.is_file():
        raise ValueError(f"Referenced predictions file missing: {preds_path}")
    actual_preds_sha = sha256_canonical_lf(preds_path)
    if actual_preds_sha != model_entry["predictions_sha256"]:
        raise ValueError(
            f"Referenced predictions canonical LF SHA-256 mismatch: "
            f"observed={actual_preds_sha} != manifest={model_entry['predictions_sha256']}"
        )
    if metrics_data.get("predictions_sha256") != model_entry["predictions_sha256"]:
        raise ValueError("Staged metrics predictions_sha256 does not match manifest predictions_sha256")

    return dict(metrics_data), dict(manifest_data)


def verify_published_handover(
    handover_dir: str | Path,
    art_root: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify published ``handover/phobert/{metrics.json, manifest.json}`` with zero ``.tmp`` debris."""
    h_dir = Path(handover_dir).resolve()
    root = Path(art_root).resolve()

    leftover_tmps = sorted(p.name for p in h_dir.glob("*.tmp"))
    if leftover_tmps:
        raise ValueError(f"Handover directory contains leftover temp files: {leftover_tmps}")

    metrics_path = h_dir / "metrics.json"
    manifest_path = h_dir / "manifest.json"
    if not manifest_path.is_file() or not metrics_path.is_file():
        raise ValueError(f"Missing published handover files in {h_dir}")

    return verify_staged_handover_pair(metrics_path, manifest_path, root)


def load_verified_handover_pair(
    handover_dir: str | Path,
    art_root: str | Path,
    *,
    allow_source_fallback: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a generation-consistent ``(metrics, manifest)`` pair keyed by ``manifest.json``.

    - Never returns a mixed-generation pair (e.g., manifest G2 + stale mirror metrics G1).
    - When ``allow_source_fallback=False`` (default verifier/reader mode): raises
      ``ValueError("INCOMPLETE_PUBLISH")`` if mirror metrics do not match manifest.
    - When ``allow_source_fallback=True``: reads immutable ``source_metrics_path`` without
      mutating disk, returning the G2 pair ONLY if source matches ``manifest.metrics_sha256``,
      ``run_id``, and ``publish_generation_id``.
    """
    _require_bool("allow_source_fallback", allow_source_fallback)
    h_dir = Path(handover_dir).resolve()
    root = Path(art_root).resolve()

    manifest_path = h_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Handover manifest not found: {manifest_path}")
    manifest_data = read_json(manifest_path)
    if not isinstance(manifest_data, Mapping):
        raise ValueError(f"{manifest_path}: manifest must be a JSON object")

    model_entry = _validate_handover_manifest_structure(manifest_data, root)
    expected_sha = model_entry.get("metrics_sha256")
    expected_source_sha = model_entry.get("source_metrics_sha256")
    expected_run = model_entry.get("run_id")
    expected_gen = model_entry.get("publish_generation_id")
    if expected_sha != expected_source_sha:
        raise ValueError("Manifest metrics_sha256 and source_metrics_sha256 diverge")

    mirror_path = h_dir / "metrics.json"
    mirror_ok = False
    mirror_data: dict[str, Any] | None = None
    if mirror_path.is_file():
        try:
            actual_mirror_sha = sha256_canonical_lf(mirror_path)
            if actual_mirror_sha == expected_sha:
                candidate = read_json(mirror_path)
                if (
                    isinstance(candidate, Mapping)
                    and candidate.get("run_id") == expected_run
                    and candidate.get("publish_generation_id") == expected_gen
                ):
                    mirror_data = dict(candidate)
                    mirror_ok = True
        except ValueError:
            mirror_ok = False

    if mirror_ok and mirror_data is not None:
        return mirror_data, dict(manifest_data)

    if not allow_source_fallback:
        raise ValueError(
            "INCOMPLETE_PUBLISH: handover/phobert/metrics.json does not match "
            "manifest.json generation/SHA-256"
        )

    source_path = _resolve_safe_relative_path(
        model_entry.get("source_metrics_path"), root, "source_metrics_path"
    )
    if not source_path.is_file():
        raise ValueError(f"Immutable source metrics file missing for fallback: {source_path}")

    actual_source_sha = sha256_canonical_lf(source_path)
    if actual_source_sha != expected_sha:
        raise ValueError(
            f"Fallback source metrics SHA-256 mismatch: observed={actual_source_sha} != expected={expected_sha}"
        )
    source_data = read_json(source_path)
    if (
        not isinstance(source_data, Mapping)
        or source_data.get("run_id") != expected_run
        or source_data.get("publish_generation_id") != expected_gen
    ):
        raise ValueError("Fallback source metrics metadata mismatch vs manifest")

    return dict(source_data), dict(manifest_data)


def recover_handover_publish(
    handover_dir: str | Path,
    art_root: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recover an interrupted publish by restoring mirror ``metrics.json`` from verified source."""
    h_dir = Path(handover_dir).resolve()
    root = Path(art_root).resolve()

    manifest_path = h_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cannot recover without manifest.json: {manifest_path}")
    manifest_data = read_json(manifest_path)
    model_entry = _validate_handover_manifest_structure(manifest_data, root)

    expected_sha = model_entry["metrics_sha256"]
    if expected_sha != model_entry["source_metrics_sha256"]:
        raise ValueError("Manifest metrics_sha256 != source_metrics_sha256; cannot recover")

    source_path = _resolve_safe_relative_path(
        model_entry.get("source_metrics_path"), root, "source_metrics_path"
    )
    if not source_path.is_file():
        raise ValueError(f"Missing immutable source metrics for recovery: {source_path}")

    actual_source_sha = sha256_canonical_lf(source_path)
    if actual_source_sha != expected_sha:
        raise ValueError(
            f"Source metrics tampered during recovery: observed={actual_source_sha} != expected={expected_sha}"
        )
    source_data = read_json(source_path)
    if (
        source_data.get("run_id") != model_entry["run_id"]
        or source_data.get("publish_generation_id") != model_entry["publish_generation_id"]
    ):
        raise ValueError("Source metrics run_id/publish_generation_id mismatch vs manifest")

    source_bytes = source_path.read_bytes()
    tmp_mirror = _write_temp_file_bytes(h_dir, "metrics.json", source_bytes)
    try:
        os.replace(tmp_mirror, h_dir / "metrics.json")
    except BaseException:
        if tmp_mirror.exists():
            tmp_mirror.unlink(missing_ok=True)
        raise

    # Clean up any stale temporary files left by an earlier interrupted publish.
    for stale_tmp in list(h_dir.glob("*.tmp")):
        stale_tmp.unlink(missing_ok=True)

    return verify_published_handover(h_dir, root)


def build_handover_artifacts(
    run_id: str,
    art_root: str | Path,
    official_split_paths: Mapping[str, str | Path],
    *,
    pinned_split_sha256: Mapping[str, str] = OFFICIAL_SPLIT_RAW_SHA256_LF,
    pinned_vinai_revision: str = VINAI_PHONER_COMMIT_SHA,
    code_commit: str | None = None,
    eval_environment: Mapping[str, Any] | None = None,
    checkpoint_metadata_loader: Callable[[Path], Mapping[str, Any]] | None = None,
    post_stage_hook: Callable[[Path, Path], None] | None = None,
    post_replace_hook: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    """Cross-verify all run provenance/SHAs and publish handover pair via Single Atomic Commit Point."""
    clean_run_id = validate_run_id(run_id)
    root = Path(art_root).resolve()
    run_ckpt_dir = root / "checkpoints" / "phobert" / clean_run_id
    run_test_dir = root / "results" / "phobert" / clean_run_id / "test"
    handover_dir = root / "handover" / "phobert"

    for split_key in ("train", "dev", "test"):
        if split_key not in official_split_paths:
            raise ValueError(f"official_split_paths missing {split_key!r}")

    train_split_path = Path(official_split_paths["train"]).resolve()
    dev_split_path = Path(official_split_paths["dev"]).resolve()
    test_split_path = Path(official_split_paths["test"]).resolve()

    # Step 1: Verify independent selection record & run official lock.
    selection_path = root / "checkpoints" / "phobert" / "official_test_selection.json"
    if not selection_path.is_file():
        raise ValueError(f"Missing official_test_selection.json: {selection_path}")
    selection = read_json(selection_path)
    if selection.get("selected_run_id") != run_id:
        raise ValueError(
            f"run_id={run_id!r} != official_test_selection.selected_run_id={selection.get('selected_run_id')!r}"
        )

    lock_path = (run_ckpt_dir / "official_lock.json").resolve()
    if not lock_path.is_file():
        raise ValueError(f"Missing official_lock.json: {lock_path}")
    expected_lock_path = (root / selection["approved_official_lock_path"]).resolve()
    if lock_path != expected_lock_path:
        raise ValueError("official_lock path mismatch vs official_test_selection.json")
    if sha256_canonical_lf(lock_path) != selection["approved_official_lock_sha256"]:
        raise ValueError("official_lock SHA-256 mismatch vs official_test_selection.json")
    official_lock = read_json(lock_path)
    if official_lock.get("locked_run_id") != run_id:
        raise ValueError("official_lock locked_run_id mismatch")
    if selection.get("vinai_source_revision") != pinned_vinai_revision:
        raise ValueError("vinai_source_revision mismatch vs pinned revision")

    # Load all 4 provenance-bearing artifacts.
    best_path = (run_ckpt_dir / "best.pt").resolve()
    training_summary_path = (run_ckpt_dir / "training_summary.json").resolve()
    validation_metrics_path = (run_ckpt_dir / "validation_metrics.json").resolve()
    source_metrics_path = (run_test_dir / "metrics.json").resolve()
    predictions_path = (run_test_dir / "predictions.jsonl").resolve()

    for required_file in (
        best_path,
        training_summary_path,
        validation_metrics_path,
        source_metrics_path,
        predictions_path,
    ):
        if not required_file.is_file():
            raise ValueError(f"Missing required run artifact: {required_file}")

    if checkpoint_metadata_loader is not None:
        ckpt_meta = dict(checkpoint_metadata_loader(best_path))
    else:
        raw_ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
        ckpt_meta = {k: v for k, v in raw_ckpt.items() if k != "model_state"}

    train_summary = read_json(training_summary_path)
    val_metrics = read_json(validation_metrics_path)
    source_metrics = read_json(source_metrics_path)

    # Cross-check run_id, code_snapshot_id, config_sha256 across ALL 4 artifacts.
    provenance_records = {
        "best.pt": ckpt_meta,
        "training_summary.json": train_summary,
        "validation_metrics.json": val_metrics,
        "source metrics.json": source_metrics,
    }
    expected_code_snap = ckpt_meta.get("code_snapshot_id")
    expected_cfg_sha = ckpt_meta.get("config_sha256")
    if not expected_code_snap or not expected_cfg_sha:
        raise ValueError("best.pt metadata missing code_snapshot_id or config_sha256")

    for rec_name, rec in provenance_records.items():
        if rec.get("run_id") != run_id:
            raise ValueError(
                f"Provenance run_id mismatch in {rec_name}: {rec.get('run_id')!r} != {run_id!r}"
            )
        if rec.get("code_snapshot_id") != expected_code_snap:
            raise ValueError(
                f"Provenance code_snapshot_id mismatch in {rec_name}: "
                f"{rec.get('code_snapshot_id')!r} != {expected_code_snap!r}"
            )
        if rec.get("config_sha256") != expected_cfg_sha:
            raise ValueError(
                f"Provenance config_sha256 mismatch in {rec_name}: "
                f"{rec.get('config_sha256')!r} != {expected_cfg_sha!r}"
            )

    # Verify exact raw SHA-256 of train, dev, test splits (never line-normalized!).
    actual_train_sha = sha256_file(train_split_path)
    actual_dev_sha = sha256_file(dev_split_path)
    actual_test_sha = sha256_file(test_split_path)

    if actual_train_sha != pinned_split_sha256["train"] or train_summary.get("train_split_sha256") != actual_train_sha:
        raise ValueError(
            f"Train split raw SHA-256 mismatch: disk={actual_train_sha}, "
            f"pinned={pinned_split_sha256['train']}, summary={train_summary.get('train_split_sha256')}"
        )
    if actual_dev_sha != pinned_split_sha256["dev"] or train_summary.get("dev_split_sha256") != actual_dev_sha:
        raise ValueError(
            f"Dev split raw SHA-256 mismatch: disk={actual_dev_sha}, "
            f"pinned={pinned_split_sha256['dev']}, summary={train_summary.get('dev_split_sha256')}"
        )
    if (
        actual_test_sha != pinned_split_sha256["test"]
        or source_metrics.get("test_split_sha256") != actual_test_sha
        or official_lock.get("locked_official_test_sha256") != actual_test_sha
        or selection.get("approved_official_test_sha256") != actual_test_sha
    ):
        raise ValueError(
            f"Test split raw SHA-256 mismatch: disk={actual_test_sha}, pinned={pinned_split_sha256['test']}"
        )

    # Verify raw SHA-256 of best.pt on disk against all records.
    actual_ckpt_sha = sha256_file(best_path)
    if (
        actual_ckpt_sha != source_metrics.get("checkpoint_sha256")
        or actual_ckpt_sha != official_lock.get("locked_checkpoint_sha256")
        or actual_ckpt_sha != selection.get("approved_checkpoint_sha256")
    ):
        raise ValueError(
            f"Checkpoint raw SHA-256 mismatch: disk={actual_ckpt_sha}, "
            f"metrics={source_metrics.get('checkpoint_sha256')}, "
            f"lock={official_lock.get('locked_checkpoint_sha256')}, "
            f"selection={selection.get('approved_checkpoint_sha256')}"
        )

    # Validate predictions.jsonl schema + exact match against official test + canonical LF SHA-256 (H04, H08).
    train_rows = read_jsonl(train_split_path)
    test_rows = read_jsonl(test_split_path)
    labels, _ = build_label_schema(train_rows)
    entity_types = extract_entity_types(labels)

    pred_rows = read_prediction_rows(predictions_path)
    validate_predictions(pred_rows, test_rows, labels, allow_reordered=False)

    actual_pred_sha = sha256_canonical_lf(predictions_path)
    recorded_pred_sha = source_metrics.get("predictions_sha256")
    if actual_pred_sha != recorded_pred_sha:
        raise ValueError(
            f"predictions.jsonl canonical LF SHA-256 mismatch: "
            f"observed={actual_pred_sha} != recorded={recorded_pred_sha}"
        )

    # Verify publish_generation_id pre-recorded by evaluate_checkpoint in source metrics.json.
    expected_gen_id = _make_publish_generation_id(run_id, actual_ckpt_sha, actual_pred_sha)
    recorded_gen_id = source_metrics.get("publish_generation_id")
    if recorded_gen_id != expected_gen_id:
        raise ValueError(
            f"publish_generation_id mismatch: recorded={recorded_gen_id!r} != expected={expected_gen_id!r}"
        )

    if source_metrics.get("sentences") != len(test_rows):
        raise ValueError(
            f"source metrics sentences ({source_metrics.get('sentences')}) != len(test_rows) ({len(test_rows)})"
        )

    # Capture immutable source metrics bytes verbatim (byte-exact mirror copy!).
    source_metrics_bytes = source_metrics_path.read_bytes()
    source_metrics_sha256 = sha256_canonical_lf(source_metrics_path)

    model_cfg = validate_model_config(ckpt_meta.get("model_config", {}))
    train_cfg = dict(ckpt_meta.get("train_config", {}))

    train_env = dict(train_summary.get("training_environment", {}))
    train_precision = _require_precision(
        "training_summary.precision",
        train_summary.get("precision", train_env.get("precision")),
    )
    if "precision" in train_env and train_env["precision"] != train_precision:
        raise ValueError(
            f"training_summary precision mismatch: top={train_precision!r} != "
            f"training_environment={train_env['precision']!r}"
        )
    train_env["precision"] = train_precision
    global_opt_steps = _require_non_neg_int(
        "training_summary.global_optimizer_steps",
        train_summary.get("global_optimizer_steps"),
    )
    amp_skipped_steps = _require_non_neg_int(
        "training_summary.amp_skipped_steps",
        train_summary.get("amp_skipped_steps"),
    )
    resumed_from_epoch = _require_optional_positive_int(
        "training_summary.resumed_from_epoch",
        train_summary.get("resumed_from_epoch"),
    )
    hardware_changed = _require_bool(
        "training_summary.hardware_changed",
        train_summary.get("hardware_changed", False),
    )

    eval_env = (
        dict(eval_environment)
        if eval_environment is not None
        else dict(source_metrics.get("evaluation_environment", {}))
    )
    resolved_code_commit = (
        code_commit
        or str(train_summary.get("code_commit", ""))
        or str(source_metrics.get("code_commit", ""))
        or "unknown"
    )

    manifest_payload: dict[str, Any] = {
        "format_version": 1,
        "paths_relative_to": "project root",
        "checksum_spec": dict(CHECKSUM_SPEC),
        "dataset": {
            "name": "PhoNER_COVID19",
            "level": "word",
            "vinai_source_revision": pinned_vinai_revision,
            "raw_sha256_lf": {
                "train": actual_train_sha,
                "dev": actual_dev_sha,
                "test": actual_test_sha,
            },
            "historical_baseline_crlf_sha256": dict(HISTORICAL_BASELINE_CRLF_SHA256_REF),
        },
        "test_sentences": len(test_rows),
        "evaluation_protocol": str(
            source_metrics.get("evaluation_protocol", "entity_level_strict_iob2_micro_f1")
        ),
        "verified_environment": {
            "code_commit": resolved_code_commit,
            "training_environment": train_env,
            "evaluation_environment": eval_env,
        },
        "models": [
            {
                "model_id": str(source_metrics.get("model_id", "phobert_base_v1_linear_seed42")),
                "name": "PhoBERT-base v1 Linear NER",
                "architecture": "vinai/phobert-base + Dropout + Linear (First-Subword + Single-Window Supervision)",
                "run_id": run_id,
                "code_snapshot_id": str(expected_code_snap),
                "config_sha256": str(expected_cfg_sha),
                "publish_generation_id": expected_gen_id,
                "pretrained_model_name": str(model_cfg.get("pretrained_model_name", "vinai/phobert-base")),
                "pretrained_revision": str(model_cfg.get("pretrained_revision", "")),
                "tokenizer_class": str(model_cfg.get("tokenizer_class", "PhobertTokenizer")),
                "license": str(model_cfg.get("license", "MIT")),
                "seed": int(train_cfg.get("seed", 42)),
                "precision": train_precision,
                "global_optimizer_steps": global_opt_steps,
                "amp_skipped_steps": amp_skipped_steps,
                "resumed_from_epoch": resumed_from_epoch,
                "hardware_changed": hardware_changed,
                "config": {
                    "config_id": str(source_metrics.get("config_id", "default")),
                    "max_length": model_cfg["max_length"],
                    "doc_stride": model_cfg["doc_stride"],
                    "allow_oversized_word_truncation": model_cfg[
                        "allow_oversized_word_truncation"
                    ],
                },
                "label_schema": {
                    "num_labels": len(labels),
                    "entity_types": entity_types,
                    "labels": labels,
                },
                "checkpoint_selection": "best_dev_strict_micro_f1",
                "best_epoch": int(val_metrics.get("best_epoch", ckpt_meta.get("best_epoch", 1))),
                "validation_f1": float(
                    val_metrics.get("best_dev_f1", val_metrics.get("validation_f1", 0.0))
                ),
                "trainable_parameters": int(
                    ckpt_meta.get("trainable_parameters", train_summary.get("trainable_parameters", 0))
                ),
                "checkpoint_path": _rel_posix(best_path, root),
                "checkpoint_sha256": actual_ckpt_sha,
                "metrics_path": "handover/phobert/metrics.json",
                "metrics_sha256": source_metrics_sha256,
                "source_metrics_path": _rel_posix(source_metrics_path, root),
                "source_metrics_sha256": source_metrics_sha256,
                "predictions_path": _rel_posix(predictions_path, root),
                "predictions_sha256": actual_pred_sha,
            }
        ],
    }

    # Step 2: Stage temp pair and run full verifier BEFORE touching published files.
    manifest_bytes = (
        strict_json_dumps(manifest_payload, indent=2)
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        + "\n"
    ).encode("utf-8")

    metrics_tmp: Path | None = None
    manifest_tmp: Path | None = None
    try:
        metrics_tmp = _write_temp_file_bytes(handover_dir, "metrics.json", source_metrics_bytes)
        manifest_tmp = _write_temp_file_bytes(handover_dir, "manifest.json", manifest_bytes)
        if post_stage_hook is not None:
            post_stage_hook(metrics_tmp, manifest_tmp)
        verify_staged_handover_pair(
            metrics_tmp,
            manifest_tmp,
            root,
            expected_source_metrics_bytes=source_metrics_bytes,
        )
    except BaseException:
        if metrics_tmp is not None and metrics_tmp.exists():
            metrics_tmp.unlink(missing_ok=True)
        if manifest_tmp is not None and manifest_tmp.exists():
            manifest_tmp.unlink(missing_ok=True)
        raise

    # Step 3: Single Atomic Commit Point (manifest.json first, then mirror metrics.json), then post-verify.
    manifest_committed = False
    try:
        os.replace(manifest_tmp, handover_dir / "manifest.json")
        manifest_committed = True
        os.replace(metrics_tmp, handover_dir / "metrics.json")
    except BaseException:
        if not manifest_committed and manifest_tmp.exists():
            manifest_tmp.unlink(missing_ok=True)
        if metrics_tmp.exists():
            metrics_tmp.unlink(missing_ok=True)
        raise

    if post_replace_hook is not None:
        post_replace_hook(handover_dir)

    try:
        published_metrics, published_manifest = verify_published_handover(handover_dir, root)
    except Exception as exc:
        raise RuntimeError(f"Post-publish handover verification failed: {exc}") from exc

    return {
        "metrics_path": handover_dir / "metrics.json",
        "manifest_path": handover_dir / "manifest.json",
        "metrics": published_metrics,
        "manifest": published_manifest,
        "publish_generation_id": expected_gen_id,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a PhoBERT NER checkpoint with strict mode isolation.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-file", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--eval-mode", choices=("smoke", "dev", "official_test"), required=True)
    parser.add_argument("--expected-data-sha256", type=str, default=None)
    parser.add_argument("--expected-checkpoint-sha256", type=str, default=None)
    parser.add_argument("--official-lock-path", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--eval-batch-size", type=int, default=32)
    args = parser.parse_args(argv)

    # Production CLI strictly binds official_test to the fixed approved selection record
    # (artifact_root()/checkpoints/phobert/official_test_selection.json); no CLI override allowed.
    result = evaluate_checkpoint(
        checkpoint=args.checkpoint,
        data_file=args.data_file,
        output_dir=args.output_dir,
        split_name=args.split,
        eval_mode=args.eval_mode,
        expected_data_sha256=args.expected_data_sha256,
        expected_checkpoint_sha256=args.expected_checkpoint_sha256,
        official_lock_path=args.official_lock_path,
        approved_selection=None,
        approved_selection_path=None,
        device=args.device,
        eval_batch_size=args.eval_batch_size,
    )
    micro = result["metrics"]["micro"]
    _write_stdout_utf8(
        f"[evaluate] mode={args.eval_mode} split={result['metrics']['split']} "
        f"sentences={result['metrics']['sentences']} "
        f"P={micro['precision']:.4f} R={micro['recall']:.4f} F1={micro['f1']:.4f} "
        f"out={args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
