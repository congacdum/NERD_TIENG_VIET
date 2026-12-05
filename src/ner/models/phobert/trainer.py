"""PhoBERT NER training pipeline: provenance gate, AMP skip-step policy, and epoch resume.

Implements ARCHITECTURE.md sections 4, 5.3, and 6.1 and PROJECT_PLAN.md T-013/T-014:
- ``verify_runtime_provenance`` (T007-F04): binds live imported package path,
  ``code_snapshot_id``, config YAML path & canonical LF SHA-256, and train/dev split raw
  SHA-256 BEFORE epoch 1 (zero steps, zero checkpoints on mismatch).
- Strict train/dev isolation: ``trainer.py`` NEVER reads ``test_word.json`` and NEVER writes
  into ``handover/phobert/`` or ``results/phobert/<run>/test/``.
- Exact AMP NaN/Inf contract (T005-F03): non-finite loss stops immediately in both fp32/fp16;
  fp32 non-finite grad stops immediately; fp16 AMP overflow skips clip/weights/LR/step,
  increments ``amp_skipped_steps`` & ``consecutive_amp_skips``, resets
  ``consecutive_amp_skips = 0`` on next finite update, and stops immediately with
  ``RuntimeError`` at ``consecutive_amp_skips >= max_consecutive_amp_skips`` (5th skip).
- ``evaluate_loader`` always restores ``model.training`` inside ``finally:`` (T005-F06).
- Smoke isolation: ``--mode smoke`` writes strictly under ``checkpoints/phobert/_smoke/<run_id>``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import io
import math
import os
import platform
import re
import stat
import sys
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Mapping, Sequence

import seqeval
import torch
import transformers
import huggingface_hub
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .alignment import (
    PhoBERTNERDataset,
    collate_windows,
    extract_batch_window_predictions,
    finalize_split_predictions,
    validate_window_budget,
)
from .dataset import (
    HISTORICAL_BASELINE_CRLF_SHA256_REF,
    OFFICIAL_SPLIT_RAW_SHA256_LF,
    build_label_schema,
    extract_entity_types,
    validate_split_labels,
)
from .io_utils import (
    compute_code_snapshot_id,
    save_json,
    set_seed,
    sha256_bytes,
    sha256_file,
    strict_json_loads,
)
from .metrics import compute_strict_metrics, validate_predictions
from .model import (
    PhoBERTNER,
    load_resume_state,
    save_best_checkpoint,
    save_resume_state,
)
from .paths import (
    PHOBERT_CONFIG_RELPATH,
    artifact_root,
    data_directory,
    load_yaml_config,
    project_root,
    read_json,
)


REQUIRED_PROVENANCE_KEYS: tuple[str, ...] = (
    "expected_package_dir",
    "expected_code_snapshot_id",
    "expected_config_sha256",
    "expected_train_sha256",
    "expected_dev_sha256",
)

_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_RESERVED_RUN_IDS: frozenset[str] = frozenset({"_smoke", "_hf_cache"})
_WINDOWS_RESERVED_STEMS: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_FORBIDDEN_TEST_SHAS: frozenset[str] = frozenset(
    {
        OFFICIAL_SPLIT_RAW_SHA256_LF["test"],
        HISTORICAL_BASELINE_CRLF_SHA256_REF["test"],
    }
)
_NO_DECAY_NAME_TOKENS: tuple[str, ...] = (
    "bias",
    "LayerNorm.weight",
    "LayerNorm.bias",
    "layer_norm.weight",
    "layer_norm.bias",
)


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}: {value!r}")
    return value


def _require_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an int >= 1, got {value!r}")
    return value


_REPARSE_TAG_LINK_TYPES: frozenset[int] = frozenset(
    {
        getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
        getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C),
    }
)


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _is_symlink_or_junction(path: Path) -> bool:
    """Return True if ``path`` is a POSIX/Windows symlink or NTFS directory junction."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    if reparse_flag and (file_attrs & reparse_flag):
        reparse_tag = getattr(st, "st_reparse_tag", 0)
        return reparse_tag == 0 or reparse_tag in _REPARSE_TAG_LINK_TYPES
    return False


def _resolve_contained_path(
    root_resolved: Path,
    relative_parts: tuple[str, ...],
    *,
    label: str,
) -> Path:
    """Resolve ``root_resolved / *relative_parts`` asserting every segment stays under ``root_resolved``."""
    expected = root_resolved
    current = root_resolved
    for part in relative_parts:
        expected = expected / part
        candidate = current / part
        if _is_symlink_or_junction(candidate):
            raise ValueError(
                f"{label} uses forbidden symlink or directory junction at {candidate} "
                f"(must stay strictly inside artifact_root={root_resolved})"
            )
        resolved_candidate = candidate.resolve()
        if resolved_candidate != expected or not _is_within(resolved_candidate, root_resolved):
            raise ValueError(
                f"{label} escapes allowed artifact_root tree after resolve: "
                f"expected={expected}, resolved={resolved_candidate}, artifact_root={root_resolved}"
            )
        current = resolved_candidate
    return current


def _parse_jsonl_bytes(
    raw_bytes: bytes,
    source_label: Path,
) -> list[tuple[list[str], list[str]]]:
    """Parse strict PhoNER_COVID19 JSONL rows directly from already-hashed in-memory raw bytes."""
    rows: list[tuple[list[str], list[str]]] = []
    for line_no, raw_line_bytes in enumerate(io.BytesIO(raw_bytes), 1):
        try:
            raw_line = raw_line_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"{source_label}:{line_no}: invalid UTF-8 encoding: {exc}"
            ) from exc
        if not raw_line.strip():
            raise ValueError(f"{source_label}:{line_no}: blank line is not allowed")
        record = strict_json_loads(raw_line, context=f"{source_label}:{line_no}")
        if not isinstance(record, dict) or set(record.keys()) != {"words", "tags"}:
            raise ValueError(
                f"{source_label}:{line_no}: expected JSON object with exact keys 'words' and 'tags'"
            )
        words = record["words"]
        tags = record["tags"]
        if not isinstance(words, list) or not isinstance(tags, list):
            raise ValueError(
                f"{source_label}:{line_no}: 'words' and 'tags' must both be lists"
            )
        if not words or len(words) != len(tags):
            raise ValueError(
                f"{source_label}:{line_no}: empty or misaligned words ({len(words)}) vs tags ({len(tags)})"
            )
        for idx, (word, tag) in enumerate(zip(words, tags)):
            if not isinstance(word, str) or not word or any(ch.isspace() for ch in word):
                raise ValueError(
                    f"{source_label}:{line_no}: invalid token at word index {idx} "
                    "(must be non-empty str without whitespace)"
                )
            if not isinstance(tag, str) or not tag or any(ch.isspace() for ch in tag):
                raise ValueError(
                    f"{source_label}:{line_no}: invalid tag at word index {idx} "
                    "(must be non-empty str without whitespace)"
                )
        rows.append((words, tags))
    if not rows:
        raise ValueError(f"{source_label}: dataset split contains no sentences")
    return rows


def _verify_split_bytes(
    path: str | Path,
    *,
    raw_bytes: bytes | None = None,
    expected_sha256: str | None = None,
    context: str,
) -> tuple[Path, bytes, str]:
    """Read raw split bytes ONCE (or accept pre-read bytes), hash with ``sha256_bytes``, and enforce guards."""
    resolved = Path(path).resolve()
    _assert_not_official_test_path(resolved, context=context)
    if raw_bytes is None:
        if not resolved.is_file():
            raise FileNotFoundError(f"Dataset split not found: {resolved}")
        data_bytes = resolved.read_bytes()
    else:
        if not isinstance(raw_bytes, bytes):
            raise ValueError(f"{context}: raw_bytes must be bytes, got {type(raw_bytes).__name__}")
        data_bytes = raw_bytes

    actual_sha = sha256_bytes(data_bytes)
    _assert_not_official_test_sha(actual_sha, resolved, context=context)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"{context} raw SHA-256 mismatch: actual={actual_sha} != expected={expected_sha256}"
        )
    return resolved, data_bytes, actual_sha


def validate_run_id(run_id: str) -> str:
    """Validate that ``run_id`` is a safe single path segment with no reserved names or drives."""
    if not isinstance(run_id, str) or not run_id:
        raise ValueError(f"Invalid run_id: {run_id!r}")
    if run_id in {".", ".."} or ".." in run_id or run_id.endswith("."):
        raise ValueError(f"Invalid run_id (dot traversal/trailing dot forbidden): {run_id!r}")
    if any(ch in run_id for ch in ("/", "\\", ":", "\x00")):
        raise ValueError(f"Invalid run_id (separators/drive specifiers forbidden): {run_id!r}")
    win_path = PureWindowsPath(run_id)
    if win_path.drive or win_path.root or win_path.parts != (run_id,):
        raise ValueError(f"Invalid run_id (must be a single relative segment): {run_id!r}")
    if run_id.lower() in _RESERVED_RUN_IDS or run_id.startswith("_"):
        raise ValueError(f"Invalid run_id (reserved internal directory name): {run_id!r}")
    if not _RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(
            f"Invalid run_id {run_id!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$"
        )
    stem_upper = run_id.split(".", 1)[0].upper()
    if stem_upper in _WINDOWS_RESERVED_STEMS:
        raise ValueError(f"Invalid run_id (Windows reserved device name): {run_id!r}")
    return run_id


def _normalize_expected_provenance(expected_provenance: Mapping[str, Any]) -> dict[str, str]:
    if not isinstance(expected_provenance, Mapping):
        raise ValueError(
            f"expected_provenance must be a mapping, got {type(expected_provenance).__name__}"
        )
    missing = [key for key in REQUIRED_PROVENANCE_KEYS if key not in expected_provenance]
    if missing:
        raise ValueError(f"expected_provenance missing required keys: {missing}")
    normalized: dict[str, str] = {}
    for key in REQUIRED_PROVENANCE_KEYS:
        value = expected_provenance[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"expected_provenance[{key!r}] must be a non-empty string, got {value!r}"
            )
        normalized[key] = value.strip()
    return normalized


def _assert_not_official_test_path(path: Path, *, context: str) -> None:
    resolved = path.resolve()
    if resolved.name == "test_word.json":
        raise ValueError(f"{context} must NEVER load test_word.json: {resolved}")
    try:
        official_test = (data_directory() / "test_word.json").resolve()
    except FileNotFoundError:
        official_test = None
    if official_test is not None and resolved == official_test:
        raise ValueError(f"{context} must NEVER load official test split path: {resolved}")


def _assert_not_official_test_sha(actual_sha: str, path: Path, *, context: str) -> None:
    if actual_sha in _FORBIDDEN_TEST_SHAS:
        raise ValueError(
            f"{context} detected official test split SHA-256 (LF or historical CRLF ref) "
            f"({actual_sha}) in {path}; refused"
        )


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


def verify_runtime_provenance(
    *,
    expected_package_dir: str | Path,
    expected_code_snapshot_id: str,
    config_path: str | Path,
    expected_config_sha256: str,
    train_path: str | Path,
    expected_train_sha256: str,
    dev_path: str | Path,
    expected_dev_sha256: str,
    _include_raw_splits: bool = False,
) -> dict[str, Any]:
    """Bind the live training process to verified code, single-read YAML config, and single-read splits (T007-F04)."""
    import ner.models.phobert as phobert_pkg

    pkg_file = getattr(phobert_pkg, "__file__", None)
    if not pkg_file:
        raise ValueError("Cannot resolve live import path of ner.models.phobert")
    actual_package_dir = Path(pkg_file).resolve().parent
    expected_dir_resolved = Path(expected_package_dir).resolve()
    if actual_package_dir != expected_dir_resolved:
        raise ValueError(
            f"Live ner.models.phobert import origin mismatch: "
            f"imported={actual_package_dir} != expected={expected_dir_resolved}"
        )

    actual_snapshot = compute_code_snapshot_id(actual_package_dir)
    if actual_snapshot != expected_code_snapshot_id:
        raise ValueError(
            f"Live code_snapshot_id mismatch: actual={actual_snapshot} != "
            f"expected={expected_code_snapshot_id}"
        )

    # Single-read hash + YAML parse from one resolved path to eliminate TOCTOU drift.
    resolved_config = Path(config_path).resolve()
    verified_config, actual_config_sha = load_yaml_config(resolved_config)
    if actual_config_sha != expected_config_sha256:
        raise ValueError(
            f"Config SHA-256 mismatch for {resolved_config}: "
            f"actual={actual_config_sha} != expected={expected_config_sha256}"
        )

    # Single-read raw split bytes + LF/CRLF test guard + expected raw SHA-256 verification.
    resolved_train, train_bytes, actual_train_sha = _verify_split_bytes(
        train_path,
        expected_sha256=expected_train_sha256,
        context="Train split",
    )
    resolved_dev, dev_bytes, actual_dev_sha = _verify_split_bytes(
        dev_path,
        expected_sha256=expected_dev_sha256,
        context="Dev split",
    )

    result: dict[str, Any] = {
        "package_dir": str(actual_package_dir),
        "actual_pkg_dir": str(actual_package_dir),
        "code_snapshot_id": actual_snapshot,
        "config_path": str(resolved_config),
        "actual_config_path": str(resolved_config),
        "config_sha256": actual_config_sha,
        "config": verified_config,
        "train_path": str(resolved_train),
        "actual_train_path": str(resolved_train),
        "train_split_sha256": actual_train_sha,
        "dev_path": str(resolved_dev),
        "actual_dev_path": str(resolved_dev),
        "dev_split_sha256": actual_dev_sha,
    }
    if _include_raw_splits:
        # Kept strictly in-memory for trainer.run(); never serialized into logs/JSON reports.
        result["_train_bytes"] = train_bytes
        result["_dev_bytes"] = dev_bytes
    return result


def collect_environment_info(device: torch.device) -> dict[str, Any]:
    """Collect reproducible runtime environment metadata without leaking secrets/paths."""
    gpu_name: str | None = None
    cuda_version: str | None = None
    if device.type == "cuda" and torch.cuda.is_available():
        gpu_idx = device.index if device.index is not None else 0
        gpu_name = torch.cuda.get_device_name(gpu_idx)
        cuda_version = torch.version.cuda

    try:
        seqeval_ver = importlib.metadata.version("seqeval")
    except importlib.metadata.PackageNotFoundError:
        seqeval_ver = getattr(seqeval, "__version__", "unknown")

    return {
        "python_version": f"{platform.python_version()}",
        "torch_version": f"{torch.__version__}",
        "transformers_version": f"{transformers.__version__}",
        "huggingface_hub_version": f"{huggingface_hub.__version__}",
        "seqeval_version": f"{seqeval_ver}",
        "device_type": f"{device.type}",
        "gpu_name": None if gpu_name is None else f"{gpu_name}",
        "cuda_version": None if cuda_version is None else f"{cuda_version}",
    }


def initialize_runtime(
    config: Mapping[str, Any],
    *,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Validate core hyperparameters, seed all RNGs, and select target device."""
    seed = config.get("seed", 42)
    set_seed(seed)

    max_length = config.get("max_length", 256)
    doc_stride = config.get("doc_stride", 64)
    max_content = validate_window_budget(max_length, doc_stride)
    _require_bool(
        "allow_oversized_word_truncation",
        config.get("allow_oversized_word_truncation", False),
    )
    _require_bool("use_amp", config.get("use_amp", True))
    _require_positive_int("batch_size", config.get("batch_size", 16))
    _require_positive_int("eval_batch_size", config.get("eval_batch_size", 32))
    _require_positive_int("epochs", config.get("epochs", 10))
    _require_positive_int("patience", config.get("patience", 3))
    _require_positive_int(
        "max_consecutive_amp_skips",
        config.get("max_consecutive_amp_skips", 5),
    )

    if device is None:
        resolved_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        resolved_device = torch.device(device)

    env = collect_environment_info(resolved_device)
    env["device"] = resolved_device
    env["max_content"] = max_content
    env["seed"] = seed
    return env


def prepare_data(
    train_path: str | Path,
    dev_path: str | Path,
    tokenizer: Any,
    config: Mapping[str, Any],
    *,
    mode: str = "train",
    smoke_train_limit: int = 64,
    smoke_dev_limit: int = 32,
    overfit_limit: int = 32,
    expected_train_sha256: str | None = None,
    expected_dev_sha256: str | None = None,
    verified_train_bytes: bytes | None = None,
    verified_dev_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Hash and parse train/dev splits from the exact same single-read raw bytes and build window datasets."""
    if mode not in {"smoke", "overfit", "train"}:
        raise ValueError(f"Unsupported training mode: {mode!r} (expected smoke/overfit/train)")

    # Always hash and parse from the exact same immutable raw-byte buffer (no reopen TOCTOU).
    train_p, train_bytes, train_sha = _verify_split_bytes(
        train_path,
        raw_bytes=verified_train_bytes,
        expected_sha256=expected_train_sha256,
        context="Train split",
    )
    dev_p, dev_bytes, dev_sha = _verify_split_bytes(
        dev_path,
        raw_bytes=verified_dev_bytes,
        expected_sha256=expected_dev_sha256,
        context="Dev split",
    )

    full_train_rows = _parse_jsonl_bytes(train_bytes, train_p)
    full_dev_rows = _parse_jsonl_bytes(dev_bytes, dev_p)

    # Always fit label schema strictly on full training rows (never on dev/test).
    labels, label_to_id = build_label_schema(full_train_rows)
    entity_types = extract_entity_types(labels)
    validate_split_labels(full_dev_rows, label_to_id, "dev")

    if mode == "smoke":
        train_rows = full_train_rows[:smoke_train_limit]
        dev_rows = full_dev_rows[:smoke_dev_limit]
    elif mode == "overfit":
        train_rows = full_train_rows[:overfit_limit]
        dev_rows = full_train_rows[:overfit_limit]
    else:
        train_rows = full_train_rows
        dev_rows = full_dev_rows

    max_length = config.get("max_length", 256)
    doc_stride = config.get("doc_stride", 64)
    validate_window_budget(max_length, doc_stride)
    allow_trunc = _require_bool(
        "allow_oversized_word_truncation",
        config.get("allow_oversized_word_truncation", False),
    )

    train_dataset = PhoBERTNERDataset(
        train_rows,
        tokenizer,
        with_labels=True,
        label_to_id=label_to_id,
        max_length=max_length,
        doc_stride=doc_stride,
        allow_oversized_word_truncation=allow_trunc,
    )
    dev_dataset = PhoBERTNERDataset(
        dev_rows,
        tokenizer,
        with_labels=False,
        max_length=max_length,
        doc_stride=doc_stride,
        allow_oversized_word_truncation=allow_trunc,
    )
    return {
        "train_rows": train_rows,
        "dev_rows": dev_rows,
        "train_dataset": train_dataset,
        "dev_dataset": dev_dataset,
        "labels": labels,
        "label_to_id": label_to_id,
        "entity_types": entity_types,
        "train_split_sha256": train_sha,
        "dev_split_sha256": dev_sha,
    }


def _build_linear_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(1, int(total_steps))
    warmup_steps = int(round(total * float(warmup_ratio)))
    warmup_steps = max(0, min(warmup_steps, total))

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        if total == warmup_steps:
            return 1.0
        progress = float(current_step - warmup_steps) / float(max(1, total - warmup_steps))
        return max(0.0, 1.0 - progress)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_adamw_param_groups(
    model: torch.nn.Module,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Split trainable parameters into decay and no-decay (bias & LayerNorm) AdamW groups.

    Follows RESEARCH.md section 3.2 (weight_decay=0.01 for regular weights, 0.0 for bias and LayerNorm).
    """
    if isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float)):
        raise ValueError(f"weight_decay must be a finite number >= 0.0, got {weight_decay!r}")
    wd = float(weight_decay)
    if not math.isfinite(wd) or wd < 0.0:
        raise ValueError(f"weight_decay must be finite and >= 0.0, got {weight_decay!r}")

    layernorm_param_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, torch.nn.LayerNorm):
            for param in module.parameters(recurse=False):
                layernorm_param_ids.add(id(param))

    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = id(param) in layernorm_param_ids or any(
            token in name for token in _NO_DECAY_NAME_TOKENS
        )
        if is_no_decay:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": wd})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def initialize_model(
    config: Mapping[str, Any],
    num_labels: int,
    total_training_steps: int,
    *,
    device: torch.device,
    model_builder: Callable[[], PhoBERTNER] | None = None,
    local_files_only: bool = False,
    cache_dir: str | Path | None = None,
) -> tuple[PhoBERTNER, torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR, torch.amp.GradScaler | None]:
    """Initialize ``PhoBERTNER``, ``AdamW`` (bias/LayerNorm no-decay), linear warmup scheduler, and AMP scaler."""
    if model_builder is not None:
        model = model_builder()
    else:
        model = PhoBERTNER.from_pretrained(
            config.get("pretrained_model_name", "vinai/phobert-base"),
            num_labels=num_labels,
            revision=config.get("pretrained_revision"),
            dropout=float(config.get("dropout", 0.1)),
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )

    model.to(device)
    param_groups = build_adamw_param_groups(model, config.get("weight_decay", 0.01))
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=float(config.get("learning_rate", 3.0e-5)),
    )
    scheduler = _build_linear_warmup_scheduler(
        optimizer,
        total_steps=total_training_steps,
        warmup_ratio=float(config.get("warmup_ratio", 0.1)),
    )

    use_amp = _require_bool("use_amp", config.get("use_amp", True))
    scaler: torch.amp.GradScaler | None = None
    if use_amp and device.type == "cuda":
        scaler = torch.amp.GradScaler("cuda", enabled=True)

    return model, optimizer, scheduler, scaler


def _all_grads_finite(model: torch.nn.Module) -> bool:
    for param in model.parameters():
        if param.grad is not None and not bool(torch.isfinite(param.grad).all().item()):
            return False
    return True


def train_epoch(
    model: PhoBERTNER,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    *,
    device: torch.device,
    grad_clip: float = 1.0,
    use_amp: bool = False,
    scaler: Any | None = None,
    max_consecutive_amp_skips: int = 5,
    global_optimizer_steps: int = 0,
    amp_skipped_steps: int = 0,
    consecutive_amp_skips: int = 0,
    post_backward_hook: Callable[[int, PhoBERTNER], None] | None = None,
) -> dict[str, Any]:
    """Run one training epoch enforcing the exact fp32/fp16 AMP NaN/Inf contract (T005-F03)."""
    _require_bool("use_amp", use_amp)
    _require_positive_int("max_consecutive_amp_skips", max_consecutive_amp_skips)
    model.train()

    amp_active = bool(use_amp and scaler is not None and scaler.is_enabled())
    autocast_enabled = bool(amp_active and device.type == "cuda")

    loss_sum = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(train_loader):
        optimizer.zero_grad(set_to_none=True)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=autocast_enabled,
        ):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs["loss"]

        if loss is None or not bool(torch.isfinite(loss).all().item()):
            raise RuntimeError(
                f"Non-finite training loss detected at batch {batch_idx}: {loss!r}"
            )

        loss_val = float(loss.detach().cpu().item())
        if not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite scalar loss at batch {batch_idx}: {loss_val!r}")

        if amp_active and scaler is not None:
            scaler.scale(loss).backward()
            if post_backward_hook is not None:
                post_backward_hook(batch_idx, model)
            scaler.unscale_(optimizer)

            grads_ok = _all_grads_finite(model)
            scale_before = float(scaler.get_scale())
            if not grads_ok:
                # Skip clip_grad_norm_; let GradScaler skip optimizer step and reduce scale.
                scaler.step(optimizer)
                scaler.update()
                amp_skipped_steps += 1
                consecutive_amp_skips += 1
                if consecutive_amp_skips >= max_consecutive_amp_skips:
                    raise RuntimeError(
                        f"AMP overflow halted training: consecutive_amp_skips={consecutive_amp_skips} "
                        f"reached max_consecutive_amp_skips={max_consecutive_amp_skips}"
                    )
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                scaler.step(optimizer)
                scaler.update()
                scale_after = float(scaler.get_scale())
                if scale_after < scale_before:
                    amp_skipped_steps += 1
                    consecutive_amp_skips += 1
                    if consecutive_amp_skips >= max_consecutive_amp_skips:
                        raise RuntimeError(
                            f"AMP overflow halted training: consecutive_amp_skips={consecutive_amp_skips} "
                            f"reached max_consecutive_amp_skips={max_consecutive_amp_skips}"
                        )
                else:
                    scheduler.step()
                    global_optimizer_steps += 1
                    consecutive_amp_skips = 0
        else:
            loss.backward()
            if post_backward_hook is not None:
                post_backward_hook(batch_idx, model)
            if not _all_grads_finite(model):
                optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(
                    f"Non-finite gradient detected in fp32 mode at batch {batch_idx}"
                )
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            scheduler.step()
            global_optimizer_steps += 1
            consecutive_amp_skips = 0

        loss_sum += loss_val
        num_batches += 1

    avg_loss = loss_sum / num_batches if num_batches > 0 else 0.0
    return {
        "train_loss": avg_loss,
        "num_batches": num_batches,
        "global_optimizer_steps": global_optimizer_steps,
        "amp_skipped_steps": amp_skipped_steps,
        "consecutive_amp_skips": consecutive_amp_skips,
        "last_lr": float(optimizer.param_groups[0]["lr"]),
    }


def evaluate_loader(
    model: PhoBERTNER,
    loader: DataLoader,
    *,
    device: torch.device,
    sentence_lengths: Mapping[int, int],
    official_rows: Sequence[tuple[Sequence[str], Sequence[str]]],
    labels: Sequence[str],
    entity_types: Sequence[str],
    use_amp: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a windowed DataLoader and ALWAYS restore ``model.training`` in ``finally:``."""
    was_training = model.training
    autocast_enabled = bool(use_amp and device.type == "cuda")
    grouped: dict[int, list[tuple[int, str]]] = {}
    expected_ids = set(sentence_lengths.keys())

    try:
        model.eval()
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                with torch.amp.autocast(
                    device_type=device.type,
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

    merged = finalize_split_predictions(sentence_lengths, grouped)
    pred_rows = [
        {
            "sentence_id": sid,
            "tokens": list(official_rows[sid][0]),
            "gold_labels": list(official_rows[sid][1]),
            "pred_labels": merged[sid],
        }
        for sid in range(len(official_rows))
    ]
    validated = validate_predictions(pred_rows, official_rows, labels, allow_reordered=False)
    metrics = compute_strict_metrics(validated, entity_types)
    return metrics, validated


def resolve_run_dir(run_id: str, *, mode: str, art_root: Path | None = None) -> Path:
    """Resolve checkpoint run directory, strictly containing ``checkpoints/phobert``, ``_smoke``, and target inside ``artifact_root``."""
    if mode not in {"smoke", "overfit", "train"}:
        raise ValueError(f"Unsupported training mode: {mode!r} (expected smoke/overfit/train)")
    clean_id = validate_run_id(run_id)
    root = (art_root if art_root is not None else artifact_root()).resolve()

    ckpt_root = _resolve_contained_path(
        root, ("checkpoints", "phobert"), label="checkpoint root"
    )
    smoke_root = _resolve_contained_path(
        root, ("checkpoints", "phobert", "_smoke"), label="smoke checkpoint root"
    )
    hf_cache_lexical = ckpt_root / "_hf_cache"
    hf_cache_root = hf_cache_lexical.resolve()

    if not _is_within(ckpt_root, root) or not _is_within(smoke_root, ckpt_root):
        raise ValueError(
            f"Checkpoint base directories escaped artifact_root={root}: "
            f"ckpt_root={ckpt_root}, smoke_root={smoke_root}"
        )

    if mode == "smoke":
        base_dir = smoke_root
        target = _resolve_contained_path(
            root, ("checkpoints", "phobert", "_smoke", clean_id), label="smoke run_dir"
        )
    else:
        base_dir = ckpt_root
        target = _resolve_contained_path(
            root, ("checkpoints", "phobert", clean_id), label=f"{mode} run_dir"
        )

    if (
        target == base_dir
        or target.parent != base_dir
        or not _is_within(target, base_dir)
        or not _is_within(target, ckpt_root)
        or not _is_within(target, root)
    ):
        raise ValueError(
            f"Resolved run_dir {target} escapes allowed {mode!r} checkpoint tree {base_dir}"
        )
    if mode != "smoke" and (
        target == smoke_root
        or _is_within(target, smoke_root)
        or target == hf_cache_lexical
        or target == hf_cache_root
        or _is_within(target, hf_cache_root)
    ):
        raise ValueError(
            f"Non-smoke mode={mode!r} cannot resolve run_dir into reserved directory: {target}"
        )
    return target


def fit(
    *,
    config: Mapping[str, Any],
    config_sha256: str,
    run_id: str,
    run_dir: Path,
    code_snapshot_id: str,
    data_bundle: Mapping[str, Any],
    tokenizer: Any,
    model: PhoBERTNER,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any | None,
    runtime_env: Mapping[str, Any],
    mode: str = "train",
    resume_path: Path | None = None,
    max_epochs_override: int | None = None,
    runtime_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full epoch loop with atomic best/resume checkpoints and early stopping."""
    device: torch.device = runtime_env["device"]
    seed = int(runtime_env["seed"])
    pad_token_id = int(tokenizer.pad_token_id)
    batch_size = _require_positive_int("batch_size", config.get("batch_size", 16))
    eval_batch_size = _require_positive_int("eval_batch_size", config.get("eval_batch_size", 32))
    total_epochs = (
        _require_positive_int("max_epochs_override", max_epochs_override)
        if max_epochs_override is not None
        else (1 if mode == "smoke" else _require_positive_int("epochs", config.get("epochs", 10)))
    )
    patience = _require_positive_int("patience", config.get("patience", 3))
    grad_clip = float(config.get("grad_clip", 1.0))
    cfg_use_amp = _require_bool("use_amp", config.get("use_amp", True))
    use_amp = bool(cfg_use_amp and scaler is not None and scaler.is_enabled())
    autocast_enabled = bool(use_amp and device.type == "cuda")
    precision = "fp16" if autocast_enabled else "fp32"
    max_amp_skips = _require_positive_int(
        "max_consecutive_amp_skips", config.get("max_consecutive_amp_skips", 5)
    )
    max_length = config.get("max_length", 256)
    doc_stride = config.get("doc_stride", 64)
    validate_window_budget(max_length, doc_stride)
    allow_trunc = _require_bool(
        "allow_oversized_word_truncation",
        config.get("allow_oversized_word_truncation", False),
    )

    train_generator = torch.Generator(device="cpu")
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        data_bundle["train_dataset"],
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
        collate_fn=lambda batch: collate_windows(batch, pad_token_id=pad_token_id),
    )
    dev_loader = DataLoader(
        data_bundle["dev_dataset"],
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_windows(batch, pad_token_id=pad_token_id),
    )

    provenance: dict[str, Any] = {
        "run_id": run_id,
        "code_snapshot_id": code_snapshot_id,
        "config_sha256": config_sha256,
        "train_split_sha256": data_bundle["train_split_sha256"],
        "dev_split_sha256": data_bundle["dev_split_sha256"],
        "pretrained_model_name": str(config.get("pretrained_model_name", "vinai/phobert-base")),
        "pretrained_revision": str(config.get("pretrained_revision", "")),
        "seed": seed,
        "device_type": runtime_env["device_type"],
        "gpu_name": runtime_env["gpu_name"],
        "cuda_version": runtime_env["cuda_version"],
        "torch_version": runtime_env["torch_version"],
    }

    start_epoch = 1
    resumed_from_epoch: int | None = None
    global_optimizer_steps = 0
    amp_skipped_steps = 0
    consecutive_amp_skips = 0
    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    hardware_changed = False
    resume_hardware_diff: dict[str, Any] | None = None
    best_checkpoint_sha256: str | None = None

    if resume_path is not None:
        restored = load_resume_state(
            resume_path,
            expected_provenance=provenance,
            device=device,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            train_generator=train_generator,
        )
        resumed_from_epoch = int(restored["epoch"])
        start_epoch = resumed_from_epoch + 1
        global_optimizer_steps = restored["global_optimizer_steps"]
        amp_skipped_steps = restored["amp_skipped_steps"]
        consecutive_amp_skips = restored["consecutive_amp_skips"]
        es = restored["early_stopping"]
        best_f1 = float(es["best_f1"])
        best_epoch = int(es["best_epoch"])
        stale_epochs = int(es["stale_epochs"])
        history = list(es["history"])
        hardware_changed = bool(restored["hardware_changed"])
        resume_hardware_diff = restored["resume_hardware_diff"]
        existing_best = run_dir / "best.pt"
        if existing_best.is_file():
            best_checkpoint_sha256 = sha256_file(existing_best)
    else:
        if (run_dir / "best.pt").exists() or (run_dir / "training_summary.json").exists():
            raise FileExistsError(
                f"Run directory {run_dir} already contains artifacts. "
                "Use a new --run-id or pass --resume explicitly."
            )
        run_dir.mkdir(parents=True, exist_ok=True)

    model_config = {
        "pretrained_model_name": str(config.get("pretrained_model_name", "vinai/phobert-base")),
        "pretrained_revision": str(config.get("pretrained_revision", "")),
        "tokenizer_class": type(tokenizer).__name__,
        "license": str(config.get("license", "MIT")),
        "dropout": float(config.get("dropout", 0.1)),
        "max_length": max_length,
        "doc_stride": doc_stride,
        "allow_oversized_word_truncation": allow_trunc,
    }

    last_val_metrics: dict[str, Any] | None = None
    stopped_early = bool(resume_path is not None and stale_epochs >= patience)

    for epoch in range(start_epoch, total_epochs + 1):
        if stopped_early:
            break
        train_stats = train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device=device,
            grad_clip=grad_clip,
            use_amp=use_amp,
            scaler=scaler,
            max_consecutive_amp_skips=max_amp_skips,
            global_optimizer_steps=global_optimizer_steps,
            amp_skipped_steps=amp_skipped_steps,
            consecutive_amp_skips=consecutive_amp_skips,
        )
        global_optimizer_steps = train_stats["global_optimizer_steps"]
        amp_skipped_steps = train_stats["amp_skipped_steps"]
        consecutive_amp_skips = train_stats["consecutive_amp_skips"]

        dev_metrics, _ = evaluate_loader(
            model,
            dev_loader,
            device=device,
            sentence_lengths=data_bundle["dev_dataset"].sentence_lengths,
            official_rows=data_bundle["dev_rows"],
            labels=data_bundle["labels"],
            entity_types=data_bundle["entity_types"],
            use_amp=use_amp,
        )
        dev_f1 = float(dev_metrics["micro"]["f1"])
        last_val_metrics = dev_metrics

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_stats["train_loss"],
            "dev_precision": float(dev_metrics["micro"]["precision"]),
            "dev_recall": float(dev_metrics["micro"]["recall"]),
            "dev_f1": dev_f1,
            "dev_invalid_bio_transitions": int(
                dev_metrics["invalid_bio_summary"]["invalid_bio_transitions"]
            ),
            "global_optimizer_steps": global_optimizer_steps,
            "amp_skipped_steps": amp_skipped_steps,
            "consecutive_amp_skips": consecutive_amp_skips,
            "last_lr": train_stats["last_lr"],
        }
        history.append(epoch_record)

        improved = dev_f1 > best_f1 or best_epoch == 0
        if improved:
            best_f1 = dev_f1
            best_epoch = epoch
            stale_epochs = 0
            _, best_checkpoint_sha256 = save_best_checkpoint(
                model,
                tokenizer,
                run_dir,
                run_id=run_id,
                code_snapshot_id=code_snapshot_id,
                config_sha256=config_sha256,
                labels=data_bundle["labels"],
                model_config=model_config,
                train_config=dict(config),
                best_epoch=best_epoch,
                validation_metrics=dev_metrics,
            )
            save_json(
                run_dir / "validation_metrics.json",
                {
                    "run_id": run_id,
                    "code_snapshot_id": code_snapshot_id,
                    "config_sha256": config_sha256,
                    "best_epoch": best_epoch,
                    "best_dev_f1": best_f1,
                    "checkpoint_sha256": best_checkpoint_sha256,
                    "validation_metrics": dev_metrics,
                },
            )
        else:
            stale_epochs += 1

        early_stopping_state = {
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
            "history": history,
        }
        save_resume_state(
            run_dir / "last_state.pt",
            provenance=provenance,
            epoch=epoch,
            global_optimizer_steps=global_optimizer_steps,
            amp_skipped_steps=amp_skipped_steps,
            consecutive_amp_skips=consecutive_amp_skips,
            early_stopping=early_stopping_state,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            train_generator=train_generator,
        )

        if stale_epochs >= patience:
            stopped_early = True
            break

    train_env_record = {k: v for k, v in runtime_env.items() if k != "device"}
    train_env_record["precision"] = precision

    completed_epochs = (
        history[-1]["epoch"]
        if history
        else (resumed_from_epoch if resumed_from_epoch is not None else 0)
    )
    summary = {
        "run_id": run_id,
        "mode": mode,
        "precision": precision,
        "resumed_from_epoch": resumed_from_epoch,
        "code_snapshot_id": code_snapshot_id,
        "config_sha256": config_sha256,
        "train_split_sha256": data_bundle["train_split_sha256"],
        "dev_split_sha256": data_bundle["dev_split_sha256"],
        "checkpoint_sha256": best_checkpoint_sha256,
        "best_epoch": best_epoch,
        "best_dev_f1": best_f1,
        "completed_epochs": completed_epochs,
        "stopped_early": stopped_early,
        "stale_epochs": stale_epochs,
        "global_optimizer_steps": global_optimizer_steps,
        "amp_skipped_steps": amp_skipped_steps,
        "consecutive_amp_skips": consecutive_amp_skips,
        "hardware_changed": hardware_changed,
        "resume_hardware_diff": resume_hardware_diff,
        "trainable_parameters": int(model.trainable_parameters()),
        "train_sentences": len(data_bundle["train_rows"]),
        "dev_sentences": len(data_bundle["dev_rows"]),
        "train_windows": len(data_bundle["train_dataset"]),
        "dev_windows": len(data_bundle["dev_dataset"]),
        "runtime_provenance": (
            dict(runtime_provenance) if runtime_provenance is not None else None
        ),
        "training_environment": train_env_record,
        "history": history,
    }
    save_json(run_dir / "training_summary.json", summary)
    return {
        "summary": summary,
        "last_validation_metrics": last_val_metrics,
        "run_dir": run_dir,
    }


def run(
    *,
    config_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    run_id: str,
    mode: str = "train",
    device: str | torch.device | None = None,
    resume: bool = False,
    local_files_only: bool = False,
    smoke_train_limit: int = 64,
    smoke_dev_limit: int = 32,
    expected_provenance: Mapping[str, Any] | None = None,
    tokenizer_override: Any | None = None,
    model_builder: Callable[[], PhoBERTNER] | None = None,
    max_epochs_override: int | None = None,
    art_root: Path | None = None,
) -> dict[str, Any]:
    """High-level entry point coordinating provenance verification, data prep, model init, and fit."""
    if mode not in {"smoke", "overfit", "train"}:
        raise ValueError(f"Unsupported training mode: {mode!r} (expected smoke/overfit/train)")

    # Validate run_id and mode directory isolation before reading config, data, or model.
    run_dir = resolve_run_dir(run_id, mode=mode, art_root=art_root)

    cfg_path = (
        Path(config_path)
        if config_path is not None
        else project_root() / PHOBERT_CONFIG_RELPATH
    ).resolve()
    data_root = (Path(data_dir) if data_dir is not None else data_directory()).resolve()
    train_path = (data_root / "train_word.json").resolve()
    dev_path = (data_root / "dev_word.json").resolve()

    if mode == "train" and expected_provenance is None:
        raise ValueError(
            "mode='train' requires expected_provenance verification (T007-F04). "
            "Supply expected_provenance or CLI --verify-provenance-json / --expected-* flags."
        )

    verified_train_sha: str | None = None
    verified_dev_sha: str | None = None
    verified_train_bytes: bytes | None = None
    verified_dev_bytes: bytes | None = None
    if expected_provenance is not None:
        norm_prov = _normalize_expected_provenance(expected_provenance)
        verified = verify_runtime_provenance(
            expected_package_dir=norm_prov["expected_package_dir"],
            expected_code_snapshot_id=norm_prov["expected_code_snapshot_id"],
            config_path=cfg_path,
            expected_config_sha256=norm_prov["expected_config_sha256"],
            train_path=train_path,
            expected_train_sha256=norm_prov["expected_train_sha256"],
            dev_path=dev_path,
            expected_dev_sha256=norm_prov["expected_dev_sha256"],
            _include_raw_splits=True,
        )
        # Reuse the exact single-read parsed config and single-read split bytes (zero second read).
        config = dict(verified["config"])
        config_sha256 = verified["config_sha256"]
        code_snapshot_id = verified["code_snapshot_id"]
        train_path = Path(verified["actual_train_path"])
        dev_path = Path(verified["actual_dev_path"])
        verified_train_sha = verified["train_split_sha256"]
        verified_dev_sha = verified["dev_split_sha256"]
        verified_train_bytes = verified.pop("_train_bytes")
        verified_dev_bytes = verified.pop("_dev_bytes")
        runtime_provenance: dict[str, Any] = {
            "provenance_verified": True,
            "actual_pkg_dir": verified["actual_pkg_dir"],
            "actual_config_path": verified["actual_config_path"],
            "actual_train_path": verified["actual_train_path"],
            "actual_dev_path": verified["actual_dev_path"],
            "code_snapshot_id": code_snapshot_id,
            "config_sha256": config_sha256,
            "train_split_sha256": verified_train_sha,
            "dev_split_sha256": verified_dev_sha,
        }
    else:
        import ner.models.phobert as phobert_pkg

        pkg_file = getattr(phobert_pkg, "__file__", None)
        if not pkg_file:
            raise ValueError("Cannot resolve live import path of ner.models.phobert")
        pkg_dir = Path(pkg_file).resolve().parent
        code_snapshot_id = compute_code_snapshot_id(pkg_dir)
        config, config_sha256 = load_yaml_config(cfg_path)
        runtime_provenance = {
            "provenance_verified": False,
            "actual_pkg_dir": str(pkg_dir),
            "actual_config_path": str(cfg_path),
            "actual_train_path": str(train_path),
            "actual_dev_path": str(dev_path),
            "code_snapshot_id": code_snapshot_id,
            "config_sha256": config_sha256,
        }

    if mode == "smoke":
        # Smoke runs 1 epoch by default without requiring AMP on CPU.
        config = dict(config)
        config["epochs"] = 1

    runtime_env = initialize_runtime(config, device=device)

    active_art_root = (art_root if art_root is not None else artifact_root()).resolve()
    local_hub_dir = active_art_root / "checkpoints" / "phobert" / "_hf_cache" / "hub"
    resolved_cache_dir = (
        local_hub_dir
        if not os.environ.get("HF_HOME") and local_hub_dir.is_dir()
        else None
    )

    if tokenizer_override is not None:
        tokenizer = tokenizer_override
    else:
        tok_kwargs: dict[str, Any] = {
            "revision": config.get("pretrained_revision"),
            "local_files_only": local_files_only,
        }
        if resolved_cache_dir is not None:
            tok_kwargs["cache_dir"] = str(resolved_cache_dir)
        tokenizer = AutoTokenizer.from_pretrained(
            str(config.get("pretrained_model_name", "vinai/phobert-base")),
            **tok_kwargs,
        )

    data_bundle = prepare_data(
        train_path,
        dev_path,
        tokenizer,
        config,
        mode=mode,
        smoke_train_limit=smoke_train_limit,
        smoke_dev_limit=smoke_dev_limit,
        expected_train_sha256=verified_train_sha,
        expected_dev_sha256=verified_dev_sha,
        verified_train_bytes=verified_train_bytes,
        verified_dev_bytes=verified_dev_bytes,
    )
    runtime_provenance["train_split_sha256"] = data_bundle["train_split_sha256"]
    runtime_provenance["dev_split_sha256"] = data_bundle["dev_split_sha256"]

    epochs_for_sched = _require_positive_int("epochs", config.get("epochs", 10))
    steps_per_epoch = max(
        1,
        math.ceil(
            len(data_bundle["train_dataset"])
            / _require_positive_int("batch_size", config.get("batch_size", 16))
        ),
    )
    model, optimizer, scheduler, scaler = initialize_model(
        config,
        num_labels=len(data_bundle["labels"]),
        total_training_steps=steps_per_epoch * epochs_for_sched,
        device=runtime_env["device"],
        model_builder=model_builder,
        local_files_only=local_files_only,
        cache_dir=resolved_cache_dir,
    )

    resume_path = (run_dir / "last_state.pt") if resume else None

    return fit(
        config=config,
        config_sha256=config_sha256,
        run_id=run_id,
        run_dir=run_dir,
        code_snapshot_id=code_snapshot_id,
        data_bundle=data_bundle,
        tokenizer=tokenizer,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        runtime_env=runtime_env,
        mode=mode,
        resume_path=resume_path,
        max_epochs_override=max_epochs_override,
        runtime_provenance=runtime_provenance,
    )


def _assemble_cli_provenance(args: argparse.Namespace) -> dict[str, Any] | None:
    prov: dict[str, Any] = {}
    if args.verify_provenance_json is not None:
        loaded = read_json(args.verify_provenance_json)
        if not isinstance(loaded, Mapping):
            raise ValueError(
                f"{args.verify_provenance_json}: expected JSON object for runtime provenance"
            )
        prov.update(loaded)

    flag_map = {
        "expected_package_dir": args.expected_source_root,
        "expected_code_snapshot_id": args.expected_code_snapshot_id,
        "expected_config_sha256": args.expected_config_sha256,
        "expected_train_sha256": args.expected_train_sha256,
        "expected_dev_sha256": args.expected_dev_sha256,
    }
    any_flag = False
    for key, val in flag_map.items():
        if val is not None:
            any_flag = True
            if key in prov and prov[key] != val:
                raise ValueError(
                    f"Conflicting provenance value for {key!r}: "
                    f"json={prov[key]!r} != flag={val!r}"
                )
            prov[key] = val

    if args.verify_provenance_json is None and not any_flag:
        return None
    return prov


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train PhoBERT NER on PhoNER_COVID19 (train/dev only).")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with train_word.json & dev_word.json.")
    parser.add_argument("--run-id", type=str, required=True, help="Unique run identifier.")
    parser.add_argument("--mode", choices=("smoke", "overfit", "train"), default="train")
    parser.add_argument("--device", type=str, default=None, help="Target device (e.g. cpu, cuda:0).")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/phobert/<run_id>/last_state.pt.")
    parser.add_argument("--local-files-only", action="store_true", help="Load pretrained files strictly from local HF cache.")
    parser.add_argument("--smoke-train-limit", type=int, default=64)
    parser.add_argument("--smoke-dev-limit", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument(
        "--verify-provenance-json",
        type=str,
        default=None,
        help="JSON file containing expected runtime provenance (required with --mode train unless --expected-* flags are supplied).",
    )
    parser.add_argument(
        "--expected-source-root",
        type=str,
        default=None,
        help="Expected live import directory of ner.models.phobert (T007-F04).",
    )
    parser.add_argument(
        "--expected-code-snapshot-id",
        type=str,
        default=None,
        help="Expected canonical LF code_snapshot_id of ner.models.phobert (T007-F04).",
    )
    parser.add_argument(
        "--expected-config-sha256",
        type=str,
        default=None,
        help="Expected canonical LF SHA-256 of YAML config (T007-F04).",
    )
    parser.add_argument(
        "--expected-train-sha256",
        type=str,
        default=None,
        help="Expected raw SHA-256 of train_word.json (T007-F04).",
    )
    parser.add_argument(
        "--expected-dev-sha256",
        type=str,
        default=None,
        help="Expected raw SHA-256 of dev_word.json (T007-F04).",
    )
    args = parser.parse_args(argv)

    expected_prov = _assemble_cli_provenance(args)
    result = run(
        config_path=args.config,
        data_dir=args.data_dir,
        run_id=args.run_id,
        mode=args.mode,
        device=args.device,
        resume=args.resume,
        local_files_only=args.local_files_only,
        smoke_train_limit=args.smoke_train_limit,
        smoke_dev_limit=args.smoke_dev_limit,
        expected_provenance=expected_prov,
        max_epochs_override=args.max_epochs,
    )
    summary = result["summary"]
    rp = summary.get("runtime_provenance") or {}
    _write_stdout_utf8(
        f"[trainer] run_id={summary['run_id']} mode={summary['mode']} "
        f"precision={summary['precision']} resumed_from_epoch={summary['resumed_from_epoch']} "
        f"stopped_early={summary['stopped_early']} "
        f"best_epoch={summary['best_epoch']} best_dev_f1={summary['best_dev_f1']:.4f} "
        f"steps={summary['global_optimizer_steps']} amp_skips={summary['amp_skipped_steps']} "
        f"provenance_verified={rp.get('provenance_verified')} "
        f"code_snapshot_id={summary['code_snapshot_id']} "
        f"config_sha256={summary['config_sha256']} "
        f"train_sha256={summary['train_split_sha256']} "
        f"dev_sha256={summary['dev_split_sha256']} "
        f"actual_pkg_dir={rp.get('actual_pkg_dir')} "
        f"actual_config_path={rp.get('actual_config_path')} "
        f"actual_train_path={rp.get('actual_train_path')} "
        f"actual_dev_path={rp.get('actual_dev_path')} "
        f"run_dir={result['run_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
