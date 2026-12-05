"""PhoBERT linear-head NER model, tokenizer fingerprinting, and safe checkpoint/resume IO.

Implements locked decisions D-007, D-008 and ARCHITECTURE.md sections 4, 5.2, and 5.3:
- ``PhoBERTNER``: ``vinai/phobert-base`` encoder + Dropout + Linear token-classification head
  (no CRF, no custom extra encoder layers). Safe zero loss when a batch has zero supervised
  positions (``labels == IGNORE_INDEX`` everywhere) so backward never produces NaN.
- ``compute_tokenizer_fingerprint`` & ``verify_tokenizer_fingerprint``: hashes the four core
  slow-BPE tokenizer artifacts (``vocab.txt``, ``bpe.codes``, ``tokenizer_config.json``,
  ``special_tokens_map.json``) on raw bytes and verifies 100% parity before offline loading.
- ``save_best_checkpoint`` & ``load_inference_bundle``: weights-only CPU load, tokenizer
  fingerprint verification, strict head/vocab dimension checks, and ``model.eval()``.
- ``save_resume_state`` & ``load_resume_state``: weights-only CPU load, strict hard provenance
  check (including ``code_snapshot_id``), hardware-diff flagging (``gpu_name``/``cuda_version``),
  native PyTorch ``AdamW`` device policy (no manual ``optimizer.state`` device overrides), and
  CPU ``ByteTensor`` RNG state restoration.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, PhobertTokenizer, RobertaConfig, RobertaModel

from .alignment import IGNORE_INDEX, validate_window_budget
from .io_utils import atomic_torch_save, sha256_bytes, sha256_file, strict_json_dumps

REQUIRED_TOKENIZER_FILES: tuple[str, ...] = (
    "vocab.txt",
    "bpe.codes",
    "tokenizer_config.json",
    "special_tokens_map.json",
)

HARD_RESUME_PROVENANCE_KEYS: tuple[str, ...] = (
    "run_id",
    "code_snapshot_id",
    "config_sha256",
    "train_split_sha256",
    "dev_split_sha256",
    "pretrained_model_name",
    "pretrained_revision",
    "seed",
    "device_type",
)


class PhoBERTNER(nn.Module):
    """Token-level Vietnamese NER model: PhoBERT encoder + Dropout + Linear head."""

    def __init__(
        self,
        encoder: nn.Module,
        num_labels: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if isinstance(num_labels, bool) or not isinstance(num_labels, int) or num_labels < 1:
            raise ValueError(f"num_labels must be a positive int, got {num_labels!r}")
        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool) or not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout!r}")

        hidden_size = getattr(getattr(encoder, "config", None), "hidden_size", None)
        if not isinstance(hidden_size, int) or hidden_size < 1:
            raise ValueError("encoder.config.hidden_size must be a positive int")

        self.encoder = encoder
        self.num_labels = num_labels
        self.dropout_prob = float(dropout)
        self.dropout = nn.Dropout(self.dropout_prob)
        self.classifier = nn.Linear(hidden_size, num_labels)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str | Path,
        num_labels: int,
        *,
        revision: str | None = None,
        dropout: float = 0.1,
        local_files_only: bool = False,
        cache_dir: str | Path | None = None,
    ) -> "PhoBERTNER":
        """Load pretrained ``vinai/phobert-base`` ``.bin`` weights with explicit revision."""
        kwargs: dict[str, Any] = {
            "use_safetensors": False,
            "local_files_only": local_files_only,
        }
        if revision is not None:
            kwargs["revision"] = revision
        if cache_dir is not None:
            kwargs["cache_dir"] = str(cache_dir)
        encoder = AutoModel.from_pretrained(str(model_name_or_path), **kwargs)
        return cls(encoder=encoder, num_labels=num_labels, dropout=dropout)

    @classmethod
    def from_backbone_config(
        cls,
        backbone_config: Mapping[str, Any],
        num_labels: int,
        *,
        dropout: float = 0.1,
    ) -> "PhoBERTNER":
        """Rebuild the encoder offline strictly from a saved ``RobertaConfig`` dict."""
        if not isinstance(backbone_config, Mapping):
            raise ValueError("backbone_config must be a mapping")
        config = RobertaConfig.from_dict(dict(backbone_config))
        encoder = RobertaModel(config, add_pooling_layer=True)
        return cls(encoder=encoder, num_labels=num_labels, dropout=dropout)

    def trainable_parameters(self) -> int:
        return sum(param.numel() for param in self.parameters() if param.requires_grad)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state
        logits = self.classifier(self.dropout(sequence_output))

        loss: torch.Tensor | None = None
        if labels is not None:
            valid_mask = labels != IGNORE_INDEX
            if bool(valid_mask.any().item()):
                loss = F.cross_entropy(
                    logits.reshape(-1, self.num_labels),
                    labels.reshape(-1),
                    ignore_index=IGNORE_INDEX,
                )
            else:
                # Zero supervised tokens in batch: keep differentiable finite 0.0 instead of NaN.
                loss = logits.sum() * 0.0

        return {"logits": logits, "loss": loss}


def compute_tokenizer_fingerprint(tokenizer_dir: str | Path) -> dict[str, Any]:
    """Hash the four required PhoBERT slow-BPE tokenizer files on exact raw bytes."""
    root = Path(tokenizer_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Tokenizer directory not found: {root}")

    missing = [name for name in REQUIRED_TOKENIZER_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Tokenizer directory {root} is missing required files: {missing}"
        )

    files_sha256: dict[str, str] = {
        name: sha256_file(root / name) for name in sorted(REQUIRED_TOKENIZER_FILES)
    }
    canonical_pairs = [[name, files_sha256[name]] for name in sorted(files_sha256)]
    bundle_sha256 = sha256_bytes(
        strict_json_dumps(canonical_pairs, separators=(",", ":")).encode("utf-8")
    )
    return {
        "required_files": list(REQUIRED_TOKENIZER_FILES),
        "files_sha256": files_sha256,
        "bundle_sha256": bundle_sha256,
    }


def verify_tokenizer_fingerprint(
    tokenizer_dir: str | Path,
    expected_fingerprint: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify ``tokenizer_dir`` matches ``expected_fingerprint`` byte-for-byte before loading."""
    if not isinstance(expected_fingerprint, Mapping):
        raise ValueError("expected_fingerprint must be a mapping")
    for key in ("required_files", "files_sha256", "bundle_sha256"):
        if key not in expected_fingerprint:
            raise ValueError(f"tokenizer_fingerprint missing required key: {key!r}")

    actual = compute_tokenizer_fingerprint(tokenizer_dir)
    expected_files = expected_fingerprint["files_sha256"]
    if not isinstance(expected_files, Mapping):
        raise ValueError("tokenizer_fingerprint['files_sha256'] must be a mapping")

    if set(expected_files.keys()) != set(REQUIRED_TOKENIZER_FILES):
        raise ValueError(
            f"tokenizer_fingerprint file set mismatch: expected {sorted(REQUIRED_TOKENIZER_FILES)}, "
            f"got {sorted(expected_files.keys())}"
        )

    for name in sorted(REQUIRED_TOKENIZER_FILES):
        if actual["files_sha256"][name] != expected_files[name]:
            raise ValueError(
                f"Tokenizer file integrity mismatch for {name!r}: "
                f"observed={actual['files_sha256'][name]}, expected={expected_files[name]}"
            )

    if actual["bundle_sha256"] != expected_fingerprint["bundle_sha256"]:
        raise ValueError(
            f"Tokenizer bundle_sha256 mismatch: observed={actual['bundle_sha256']}, "
            f"expected={expected_fingerprint['bundle_sha256']}"
        )
    return actual


def _to_cpu_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {f"{key}": tensor.detach().cpu().clone() for key, tensor in state_dict.items()}


def _to_weights_only_primitives(value: Any) -> Any:
    """Recursively convert str/int/float subclasses (e.g. TorchVersion) to pure Python builtins."""
    if value is None or type(value) in (bool, int, float, str, bytes):
        return value
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return f"{value}"
    if isinstance(value, Path):
        return f"{value}"
    if isinstance(value, Mapping):
        return {f"{k}": _to_weights_only_primitives(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_weights_only_primitives(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_weights_only_primitives(item) for item in value)
    return value


def validate_model_config(model_config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate checkpoint/API ``model_config`` without coercing strings/ints to bool."""
    if not isinstance(model_config, Mapping):
        raise ValueError(
            f"model_config must be a mapping, got {type(model_config).__name__}"
        )
    validated = dict(model_config)

    max_length = validated.get("max_length", 256)
    doc_stride = validated.get("doc_stride", 64)
    validate_window_budget(max_length, doc_stride)
    validated["max_length"] = max_length
    validated["doc_stride"] = doc_stride

    allow_trunc = validated.get("allow_oversized_word_truncation", False)
    if not isinstance(allow_trunc, bool):
        raise ValueError(
            "model_config['allow_oversized_word_truncation'] must be a bool, "
            f"got {type(allow_trunc).__name__}: {allow_trunc!r}"
        )
    validated["allow_oversized_word_truncation"] = allow_trunc

    dropout = validated.get("dropout", 0.1)
    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, (int, float))
        or not (0.0 <= float(dropout) < 1.0)
    ):
        raise ValueError(f"model_config['dropout'] must be in [0.0, 1.0), got {dropout!r}")
    validated["dropout"] = float(dropout)
    return validated


def save_best_checkpoint(
    model: PhoBERTNER,
    tokenizer: Any,
    run_dir: str | Path,
    *,
    run_id: str,
    code_snapshot_id: str,
    config_sha256: str,
    labels: Sequence[str],
    model_config: Mapping[str, Any],
    train_config: Mapping[str, Any],
    best_epoch: int,
    validation_metrics: Mapping[str, Any],
) -> tuple[Path, str]:
    """Persist ``tokenizer/`` first, compute its fingerprint, then atomically save ``best.pt``."""
    validated_model_config = validate_model_config(model_config)
    target_dir = Path(run_dir)
    tokenizer_dir = target_dir / "tokenizer"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(tokenizer_dir))
    tokenizer_fingerprint = compute_tokenizer_fingerprint(tokenizer_dir)

    backbone_config = _to_weights_only_primitives(model.encoder.config.to_dict())
    payload: dict[str, Any] = {
        "schema_version": 1,
        "checkpoint_kind": "best_model",
        "run_id": f"{run_id}",
        "code_snapshot_id": f"{code_snapshot_id}",
        "config_sha256": f"{config_sha256}",
        "model_state": _to_cpu_state_dict(model.state_dict()),
        "backbone_config": backbone_config,
        "labels": [f"{lbl}" for lbl in labels],
        "model_config": _to_weights_only_primitives(validated_model_config),
        "tokenizer_fingerprint": _to_weights_only_primitives(tokenizer_fingerprint),
        "train_config": _to_weights_only_primitives(train_config),
        "best_epoch": int(best_epoch),
        "validation_metrics": _to_weights_only_primitives(validation_metrics),
        "trainable_parameters": int(model.trainable_parameters()),
    }
    best_path = target_dir / "best.pt"
    atomic_torch_save(payload, best_path)
    return best_path, sha256_file(best_path)


def load_inference_bundle(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load ``best.pt`` and its verified sibling ``tokenizer/`` completely offline in eval mode."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    ckpt_sha256 = sha256_file(ckpt_path)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{ckpt_path}: checkpoint payload must be a mapping")
    if payload.get("schema_version") != 1 or payload.get("checkpoint_kind") != "best_model":
        raise ValueError(
            f"{ckpt_path}: expected schema_version=1 & checkpoint_kind='best_model', "
            f"got schema_version={payload.get('schema_version')!r}, "
            f"checkpoint_kind={payload.get('checkpoint_kind')!r}"
        )

    required_keys = (
        "run_id",
        "code_snapshot_id",
        "config_sha256",
        "model_state",
        "backbone_config",
        "labels",
        "model_config",
        "tokenizer_fingerprint",
    )
    missing = [key for key in required_keys if key not in payload]
    if missing:
        raise ValueError(f"{ckpt_path}: checkpoint missing required keys: {missing}")

    tokenizer_dir = ckpt_path.parent / "tokenizer"
    verify_tokenizer_fingerprint(tokenizer_dir, payload["tokenizer_fingerprint"])

    tokenizer = PhobertTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    labels = list(payload["labels"])
    if not labels:
        raise ValueError(f"{ckpt_path}: labels list must be non-empty")

    model_config = validate_model_config(payload["model_config"])
    dropout = model_config["dropout"]
    model = PhoBERTNER.from_backbone_config(
        payload["backbone_config"],
        num_labels=len(labels),
        dropout=dropout,
    )

    state_dict = payload["model_state"]
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"{ckpt_path}: model_state must be a mapping")

    classifier_weight = state_dict.get("classifier.weight")
    if classifier_weight is None or tuple(classifier_weight.shape)[0] != len(labels):
        raise ValueError(
            f"{ckpt_path}: classifier head output dimension does not match len(labels)={len(labels)}"
        )

    emb_weight = state_dict.get("encoder.embeddings.word_embeddings.weight")
    if emb_weight is not None and len(tokenizer) > int(emb_weight.shape[0]):
        raise ValueError(
            f"{ckpt_path}: tokenizer vocab size ({len(tokenizer)}) exceeds "
            f"embedding table size ({int(emb_weight.shape[0])})"
        )

    model.load_state_dict(state_dict, strict=True)
    target_device = torch.device(device)
    model.to(target_device)
    model.eval()

    metadata = {
        key: payload[key]
        for key in payload
        if key != "model_state"
    }
    return {
        "model": model,
        "tokenizer": tokenizer,
        "labels": labels,
        "model_config": model_config,
        "checkpoint_metadata": metadata,
        "checkpoint_sha256": ckpt_sha256,
    }


def capture_rng_states(
    train_generator: torch.Generator | None = None,
    *,
    include_cuda: bool = False,
) -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU/CUDA, and DataLoader RNG states in weights_only format."""
    py_version, py_state_tuple, py_gauss = random.getstate()
    np_bitgen, np_keys, np_pos, np_has_gauss, np_cached_gauss = np.random.get_state()

    cuda_states: list[torch.Tensor] | None = None
    if include_cuda and torch.cuda.is_available():
        cuda_states = [
            state.to(device="cpu", dtype=torch.uint8).clone()
            for state in torch.cuda.get_rng_state_all()
        ]

    return {
        "python_rng": {
            "version": int(py_version),
            "state": [int(x) for x in py_state_tuple],
            "gauss_next": None if py_gauss is None else float(py_gauss),
        },
        "numpy_rng": {
            "bit_generator": str(np_bitgen),
            "keys": [int(x) for x in np_keys.tolist()],
            "pos": int(np_pos),
            "has_gauss": int(np_has_gauss),
            "cached_gauss": float(np_cached_gauss),
        },
        "torch_cpu_rng": torch.get_rng_state().to(device="cpu", dtype=torch.uint8).clone(),
        "dataloader_generator_rng": (
            train_generator.get_state().to(device="cpu", dtype=torch.uint8).clone()
            if train_generator is not None
            else None
        ),
        "torch_cuda_rng": cuda_states,
    }


def _require_cpu_byte_tensor(name: str, value: Any) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    if value.device.type != "cpu" or value.dtype != torch.uint8:
        raise ValueError(
            f"{name} must be a CPU ByteTensor (uint8), got device={value.device}, dtype={value.dtype}"
        )
    return value


def restore_rng_states(
    rng_states: Mapping[str, Any],
    *,
    train_generator: torch.Generator | None = None,
    device: str | torch.device = "cpu",
) -> bool:
    """Restore RNG states from CPU-only primitives/ByteTensors. Returns ``cuda_count_changed``."""
    if not isinstance(rng_states, Mapping):
        raise ValueError("rng_states must be a mapping")

    py_rng = rng_states.get("python_rng")
    np_rng = rng_states.get("numpy_rng")
    if not isinstance(py_rng, Mapping) or not isinstance(np_rng, Mapping):
        raise ValueError("rng_states must contain 'python_rng' and 'numpy_rng' mappings")

    cpu_rng = _require_cpu_byte_tensor("torch_cpu_rng", rng_states.get("torch_cpu_rng"))
    gen_rng = rng_states.get("dataloader_generator_rng")
    if train_generator is not None:
        gen_tensor = _require_cpu_byte_tensor("dataloader_generator_rng", gen_rng)
    else:
        gen_tensor = None

    cuda_rng = rng_states.get("torch_cuda_rng")
    validated_cuda_states: list[torch.Tensor] | None = None
    if cuda_rng is not None:
        if not isinstance(cuda_rng, list) or not cuda_rng:
            raise ValueError("torch_cuda_rng must be a non-empty list of CPU ByteTensors or None")
        validated_cuda_states = [
            _require_cpu_byte_tensor(f"torch_cuda_rng[{idx}]", item)
            for idx, item in enumerate(cuda_rng)
        ]

    # Commit all RNG restores only after every tensor & field passes validation.
    random.setstate(
        (int(py_rng["version"]), tuple(int(x) for x in py_rng["state"]), py_rng["gauss_next"])
    )
    np.random.set_state(
        (
            str(np_rng["bit_generator"]),
            np.array(np_rng["keys"], dtype=np.uint32),
            int(np_rng["pos"]),
            int(np_rng["has_gauss"]),
            float(np_rng["cached_gauss"]),
        )
    )
    torch.set_rng_state(cpu_rng)
    if train_generator is not None and gen_tensor is not None:
        train_generator.set_state(gen_tensor)

    cuda_count_changed = False
    target_device = torch.device(device)
    if target_device.type == "cuda" and torch.cuda.is_available() and validated_cuda_states is not None:
        current_count = torch.cuda.device_count()
        if len(validated_cuda_states) == current_count:
            torch.cuda.set_rng_state_all(validated_cuda_states)
        else:
            cuda_count_changed = True
            torch.cuda.set_rng_state(validated_cuda_states[0], device=target_device)

    return cuda_count_changed


def save_resume_state(
    resume_path: str | Path,
    *,
    provenance: Mapping[str, Any],
    epoch: int,
    global_optimizer_steps: int,
    amp_skipped_steps: int,
    consecutive_amp_skips: int,
    early_stopping: Mapping[str, Any],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any | None = None,
    train_generator: torch.Generator | None = None,
) -> Path:
    """Atomically save epoch-boundary resume state in ``weights_only=True`` safe format."""
    missing = [key for key in HARD_RESUME_PROVENANCE_KEYS if key not in provenance]
    if missing:
        raise ValueError(f"Resume provenance missing required keys: {missing}")

    include_cuda = str(provenance.get("device_type", "")).lower() == "cuda"
    payload: dict[str, Any] = {
        "schema_version": 1,
        "checkpoint_kind": "resume_state",
        "provenance": _to_weights_only_primitives(provenance),
        "epoch": int(epoch),
        "global_optimizer_steps": int(global_optimizer_steps),
        "amp_skipped_steps": int(amp_skipped_steps),
        "consecutive_amp_skips": int(consecutive_amp_skips),
        "early_stopping": _to_weights_only_primitives(early_stopping),
        "model_state": _to_cpu_state_dict(model.state_dict()),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": _to_weights_only_primitives(scheduler.state_dict()),
        "scaler_state": (
            _to_weights_only_primitives(scaler.state_dict())
            if scaler is not None and hasattr(scaler, "state_dict")
            else None
        ),
        "rng_states": capture_rng_states(train_generator, include_cuda=include_cuda),
    }
    return atomic_torch_save(payload, resume_path)


def load_resume_state(
    resume_path: str | Path,
    expected_provenance: Mapping[str, Any],
    device: str | torch.device,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any | None = None,
    train_generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Load and verify ``last_state.pt`` on CPU, restoring model/optimizer/scheduler/scaler/RNG.

    Follows ARCHITECTURE.md 5.3 strictly:
    - Always loads with ``torch.load(..., map_location="cpu", weights_only=True)``.
    - Enforces hard provenance match (including ``code_snapshot_id``) BEFORE mutating model,
      optimizer, scheduler, scaler, or RNG states.
    - Flags ``hardware_changed=True`` when ``gpu_name`` or ``cuda_version`` differs.
    - Delegates directly to PyTorch ``optimizer.load_state_dict`` without overriding tensor
      devices (preserving ``AdamW`` ``step`` on CPU and moments on parameter device).
    """
    path = Path(resume_path)
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"{path}: failed to load resume checkpoint safely: {exc}") from exc

    if not isinstance(payload, Mapping):
        raise ValueError(f"{path}: resume payload must be a mapping")
    if payload.get("schema_version") != 1 or payload.get("checkpoint_kind") != "resume_state":
        raise ValueError(
            f"{path}: invalid resume checkpoint header "
            f"(schema_version={payload.get('schema_version')!r}, "
            f"checkpoint_kind={payload.get('checkpoint_kind')!r})"
        )

    saved_prov = payload.get("provenance")
    if not isinstance(saved_prov, Mapping):
        raise ValueError(f"{path}: resume checkpoint missing 'provenance' mapping")

    for key in HARD_RESUME_PROVENANCE_KEYS:
        if key not in expected_provenance:
            raise ValueError(f"expected_provenance missing required key: {key!r}")
        if key not in saved_prov:
            raise ValueError(f"{path}: saved provenance missing required key: {key!r}")
        if saved_prov[key] != expected_provenance[key]:
            raise ValueError(
                f"{path}: resume provenance mismatch on {key!r}: "
                f"saved={saved_prov[key]!r} != expected={expected_provenance[key]!r}"
            )

    for required_key in (
        "epoch",
        "global_optimizer_steps",
        "amp_skipped_steps",
        "consecutive_amp_skips",
        "early_stopping",
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "rng_states",
    ):
        if required_key not in payload:
            raise ValueError(f"{path}: resume checkpoint missing key: {required_key!r}")

    saved_hw = {
        "gpu_name": saved_prov.get("gpu_name"),
        "cuda_version": saved_prov.get("cuda_version"),
    }
    current_hw = {
        "gpu_name": expected_provenance.get("gpu_name"),
        "cuda_version": expected_provenance.get("cuda_version"),
    }
    hardware_changed = (
        saved_hw["gpu_name"] != current_hw["gpu_name"]
        or saved_hw["cuda_version"] != current_hw["cuda_version"]
    )
    resume_hardware_diff = (
        {"saved": saved_hw, "current": current_hw} if hardware_changed else None
    )

    target_device = torch.device(device)
    model.to(target_device)
    model.load_state_dict(payload["model_state"], strict=True)

    # Preserve native PyTorch Optimizer.load_state_dict device policy (T005-F04):
    # AdamW keeps scalar state["step"] on CPU and moves exp_avg/exp_avg_sq to parameter device.
    optimizer.load_state_dict(payload["optimizer_state"])
    scheduler.load_state_dict(payload["scheduler_state"])

    if scaler is not None and payload.get("scaler_state") is not None:
        scaler.load_state_dict(payload["scaler_state"])

    cuda_count_changed = restore_rng_states(
        payload["rng_states"],
        train_generator=train_generator,
        device=target_device,
    )
    if cuda_count_changed:
        hardware_changed = True
        resume_hardware_diff = {
            "saved": saved_hw,
            "current": current_hw,
            "cuda_device_count_changed": True,
        }

    return {
        "epoch": int(payload["epoch"]),
        "global_optimizer_steps": int(payload["global_optimizer_steps"]),
        "amp_skipped_steps": int(payload["amp_skipped_steps"]),
        "consecutive_amp_skips": int(payload["consecutive_amp_skips"]),
        "early_stopping": dict(payload["early_stopping"]),
        "hardware_changed": hardware_changed,
        "resume_hardware_diff": resume_hardware_diff,
        "provenance": dict(saved_prov),
    }
