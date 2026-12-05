"""Deterministic seeding, atomic UTF-8 LF writers, and raw/LF SHA-256 helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import uuid
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

_HASH_CHUNK_SIZE = 1024 * 1024


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU/CUDA random number generators."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {type(seed).__name__}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 directly on exact raw bytes on disk.

    Used for binary checkpoints (``.pt``, ``.bin``) and external dataset splits
    without any line-ending normalization.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {target}")
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_canonical_lf(path: str | Path) -> str:
    """Compute SHA-256 on canonical UTF-8 LF bytes without modifying the file on disk.

    Used for PhoBERT-generated JSON/JSONL/YAML and Python source files so hashes
    match Git blobs even under Windows ``core.autocrlf=true`` checkouts.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Cannot hash missing text file: {target}")
    raw_bytes = target.read_bytes()
    # Decode strictly as UTF-8, normalize CRLF/CR to LF in memory, then re-encode.
    text = raw_bytes.decode("utf-8")
    canonical = text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    return sha256_bytes(canonical)


def _temp_sibling_path(target: Path) -> Path:
    token = f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    return target.parent / token


def _atomic_write_bytes(path: str | Path, payload: bytes) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _temp_sibling_path(target)
    try:
        with tmp_path.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def strict_json_dumps(
    value: Any,
    *,
    indent: int | None = None,
    separators: tuple[str, str] | None = None,
) -> str:
    """Serialize ``value`` to strict RFC 8259 JSON, rejecting NaN/Infinity/-Infinity."""
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=indent,
        separators=separators,
        allow_nan=False,
    )


def strict_json_loads(text: str, *, context: str = "") -> Any:
    """Parse strict RFC 8259 JSON, rejecting duplicate object keys and any non-finite floats."""
    prefix = f"{context}: " if context else ""

    def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, val in pairs:
            if key in result:
                raise ValueError(f"{prefix}duplicate JSON key {key!r}")
            result[key] = val
        return result

    def _reject_non_finite(token: str) -> Any:
        raise ValueError(f"{prefix}non-finite JSON constant {token!r} is not allowed")

    def _parse_finite_float(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"{prefix}non-finite JSON float {token!r} is not allowed")
        return value

    try:
        return json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_non_finite,
            parse_float=_parse_finite_float,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{prefix}invalid JSON: {exc}") from exc


def save_json(path: str | Path, value: Any) -> Path:
    """Atomically write strict formatted JSON encoded as UTF-8 with LF (``\\n``) endings."""
    try:
        text = strict_json_dumps(value, indent=2) + "\n"
    except ValueError as exc:
        raise ValueError(f"{path}: cannot serialize JSON: {exc}") from exc
    canonical_bytes = text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    return _atomic_write_bytes(path, canonical_bytes)


def save_jsonl(path: str | Path, rows: Iterable[Any]) -> Path:
    """Atomically write strict JSONL encoded as UTF-8 with LF (``\\n``) endings."""
    lines: list[str] = []
    for line_no, row in enumerate(rows, 1):
        try:
            encoded = strict_json_dumps(row)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: cannot serialize JSONL row: {exc}") from exc
        lines.append(encoded.replace("\r\n", "\n").replace("\r", "\n"))
    content = ("\n".join(lines) + "\n") if lines else ""
    return _atomic_write_bytes(path, content.encode("utf-8"))


def atomic_torch_save(payload: Any, path: str | Path) -> Path:
    """Atomically save a PyTorch checkpoint via sibling ``.tmp`` -> ``fsync`` -> ``os.replace``.

    Cleans up any temporary file on failure so an existing checkpoint is never
    partially overwritten and no ``.tmp`` debris is left behind.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _temp_sibling_path(target)
    try:
        with tmp_path.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def compute_code_snapshot_id(package_dir: str | Path) -> str:
    """Compute a deterministic fingerprint over all ``*.py`` files under ``package_dir``.

    Follows the T007-F04 contract:
    - Recursively collects ``*.py`` files under ``package_dir`` excluding ``__pycache__``.
    - Sorts entries by POSIX relative path.
    - Hashes each file with ``sha256_canonical_lf`` (so LF/CRLF checkouts match).
    - Hashes compact canonical JSON ``[[rel_posix, sha256_lf], ...]`` with SHA-256.
    """
    root = Path(package_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"package_dir is not an existing directory: {root}")

    entries: list[list[str]] = []
    for file_path in root.rglob("*.py"):
        rel = file_path.relative_to(root)
        if "__pycache__" in rel.parts:
            continue
        if file_path.is_file():
            entries.append([rel.as_posix(), sha256_canonical_lf(file_path)])

    if not entries:
        raise ValueError(f"No Python source files found under {root}")

    entries.sort(key=lambda item: item[0])
    manifest_bytes = strict_json_dumps(
        entries,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256_bytes(manifest_bytes)
