"""Locate the project root, dataset directory, and artifacts for PhoBERT NER."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from .io_utils import sha256_bytes, strict_json_loads

PHOBERT_CONFIG_RELPATH = Path("configs") / "phobert" / "default.yaml"


def _is_phobert_project_root(directory: Path) -> bool:
    return (directory / "pyproject.toml").is_file() and (
        directory / PHOBERT_CONFIG_RELPATH
    ).is_file()


def project_root() -> Path:
    """Resolve the repository root independently of other model subfolders.

    Resolution order:
    1. If ``NER_PROJECT_ROOT`` is set, validate/walk up from that explicit path
       (failing fast if invalid instead of silently falling back).
    2. Otherwise walk up from ``Path.cwd()``; if not found, walk up from this
       package file so CLI/notebooks launched outside the repo still resolve cleanly.
    """
    configured = os.environ.get("NER_PROJECT_ROOT")
    if configured is not None:
        if not configured.strip():
            raise FileNotFoundError(
                "NER_PROJECT_ROOT is set to an empty value. Point it to the project directory."
            )
        candidate = Path(configured).expanduser().resolve()
        if not candidate.is_dir():
            raise FileNotFoundError(
                f"NER_PROJECT_ROOT does not point to an existing directory: {candidate}"
            )
        for directory in (candidate, *candidate.parents):
            if _is_phobert_project_root(directory):
                return directory
        raise FileNotFoundError(
            f"Project root not found from NER_PROJECT_ROOT={candidate}. "
            f"Expected pyproject.toml and {PHOBERT_CONFIG_RELPATH.as_posix()}."
        )

    cwd = Path.cwd().resolve()
    for directory in (cwd, *cwd.parents):
        if _is_phobert_project_root(directory):
            return directory

    module_dir = Path(__file__).resolve().parent
    for directory in (module_dir, *module_dir.parents):
        if _is_phobert_project_root(directory):
            return directory

    raise FileNotFoundError(
        "Project root not found. Set NER_PROJECT_ROOT to the repository root directory."
    )


def data_directory() -> Path:
    """Return the directory containing the three PhoNER_COVID19 word-level JSONL files."""
    configured = os.environ.get("NER_DATA_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return project_root() / "data" / "PhoNER_COVID19" / "data" / "word"


def artifact_root() -> Path:
    """Return the root directory containing checkpoints/, results/, and handover/."""
    configured = os.environ.get("NER_ARTIFACT_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return project_root()


def require_file(path: str | Path, remedy: str) -> Path:
    """Ensure ``path`` points to an existing regular file, otherwise raise with remedy."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing {resolved}. {remedy}")
    return resolved


def read_json(path: str | Path) -> Any:
    """Read a strict UTF-8 JSON file using ``require_file``."""
    target = require_file(
        path,
        "Restore the local PhoBERT artifact or rerun the corresponding step.",
    )
    raw_bytes = target.read_bytes()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        line_no = raw_bytes[: exc.start].count(b"\n") + 1
        raise ValueError(f"{target}:{line_no}: invalid UTF-8 encoding: {exc}") from exc
    return strict_json_loads(text, context=str(target))


def read_prediction_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read word-level prediction JSONL rows strictly with file and physical line numbers on failure."""
    target = require_file(
        path,
        "Restore the saved predictions.jsonl or rerun evaluation into a new directory.",
    )
    rows: list[dict[str, Any]] = []
    with target.open("rb") as handle:
        for line_no, raw_bytes in enumerate(handle, 1):
            try:
                raw_line = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(
                    f"{target}:{line_no}: invalid UTF-8 encoding: {exc}"
                ) from exc
            if not raw_line.strip():
                raise ValueError(f"{target}:{line_no}: empty/blank line is not allowed")
            row = strict_json_loads(raw_line, context=f"{target}:{line_no}")
            if not isinstance(row, dict):
                raise ValueError(
                    f"{target}:{line_no}: expected JSON object, got {type(row).__name__}"
                )
            rows.append(row)
    if not rows:
        raise ValueError(f"{target}: prediction JSONL file contains no rows")
    return rows


def load_yaml_config(path: str | Path) -> tuple[dict[str, Any], str]:
    """Read and hash a YAML config file in a single read from one resolved path.

    Returns ``(config_dict, config_sha256_canonical_lf)``.
    """
    target = require_file(
        path,
        "Check the path to configs/phobert/default.yaml or pass --config explicitly.",
    ).resolve()
    raw_bytes = target.read_bytes()
    try:
        decoded_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        line_no = raw_bytes[: exc.start].count(b"\n") + 1
        raise ValueError(f"{target}:{line_no}: invalid UTF-8 encoding: {exc}") from exc
    canonical_text = decoded_text.replace("\r\n", "\n").replace("\r", "\n")
    config_sha256 = sha256_bytes(canonical_text.encode("utf-8"))
    try:
        parsed = yaml.safe_load(canonical_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{target}: invalid YAML: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{target}: expected a YAML mapping at top level")
    return parsed, config_sha256
