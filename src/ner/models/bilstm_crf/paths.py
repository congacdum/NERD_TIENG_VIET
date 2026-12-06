"""Locate the working tree and read local experiment artifacts."""
import json
import os
from pathlib import Path


def project_root():
    configured = os.environ.get("NER_PROJECT_ROOT")
    if configured is not None:
        if not configured.strip():
            raise FileNotFoundError("NER_PROJECT_ROOT is set to an empty value. Point it to the project directory.")
        candidate = Path(configured).expanduser().resolve()
        if not candidate.is_dir():
            raise FileNotFoundError(f"NER_PROJECT_ROOT does not point to an existing directory: {candidate}")
        for directory in (candidate, *candidate.parents):
            if (directory / "configs/bilstm_crf/default.yaml").is_file():
                return directory
        raise FileNotFoundError("Project root not found. Set NER_PROJECT_ROOT to the project directory.")

    for start in (Path.cwd().resolve(), Path(__file__).resolve().parent):
        for directory in (start, *start.parents):
            if (directory / "configs/bilstm_crf/default.yaml").is_file():
                return directory
    raise FileNotFoundError("Project root not found. Set NER_PROJECT_ROOT to the project directory.")


def data_directory():
    """Directory containing the three PhoNER_COVID19 word JSONL files."""
    configured = os.environ.get("NER_DATA_DIR")
    return Path(configured).expanduser().resolve() if configured else (
        project_root() / "data/PhoNER_COVID19/data/word")


def artifact_root():
    """Root containing checkpoints/, results/ and handover/."""
    configured = os.environ.get("NER_ARTIFACT_ROOT")
    return Path(configured).expanduser().resolve() if configured else project_root()


def require_file(path, remedy):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. {remedy}")
    return path


def read_json(path):
    return json.loads(require_file(path, "Restore the local experiment artifact or see the README.")
                      .read_text(encoding="utf-8"))


def read_prediction_rows(path):
    with require_file(path, "Restore the saved predictions or run evaluation into a new directory.").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
