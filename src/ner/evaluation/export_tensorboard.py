"""Retrospective TensorBoard scalar exporter for existing JSON training summaries.

NOTE ON DATA PROVENANCE:
- Reads only recorded epoch-level scalars from saved ``training_summary.json`` files.
- Does not fabricate missing epochs, wall-clock timestamps, or synthetic metrics.
- Exports are marked as retrospective conversions rather than live training-time logs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_training_histories(artifact_root: Path) -> dict[str, dict[str, Any]]:
    """Discover existing JSON training summaries for BiLSTM-CRF and PhoBERT."""
    candidates = {
        "bilstm_crf_full": artifact_root / "checkpoints/bilstm_crf/full/training_summary.json",
        "bilstm_crf_no_char": artifact_root / "checkpoints/bilstm_crf/no_char/training_summary.json",
        "phobert_base_v1": artifact_root / "checkpoints/phobert/base_v1_seed42_r01/training_summary.json",
    }
    found: dict[str, dict[str, Any]] = {}
    for run_name, path in candidates.items():
        if path.is_file():
            found[run_name] = json.loads(path.read_text(encoding="utf-8"))
    return found


def export_retrospective_tensorboard(artifact_root: Path, output_dir: Path) -> dict[str, Any]:
    """Export recorded JSON training scalars to TensorBoard event files if available."""
    histories = load_training_histories(artifact_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    notice = (
        "RETROSPECTIVE TRAINING LOG NOTICE\n"
        "================================\n"
        "These TensorBoard event files were converted retrospectively from saved\n"
        "JSON training_summary.json files (not recorded live during training).\n"
        "No wall-clock timestamps or missing epochs were fabricated.\n"
    )
    (output_dir / "RETROSPECTIVE_NOTICE.txt").write_text(notice, encoding="utf-8")

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        return {
            "exported": False,
            "reason": f"tensorboard package is not installed ({exc}); install tensorboard>=2.14 via requirements.txt to export event files",
            "runs_found": sorted(histories.keys()),
        }

    exported_runs: dict[str, int] = {}
    for run_name, summary in histories.items():
        run_dir = output_dir / run_name
        writer = SummaryWriter(log_dir=str(run_dir))
        history = summary.get("history", [])
        for record in history:
            epoch = int(record["epoch"])
            if "train_loss" in record:
                writer.add_scalar("train/loss", float(record["train_loss"]), epoch)
            if "val_precision" in record:
                writer.add_scalar("val/precision", float(record["val_precision"]), epoch)
            if "val_recall" in record:
                writer.add_scalar("val/recall", float(record["val_recall"]), epoch)
            if "val_f1" in record:
                writer.add_scalar("val/f1", float(record["val_f1"]), epoch)
            if "dev_f1" in record:
                writer.add_scalar("val/f1", float(record["dev_f1"]), epoch)
            if "dev_precision" in record:
                writer.add_scalar("val/precision", float(record["dev_precision"]), epoch)
            if "dev_recall" in record:
                writer.add_scalar("val/recall", float(record["dev_recall"]), epoch)
            if "last_lr" in record:
                writer.add_scalar("train/lr", float(record["last_lr"]), epoch)
        writer.flush()
        writer.close()
        exported_runs[run_name] = len(history)

    return {"exported": True, "output_dir": str(output_dir), "runs": exported_runs}


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrospectively export saved JSON training histories to TensorBoard.")
    parser.add_argument("--artifact-root", default=".")
    parser.add_argument("--output-dir", default="runs/retrospective_tensorboard")
    args = parser.parse_args()
    result = export_retrospective_tensorboard(Path(args.artifact_root).resolve(), Path(args.output_dir).resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
