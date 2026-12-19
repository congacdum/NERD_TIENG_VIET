"""Real research artifact loaders and live/recompute verification helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

from ner.evaluation import (
    PHONER_ALL_BIO_LABELS,
    PHONER_MANIFEST_LABELS,
    align_and_validate,
    compute_metrics,
    load_official_split,
    load_predictions_jsonl,
    sha256_canonical_lf,
    sha256_file,
    verify_with_seqeval,
)
from ner.models.bilstm_crf.paths import artifact_root, data_directory, project_root
from ner.models.phobert.io_utils import compute_code_snapshot_id
from ner.models.phobert.model import verify_tokenizer_fingerprint


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_official_test_benchmark() -> dict[str, Any]:
    """Read official word-level test metrics and parameter metadata from handover artifacts."""
    root = artifact_root()
    no_char = _read_json_if_exists(root / "handover/bilstm_crf/no_char_metrics.json")
    full = _read_json_if_exists(root / "handover/bilstm_crf/full_metrics.json")
    phobert = _read_json_if_exists(root / "handover/phobert/metrics.json")
    bilstm_manifest = _read_json_if_exists(root / "handover/bilstm_crf/manifest.json")
    phobert_manifest = _read_json_if_exists(root / "handover/phobert/manifest.json")

    param_map: dict[str, int | None] = {}
    if bilstm_manifest:
        for entry in bilstm_manifest.get("models", []):
            param_map[entry["model_id"]] = entry.get("trainable_parameters")
    if phobert_manifest:
        for entry in phobert_manifest.get("models", []):
            param_map[entry["model_id"]] = entry.get("trainable_parameters")

    entries = [
        ("BiLSTM-CRF No Char", "bilstm_crf_no_char_seed42", no_char),
        ("BiLSTM-CRF Full", "bilstm_crf_char_cnn_seed42", full),
        ("PhoBERT-base v1", "phobert_base_v1_linear_seed42", phobert),
    ]
    missing = [name for name, _, data in entries if data is None]
    models: list[dict[str, Any]] = []
    for display_name, mid, data in entries:
        if data is None:
            continue
        models.append(
            {
                "display_name": display_name,
                "model_id": data.get("model_id", mid),
                "sentences": data.get("sentences"),
                "micro": data["micro"],
                "per_type": data["per_type"],
                "trainable_parameters": param_map.get(mid),
                "invalid_bio_summary": data.get("invalid_bio_summary"),
            }
        )
    return {"models": models, "missing": missing}


def load_char_cnn_and_oov() -> dict[str, Any]:
    """Read Character CNN validation/OOV comparison and PhoBERT dev OOV metrics."""
    root = artifact_root()
    val_cmp = _read_json_if_exists(root / "results/bilstm_crf/validation_comparison.json")
    phobert_oov = _read_json_if_exists(
        root / "results/phobert/base_v1_seed42_r01/dev/dev_oov_subword_summary.json"
    )
    missing: list[str] = []
    if val_cmp is None:
        missing.append("results/bilstm_crf/validation_comparison.json")
    if phobert_oov is None:
        missing.append("results/phobert/base_v1_seed42_r01/dev/dev_oov_subword_summary.json")
    return {
        "validation_comparison": val_cmp,
        "phobert_dev_oov": phobert_oov,
        "missing": missing,
    }


def load_word_vs_syllable() -> dict[str, Any]:
    """Read separate native, common-coordinate, exact gold-aligned, and dev OOV comparisons."""
    root = artifact_root()
    wvs = _read_json_if_exists(root / "results/bilstm_crf/word_vs_syllable_comparison.json")
    syl_test = _read_json_if_exists(root / "handover/bilstm_crf/syllable_full_metrics.json")
    return {
        "comparison": wvs,
        "syllable_test_metrics": syl_test,
        "missing": [] if wvs is not None else ["results/bilstm_crf/word_vs_syllable_comparison.json"],
    }


def load_llm_benchmarks() -> dict[str, Any]:
    """Read LLM diagnostic (100), fresh (100), runtime summary, and frozen protocol."""
    root = artifact_root()
    diagnostic = _read_json_if_exists(root / "handover/llm/diagnostic_subset_100_comparison.json")
    fresh = _read_json_if_exists(root / "handover/llm/fresh_subset_100_comparison.json")
    runtime = _read_json_if_exists(root / "handover/llm/runtime_and_reliability_summary.json")
    protocol = _read_json_if_exists(root / "handover/llm/frozen_protocol.json")
    missing = [
        rel
        for rel, obj in (
            ("handover/llm/diagnostic_subset_100_comparison.json", diagnostic),
            ("handover/llm/fresh_subset_100_comparison.json", fresh),
            ("handover/llm/runtime_and_reliability_summary.json", runtime),
            ("handover/llm/frozen_protocol.json", protocol),
        )
        if obj is None
    ]
    return {
        "diagnostic": diagnostic,
        "fresh": fresh,
        "runtime": runtime,
        "protocol": protocol,
        "missing": missing,
    }


def load_training_histories() -> dict[str, Any]:
    """Read real per-epoch training histories and detect local TensorBoard runs directories."""
    root = artifact_root()
    specs = (
        ("BiLSTM-CRF Full", "checkpoints/bilstm_crf/full/training_summary.json", 842840),
        ("BiLSTM-CRF No Char", "checkpoints/bilstm_crf/no_char/training_summary.json", 765400),
        ("BiLSTM-CRF Syllable Full", "checkpoints/bilstm_crf/syllable_full_seed42/training_summary.json", 715508),
        ("PhoBERT-base v1", "checkpoints/phobert/base_v1_seed42_r01/training_summary.json", None),
    )
    summaries: list[dict[str, Any]] = []
    missing: list[str] = []
    for name, rel, fallback_params in specs:
        data = _read_json_if_exists(root / rel)
        if data is None:
            missing.append(rel)
            continue
        summaries.append(
            {
                "display_name": name,
                "path": rel,
                "best_epoch": data.get("best_epoch"),
                "best_val_f1": data.get("best_val_f1", data.get("best_dev_f1")),
                "elapsed_seconds": data.get("elapsed_seconds"),
                "trainable_parameters": data.get("trainable_parameters", fallback_params),
                "history": data.get("history", []),
                "training_environment": data.get("training_environment"),
            }
        )

    runs_info: dict[str, list[str]] = {"live": [], "retrospective": []}
    for kind in ("live", "retrospective"):
        run_dir = root / "runs" / kind
        if run_dir.is_dir():
            runs_info[kind] = sorted(p.name for p in run_dir.iterdir() if p.is_dir())
    notice_path = root / "runs/retrospective/RETROSPECTIVE_NOTICE.txt"
    return {
        "summaries": summaries,
        "missing": missing,
        "runs": runs_info,
        "retrospective_notice": notice_path.read_text(encoding="utf-8").strip()
        if notice_path.is_file()
        else None,
    }


@dataclass(frozen=True)
class RecomputeTarget:
    """Definition of one saved prediction artifact suite eligible for metric recomputation."""

    key: str
    label: str
    model_id: str
    level: str  # "word" | "syllable"
    split_relpath: str
    predictions_relpath: str
    metrics_relpath: str
    subset_spec_relpath: str | None = None
    allowed_labels: tuple[str, ...] = PHONER_MANIFEST_LABELS


RECOMPUTE_TARGETS: tuple[RecomputeTarget, ...] = (
    RecomputeTarget(
        key="bilstm_full_test",
        label="BiLSTM-CRF Full — Official Test (3.000 câu)",
        model_id="bilstm_crf_char_cnn_seed42",
        level="word",
        split_relpath="word/test_word.json",
        predictions_relpath="results/bilstm_crf/full/test/predictions.jsonl",
        metrics_relpath="results/bilstm_crf/full/test/metrics.json",
    ),
    RecomputeTarget(
        key="bilstm_no_char_test",
        label="BiLSTM-CRF No Char — Official Test (3.000 câu)",
        model_id="bilstm_crf_no_char_seed42",
        level="word",
        split_relpath="word/test_word.json",
        predictions_relpath="results/bilstm_crf/no_char/test/predictions.jsonl",
        metrics_relpath="results/bilstm_crf/no_char/test/metrics.json",
    ),
    RecomputeTarget(
        key="bilstm_syllable_test",
        label="BiLSTM-CRF Syllable Full — Official Test (3.000 câu)",
        model_id="bilstm_crf_syllable_full",
        level="syllable",
        split_relpath="syllable/test_syllable.json",
        predictions_relpath="results/bilstm_crf/syllable_full_seed42/test/predictions.jsonl",
        metrics_relpath="results/bilstm_crf/syllable_full_seed42/test/metrics.json",
        allowed_labels=PHONER_ALL_BIO_LABELS,
    ),
    RecomputeTarget(
        key="phobert_test",
        label="PhoBERT-base v1 — Official Test (3.000 câu)",
        model_id="phobert_base_v1_linear_seed42",
        level="word",
        split_relpath="word/test_word.json",
        predictions_relpath="results/phobert/base_v1_seed42_r01/test/predictions.jsonl",
        metrics_relpath="results/phobert/base_v1_seed42_r01/test/metrics.json",
        allowed_labels=PHONER_MANIFEST_LABELS,
    ),
    RecomputeTarget(
        key="phobert_dev",
        label="PhoBERT-base v1 — Official Dev (2.000 câu)",
        model_id="phobert_base_v1_linear_seed42",
        level="word",
        split_relpath="word/dev_word.json",
        predictions_relpath="results/phobert/base_v1_seed42_r01/dev/predictions.jsonl",
        metrics_relpath="results/phobert/base_v1_seed42_r01/dev/metrics.json",
        allowed_labels=PHONER_MANIFEST_LABELS,
    ),
    RecomputeTarget(
        key="qwen7b_fresh_100",
        label="Qwen2.5-7B Ollama — Fresh Subset (100 câu, seed=43)",
        model_id="qwen25_7b_ollama_q4km",
        level="word",
        split_relpath="word/test_word.json",
        predictions_relpath="results/llm/qwen25_7b_ollama/fresh_subset_100/predictions.jsonl",
        metrics_relpath="results/llm/qwen25_7b_ollama/fresh_subset_100/metrics.json",
        subset_spec_relpath="handover/llm/fresh_subset_100_spec.json",
        allowed_labels=PHONER_ALL_BIO_LABELS,
    ),
    RecomputeTarget(
        key="qwen1p5b_fresh_100",
        label="Qwen2.5-1.5B FP16 — Fresh Subset (100 câu, seed=43)",
        model_id="qwen25_1p5b_fp16_corrected",
        level="word",
        split_relpath="word/test_word.json",
        predictions_relpath="results/llm/qwen25_1p5b_fp16_corrected/fresh_subset_100/predictions.jsonl",
        metrics_relpath="results/llm/qwen25_1p5b_fp16_corrected/fresh_subset_100/metrics.json",
        subset_spec_relpath="handover/llm/fresh_subset_100_spec.json",
        allowed_labels=PHONER_ALL_BIO_LABELS,
    ),
)

RECOMPUTE_TARGET_BY_KEY: dict[str, RecomputeTarget] = {t.key: t for t in RECOMPUTE_TARGETS}


def get_recompute_target_status() -> list[dict[str, Any]]:
    """Return local availability of saved split and prediction files for each recompute target."""
    art = artifact_root()
    data_base = data_directory().parent
    items: list[dict[str, Any]] = []
    for target in RECOMPUTE_TARGETS:
        split_path = data_base / target.split_relpath
        pred_path = art / target.predictions_relpath
        metrics_path = art / target.metrics_relpath
        spec_ok = True if target.subset_spec_relpath is None else (art / target.subset_spec_relpath).is_file()
        ready = split_path.is_file() and pred_path.is_file() and spec_ok
        items.append(
            {
                "key": target.key,
                "label": target.label,
                "ready": ready,
                "split_exists": split_path.is_file(),
                "predictions_exists": pred_path.is_file(),
                "metrics_exists": metrics_path.is_file(),
                "predictions_relpath": target.predictions_relpath,
            }
        )
    return items


def recompute_metrics_from_saved_predictions(target_key: str) -> dict[str, Any]:
    """Recompute strict IOB2 metrics + seqeval check from local predictions without running inference."""
    if target_key not in RECOMPUTE_TARGET_BY_KEY:
        raise KeyError(f"Unknown recompute target: {target_key!r}")

    target = RECOMPUTE_TARGET_BY_KEY[target_key]
    art = artifact_root()
    data_base = data_directory().parent
    split_path = data_base / target.split_relpath
    pred_path = art / target.predictions_relpath
    metrics_path = art / target.metrics_relpath

    missing: list[str] = []
    if not split_path.is_file():
        missing.append(str(split_path))
    if not pred_path.is_file():
        missing.append(target.predictions_relpath)
    if target.subset_spec_relpath and not (art / target.subset_spec_relpath).is_file():
        missing.append(target.subset_spec_relpath)
    if missing:
        return {
            "ok": False,
            "missing": missing,
            "message": (
                "Thiếu dữ liệu hoặc tệp predictions.jsonl cục bộ để tính lại chỉ số. "
                "Vui lòng khôi phục dataset PhoNER_COVID19 và chạy lệnh tái tạo predictions trong README mục 5–6."
            ),
        }

    official_rows = load_official_split(split_path)
    pred_rows = load_predictions_jsonl(pred_path)
    subset_ids: Sequence[int] | None = None
    if target.subset_spec_relpath:
        spec = json.loads((art / target.subset_spec_relpath).read_text(encoding="utf-8"))
        subset_ids = [int(sid) for sid in spec["sentence_ids"]]

    aligned, report = align_and_validate(
        official_rows,
        pred_rows,
        allowed_labels=target.allowed_labels,
        subset_ids=subset_ids,
        strict_bio=False,
    )
    computed = compute_metrics(aligned)
    seqeval_res = verify_with_seqeval(aligned, computed)
    historical = _read_json_if_exists(metrics_path)

    historical_micro = historical["micro"] if historical and "micro" in historical else None
    delta_f1 = (
        abs(computed["micro"]["f1"] - historical_micro["f1"])
        if historical_micro is not None
        else None
    )

    return {
        "ok": True,
        "banner": "Kết quả được tính lại từ predictions đã lưu.",
        "target_label": target.label,
        "sentences": len(aligned),
        "dataset_sha256_lf": sha256_canonical_lf(split_path),
        "predictions_sha256": sha256_file(pred_path),
        "computed": computed,
        "seqeval_verification": seqeval_res,
        "validation_summary": report.to_summary_dict(),
        "historical_micro": historical_micro,
        "delta_f1": delta_f1,
    }


def load_local_test_sentence_for_verification(
    model_key: str,
    sentence_id: int,
) -> dict[str, Any]:
    """Load pre-segmented official test tokens + gold + saved predictions for local live verification."""
    art = artifact_root()
    data_base = data_directory().parent
    spec_map = {
        "bilstm_crf_full": ("word", "word/test_word.json", "results/bilstm_crf/full/test/predictions.jsonl"),
        "bilstm_crf_no_char": ("word", "word/test_word.json", "results/bilstm_crf/no_char/test/predictions.jsonl"),
        "bilstm_crf_syllable": ("syllable", "syllable/test_syllable.json", "results/bilstm_crf/syllable_full_seed42/test/predictions.jsonl"),
        "phobert_base_v1": ("word", "word/test_word.json", "results/phobert/base_v1_seed42_r01/test/predictions.jsonl"),
    }
    if model_key not in spec_map:
        raise ValueError("Chỉ hỗ trợ đối chiếu saved test predictions cho 4 mô hình BiLSTM-CRF và PhoBERT.")

    level, split_rel, pred_rel = spec_map[model_key]
    split_path = data_base / split_rel
    pred_path = art / pred_rel
    if not split_path.is_file() or not pred_path.is_file():
        raise FileNotFoundError(
            f"Thiếu {split_rel} hoặc {pred_rel} trên máy cục bộ để đối chiếu câu test."
        )

    official_rows = load_official_split(split_path)
    if sentence_id < 0 or sentence_id >= len(official_rows):
        raise ValueError(f"sentence_id phải nằm trong [0, {len(official_rows) - 1}].")

    official_row = official_rows[sentence_id]
    saved_pred_labels: list[str] | None = None
    for row in load_predictions_jsonl(pred_path):
        if int(row.get("sentence_id", -1)) == sentence_id:
            saved_pred_labels = list(row["pred_labels"])
            break

    return {
        "level": level,
        "sentence_id": sentence_id,
        "tokens": list(official_row["tokens"]),
        "gold_labels": list(official_row["gold_labels"]),
        "saved_pred_labels": saved_pred_labels,
    }


def verify_checkpoints_integrity() -> list[dict[str, Any]]:
    """On-demand SHA-256 and provenance verification against published local manifests."""
    art = artifact_root()
    proj = project_root()
    rows: list[dict[str, Any]] = []

    bilstm_manifest = _read_json_if_exists(art / "handover/bilstm_crf/manifest.json") or {}
    expected_by_path: dict[str, tuple[str, str]] = {}
    for entry in bilstm_manifest.get("models", []):
        expected_by_path[entry["checkpoint_path"]] = (entry["model_id"], entry["checkpoint_sha256"])

    for model_id, rel, label in (
        ("bilstm_crf_char_cnn_seed42", "checkpoints/bilstm_crf/full/best.pt", "BiLSTM-CRF Full"),
        ("bilstm_crf_no_char_seed42", "checkpoints/bilstm_crf/no_char/best.pt", "BiLSTM-CRF No Char"),
        ("bilstm_crf_syllable_full", "checkpoints/bilstm_crf/syllable_full_seed42/best.pt", "BiLSTM-CRF Syllable Full"),
    ):
        ckpt = art / rel
        exists = ckpt.is_file()
        actual_sha = sha256_file(ckpt) if exists else None
        expected_sha = expected_by_path.get(rel, (model_id, None))[1]
        status = (
            "Thiếu file"
            if not exists
            else ("Khớp manifest" if expected_sha and actual_sha == expected_sha else "Có file (chưa có hash trong manifest)")
        )
        rows.append(
            {
                "Thành phần": label,
                "Đường dẫn": rel,
                "Tồn tại": "Có" if exists else "Không",
                "SHA-256 thực tế": actual_sha[:16] + "..." if actual_sha else "—",
                "SHA-256 tham chiếu": expected_sha[:16] + "..." if expected_sha else "—",
                "Trạng thái": status,
            }
        )

    phobert_manifest = _read_json_if_exists(art / "handover/phobert/manifest.json") or {}
    ph_entry = (phobert_manifest.get("models") or [{}])[0]
    ph_rel = ph_entry.get("checkpoint_path", "checkpoints/phobert/base_v1_seed42_r01/best.pt")
    ph_ckpt = art / ph_rel
    ph_exists = ph_ckpt.is_file()
    ph_actual = sha256_file(ph_ckpt) if ph_exists else None
    ph_expected = ph_entry.get("checkpoint_sha256")
    rows.append(
        {
            "Thành phần": "PhoBERT-base v1 (best.pt)",
            "Đường dẫn": ph_rel,
            "Tồn tại": "Có" if ph_exists else "Không",
            "SHA-256 thực tế": ph_actual[:16] + "..." if ph_actual else "—",
            "SHA-256 tham chiếu": ph_expected[:16] + "..." if ph_expected else "—",
            "Trạng thái": (
                "Thiếu file"
                if not ph_exists
                else ("Khớp manifest" if ph_actual == ph_expected else "Sai lệch SHA-256")
            ),
        }
    )

    # Verify PhoBERT published code_snapshot_id & tokenizer bundle fingerprint if present.
    snap_actual = compute_code_snapshot_id(proj / "src/ner/models/phobert")
    snap_expected = ph_entry.get("code_snapshot_id")
    rows.append(
        {
            "Thành phần": "PhoBERT Code Snapshot ID",
            "Đường dẫn": "src/ner/models/phobert",
            "Tồn tại": "Có",
            "SHA-256 thực tế": snap_actual[:16] + "...",
            "SHA-256 tham chiếu": snap_expected[:16] + "..." if snap_expected else "—",
            "Trạng thái": "Khớp snapshot" if snap_actual == snap_expected else "Đã thay đổi!",
        }
    )

    tok_dir = ph_ckpt.parent / "tokenizer"
    tok_meta_ok = "Chưa kiểm tra"
    tok_actual_short = "—"
    tok_expected_short = "—"
    if ph_exists and tok_dir.is_dir():
        import torch

        payload = torch.load(ph_ckpt, map_location="cpu", weights_only=True)
        fp = payload.get("tokenizer_fingerprint")
        if fp:
            tok_expected_short = str(fp.get("bundle_sha256", ""))[:16] + "..."
            try:
                tok_res = verify_tokenizer_fingerprint(tok_dir, fp)
                tok_actual_short = tok_res["bundle_sha256"][:16] + "..."
                tok_meta_ok = "Khớp tokenizer bundle"
            except Exception:
                tok_meta_ok = "Sai lệch tokenizer"
    elif not tok_dir.is_dir():
        tok_meta_ok = "Thiếu thư mục tokenizer/"

    rows.append(
        {
            "Thành phần": "PhoBERT Tokenizer Bundle",
            "Đường dẫn": "checkpoints/phobert/base_v1_seed42_r01/tokenizer",
            "Tồn tại": "Có" if tok_dir.is_dir() else "Không",
            "SHA-256 thực tế": tok_actual_short,
            "SHA-256 tham chiếu": tok_expected_short,
            "Trạng thái": tok_meta_ok,
        }
    )
    return rows
