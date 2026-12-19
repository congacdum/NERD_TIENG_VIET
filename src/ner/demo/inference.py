"""Thin inference adapters, 8 GB VRAM manager, and multi-model entity comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request
from urllib.parse import urlparse, urlunparse
import uuid

from huggingface_hub import snapshot_download
import torch
import yaml

from ner.evaluation.metrics import extract_iob2_strict_entities
from ner.evaluation.schema import PHONER_ENTITY_TYPES, load_official_split
from ner.evaluation.validator import count_invalid_bio_transitions, find_bio_violations
from ner.models.bilstm_crf.dataset import UNK
from ner.models.bilstm_crf.evaluate import load_checkpoint as load_bilstm_checkpoint
from ner.models.bilstm_crf.paths import artifact_root, data_directory, project_root
from ner.models.bilstm_crf.predict import predict_tokens as predict_bilstm_tokens
from ner.models.llm.parser import validate_ollama_localhost_url
from ner.models.llm.prompt import PROMPT_VERSION, select_few_shot_examples
from ner.models.llm.runner import (
    _load_llm,
    _query_ollama_vram_mb,
    infer_sentence as infer_hf_llm_sentence,
    infer_sentence_ollama,
)
from ner.models.phobert.alignment import build_windows, encode_words
from ner.models.phobert.model import load_inference_bundle as load_phobert_bundle
from ner.models.phobert.predict import predict_tokens as predict_phobert_tokens

from .constants import ENTITY_STYLES, MODEL_SPECS, MODEL_SPEC_BY_KEY, ModelSpec
from .preprocessing import PreprocessedInput, PreprocessingError, TokenSpan, preprocess_text

logger = logging.getLogger(__name__)

STATUS_PENDING = "Đang chờ"
STATUS_RUNNING = "Đang xử lý"
STATUS_DONE = "Hoàn thành"
STATUS_UNAVAILABLE = "Không khả dụng"
STATUS_FAILED = "Thất bại"


def format_latency(ms: float) -> str:
    """Format measured latency in ms for short runs or seconds for longer runs."""
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f} s"
    return f"{ms:.1f} ms"


class InferenceError(RuntimeError):
    """Structured error distinguishing missing artifacts, Ollama offline, OOM, and parse failures."""

    def __init__(self, code: str, message: str, *, technical_detail: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.technical_detail = technical_detail


@dataclass(frozen=True)
class EntityRecord:
    """Extracted entity span with both token [start, end) and original-text char [start, end)."""

    text: str
    entity_type: str
    token_start: int  # inclusive
    token_end: int    # exclusive
    char_start: int   # inclusive in original_text (0 if offset_mapping_ok is False)
    char_end: int     # exclusive in original_text (0 if offset_mapping_ok is False)
    raw_token_text: str


@dataclass
class NERResult:
    """Unified inference result consumed across UI pages and tests."""

    model_key: str
    model_name: str
    original_text: str
    input_mode: str
    tokenization_level: str
    tokenizer_name: str
    tokens: list[str]
    token_spans: list[TokenSpan]
    bio_labels: list[str]
    entities: list[EntityRecord]
    preprocess_ms: float
    load_ms: float
    inference_ms: float
    total_ms: float
    device: str
    backend: str
    warnings: list[str] = field(default_factory=list)
    invalid_bio_violations: list[dict[str, Any]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    offset_mapping_ok: bool = True

    def __post_init__(self) -> None:
        if len(self.tokens) != len(self.bio_labels):
            raise ValueError(
                f"Alignment mismatch: len(tokens)={len(self.tokens)} != len(bio_labels)={len(self.bio_labels)}"
            )
        if len(self.tokens) != len(self.token_spans):
            raise ValueError(
                f"Alignment mismatch: len(tokens)={len(self.tokens)} != len(token_spans)={len(self.token_spans)}"
            )


@dataclass(frozen=True)
class ModelAvailability:
    """Fast local availability check result for one model."""

    spec: ModelSpec
    ready: bool
    status_label: str
    reason: str
    state: str = "ready"


def resolve_ollama_url(config_url: str) -> str:
    """Resolve effective localhost Ollama URL, respecting OLLAMA_HOST when set."""
    env_host = os.environ.get("OLLAMA_HOST", "").strip()
    candidate = env_host if env_host else config_url
    if candidate and "://" not in candidate:
        candidate = f"http://{candidate}"
    return validate_ollama_localhost_url(candidate)


def _ollama_candidate_urls(base_url: str) -> list[str]:
    """Prefer IPv4 127.0.0.1 first when config uses localhost to avoid Windows IPv6 ::1 stall."""
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if host == "localhost":
        port_part = f":{parsed.port}" if parsed.port else ""
        ipv4_url = urlunparse(parsed._replace(netloc=f"127.0.0.1{port_part}")).rstrip("/")
        return [ipv4_url, base_url]
    return [base_url]


def _ollama_model_matches(target_model: str, listed_names: Sequence[str]) -> bool:
    normalized_target = target_model.strip()
    if normalized_target in listed_names:
        return True
    if ":" not in normalized_target and f"{normalized_target}:latest" in listed_names:
        return True
    return False


def _probe_ollama_model(
    ollama_url: str,
    ollama_model: str,
    timeout_s: float = 2.0,
) -> tuple[bool, str, str, str]:
    """Check local Ollama reachability and model availability.

    Returns ``(ready, state, message, active_base_url)`` where ``state`` is one of
    ``"ready"``, ``"server_unreachable"``, or ``"model_missing"``.
    """
    try:
        base_url = resolve_ollama_url(ollama_url)
    except ValueError as exc:
        return False, "server_unreachable", str(exc), ollama_url

    payload: dict[str, Any] | None = None
    active_url = base_url
    last_exc: Exception | None = None
    for candidate in _ollama_candidate_urls(base_url):
        tags_url = f"{candidate}/api/tags"
        try:
            with urllib.request.urlopen(tags_url, timeout=timeout_s) as resp:
                if resp.status != 200:
                    last_exc = RuntimeError(f"HTTP {resp.status}")
                    continue
                payload = json.loads(resp.read().decode("utf-8"))
                active_url = candidate
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_exc = exc
            continue

    if payload is None:
        logger.warning("Ollama readiness probe failed for %s: %s", base_url, last_exc)
        return (
            False,
            "server_unreachable",
            "Không kết nối được máy chủ Ollama cục bộ (cổng 11434). Khởi động Ollama bằng lệnh `ollama serve`.",
            base_url,
        )

    listed: list[str] = []
    for entry in payload.get("models", []):
        for field_name in ("name", "model"):
            val = entry.get(field_name)
            if isinstance(val, str) and val.strip():
                listed.append(val.strip())

    if _ollama_model_matches(ollama_model, listed):
        return True, "ready", f"Ollama cục bộ sẵn sàng ({ollama_model}).", active_url

    logger.warning("Ollama reachable at %s but model %r not found in %s", active_url, ollama_model, listed)
    return (
        False,
        "model_missing",
        f"Ollama đang chạy nhưng thiếu model '{ollama_model}'. Chạy `ollama pull {ollama_model}` để tải.",
        active_url,
    )


def check_model_availability(
    model_key: str,
    *,
    ollama_timeout_s: float = 2.0,
) -> ModelAvailability:
    """Perform a fast, non-blocking check without hashing large checkpoints on every rerun."""
    spec = MODEL_SPEC_BY_KEY[model_key]
    art_root = artifact_root()
    proj_root = project_root()

    if spec.family == "bilstm_crf":
        ckpt = art_root / spec.artifact_relpath
        if ckpt.is_file():
            return ModelAvailability(spec, True, "Sẵn sàng", "Checkpoint sẵn sàng.", state="ready")
        return ModelAvailability(
            spec,
            False,
            "Thiếu checkpoint",
            "Không tìm thấy checkpoint cục bộ.",
            state="missing_artifact",
        )

    if spec.family == "phobert":
        ckpt = art_root / spec.artifact_relpath
        tok_dir = ckpt.parent / "tokenizer"
        required_tok = ("vocab.txt", "bpe.codes", "tokenizer_config.json", "special_tokens_map.json")
        if ckpt.is_file() and tok_dir.is_dir() and all((tok_dir / name).is_file() for name in required_tok):
            return ModelAvailability(spec, True, "Sẵn sàng", "Checkpoint và tokenizer sẵn sàng.", state="ready")
        return ModelAvailability(
            spec,
            False,
            "Thiếu checkpoint",
            "Không tìm thấy đầy đủ checkpoint hoặc tokenizer PhoBERT cục bộ.",
            state="missing_artifact",
        )

    # LLM family requires config + frozen_protocol + official train split for 5-shot examples.
    cfg_path = proj_root / spec.artifact_relpath
    if not cfg_path.is_file():
        return ModelAvailability(spec, False, "Thiếu cấu hình", "Không tìm thấy cấu hình LLM.", state="missing_artifact")
    train_path = data_directory() / "train_word.json"
    if not train_path.is_file():
        return ModelAvailability(
            spec,
            False,
            "Thiếu dữ liệu train",
            "Thiếu tập dữ liệu train cục bộ cho few-shot examples.",
            state="missing_artifact",
        )

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    backend = str(cfg.get("backend", ""))
    if backend == "ollama":
        ok, state, msg, _ = _probe_ollama_model(
            str(cfg["ollama_url"]),
            str(cfg["ollama_model"]),
            timeout_s=ollama_timeout_s,
        )
        status_label = (
            "Sẵn sàng"
            if ok
            else ("Thiếu model Ollama" if state == "model_missing" else "Ollama chưa chạy")
        )
        return ModelAvailability(spec, ok, status_label, msg, state=state)

    # hf_transformers local cache check
    try:
        snapshot_download(
            cfg["pretrained_model_name"],
            revision=cfg["pretrained_revision"],
            local_files_only=True,
        )
        return ModelAvailability(
            spec,
            True,
            "Sẵn sàng",
            "Cache cục bộ sẵn sàng.",
            state="ready",
        )
    except Exception:
        return ModelAvailability(
            spec,
            False,
            "Thiếu cache cục bộ",
            f"Chưa có cache offline cho {cfg['pretrained_model_name']}.",
            state="missing_artifact",
        )


def check_all_models_availability(*, ollama_timeout_s: float = 2.0) -> list[ModelAvailability]:
    """Check local availability of all six registered models."""
    return [
        check_model_availability(spec.key, ollama_timeout_s=ollama_timeout_s)
        for spec in MODEL_SPECS
    ]


def build_entities_from_bio(
    preprocessed: PreprocessedInput,
    bio_labels: Sequence[str],
) -> list[EntityRecord]:
    """Extract strict IOB2 entities and map spans back to exact original character offsets."""
    token_texts = preprocessed.token_texts
    spans = extract_iob2_strict_entities(bio_labels)
    records: list[EntityRecord] = []
    for entity_type, tok_start, tok_end in spans:
        raw_tok = " ".join(token_texts[tok_start:tok_end])
        if preprocessed.offset_mapping_ok:
            char_start = preprocessed.tokens[tok_start].char_start
            char_end = preprocessed.tokens[tok_end - 1].char_end
            display_text = preprocessed.original_text[char_start:char_end]
        else:
            char_start = 0
            char_end = 0
            display_text = raw_tok
        records.append(
            EntityRecord(
                text=display_text,
                entity_type=entity_type,
                token_start=tok_start,
                token_end=tok_end,
                char_start=char_start,
                char_end=char_end,
                raw_token_text=raw_tok,
            )
        )
    return records


def _inspect_bilstm_tokens(tokens: Sequence[str], saved: Mapping[str, Any]) -> list[dict[str, Any]]:
    words_vocab = saved["words"]
    chars_vocab = saved["chars"]
    use_char = bool(saved["model_config"].get("use_char_cnn", True))
    rows: list[dict[str, Any]] = []
    for idx, tok in enumerate(tokens):
        in_vocab = tok in words_vocab
        unknown_chars = [ch for ch in tok if ch not in chars_vocab]
        rows.append(
            {
                "index": idx,
                "token": tok,
                "in_train_vocab": in_vocab,
                "word_id": words_vocab.get(tok, words_vocab.get(UNK, 1)),
                "char_count": len(tok),
                "chars_preview": " ".join(list(tok)) if use_char else "Không dùng Char CNN",
                "unknown_chars": "".join(unknown_chars) if unknown_chars else "Không",
            }
        )
    return rows


def _inspect_phobert_subwords(tokens: Sequence[str], tokenizer: Any, model_config: Mapping[str, Any]) -> dict[str, Any]:
    max_length = int(model_config["max_length"])
    doc_stride = int(model_config["doc_stride"])
    allow_trunc = bool(model_config["allow_oversized_word_truncation"])
    encoded = encode_words(
        tokens,
        tokenizer,
        max_content=max_length - 2,
        allow_oversized_word_truncation=allow_trunc,
        sentence_id=0,
    )
    windows = build_windows(
        tokens,
        tokenizer,
        sentence_id=0,
        max_length=max_length,
        doc_stride=doc_stride,
        allow_oversized_word_truncation=allow_trunc,
        drop_unsupervised_windows=True,
    )
    owner_by_word: dict[int, tuple[int, int]] = {}
    for w in windows:
        for w_idx, pos in zip(w.owner_word_indices, w.owner_subword_positions):
            owner_by_word[w_idx] = (w.window_index, pos)

    word_rows: list[dict[str, Any]] = []
    for idx, (word, sub_ids) in enumerate(zip(encoded.words, encoded.word_subwords)):
        pieces = tokenizer.convert_ids_to_tokens(sub_ids)
        win_idx, first_pos = owner_by_word.get(idx, (0, -1))
        word_rows.append(
            {
                "word_index": idx,
                "word_token": word,
                "subword_count": len(pieces),
                "subwords": " ".join(pieces),
                "owner_window": win_idx,
                "first_subword_pos": first_pos,
            }
        )
    return {
        "num_windows": len(windows),
        "max_length": max_length,
        "doc_stride": doc_stride,
        "rows": word_rows,
    }


def _raise_if_llm_parse_failed(model_name: str, audit: Mapping[str, Any]) -> None:
    if audit.get("empty_response"):
        raise InferenceError(
            "llm_parse_failure",
            f"{model_name} trả về phản hồi rỗng; không thể phân tích thực thể.",
        )
    if audit.get("truncated_response"):
        raise InferenceError(
            "llm_parse_failure",
            f"{model_name} bị cắt cụt JSON trước khi hoàn thành đầu ra (vượt giới hạn token sinh).",
        )
    if (
        audit.get("invalid_json")
        or audit.get("missing_entities_field")
        or audit.get("non_list_entities")
        or audit.get("fallback_all_o")
    ):
        raise InferenceError(
            "llm_parse_failure",
            f"{model_name} không trả về JSON đúng cấu trúc thực thể (lỗi phân tích phản hồi, không phải kết quả 0 thực thể).",
        )


def _resolved_torch_device(device_preference: str) -> str:
    if device_preference == "cpu":
        return "cpu"
    if device_preference == "cuda":
        if not torch.cuda.is_available():
            raise InferenceError(
                "cuda_unavailable",
                "Đã chọn thiết bị CUDA nhưng máy hiện không có GPU CUDA khả dụng.",
            )
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


class ModelManager:
    """Lazy model loader and explicit GPU memory manager for 8 GB VRAM laptops."""

    def __init__(self) -> None:
        self._bilstm_cache: dict[tuple[str, str], tuple[Any, dict[str, Any]]] = {}
        self._phobert_cache: dict[str, dict[str, Any]] = {}
        self._llm_hf_cache: dict[str, tuple[Any, Any, str]] = {}
        self._few_shot_examples: list[dict[str, Any]] | None = None
        self._frozen_protocol: dict[str, Any] | None = None
        self._llm_configs: dict[str, dict[str, Any]] = {}

    def loaded_model_descriptions(self) -> list[str]:
        loaded: list[str] = []
        for (key, dev) in sorted(self._bilstm_cache):
            loaded.append(f"{MODEL_SPEC_BY_KEY[key].short_name} [{dev}]")
        for dev in sorted(self._phobert_cache):
            loaded.append(f"{MODEL_SPEC_BY_KEY['phobert_base_v1'].short_name} [{dev}]")
        for dev in sorted(self._llm_hf_cache):
            loaded.append(f"{MODEL_SPEC_BY_KEY['qwen25_1p5b_fp16'].short_name} [{dev}]")
        return loaded

    def get_gpu_memory_info(self, *, query_ollama_ps: bool = True) -> dict[str, Any]:
        info: dict[str, Any] = {
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "free_mb": None,
            "total_mb": None,
            "used_mb": None,
            "torch_allocated_mb": None,
            "torch_reserved_mb": None,
            "ollama_active_vram_mb": None,
        }
        if torch.cuda.is_available():
            try:
                free_b, total_b = torch.cuda.mem_get_info()
                used_b = total_b - free_b
                info["free_mb"] = round(free_b / (1024.0 * 1024.0), 1)
                info["total_mb"] = round(total_b / (1024.0 * 1024.0), 1)
                info["used_mb"] = round(used_b / (1024.0 * 1024.0), 1)
                info["torch_allocated_mb"] = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 1)
                info["torch_reserved_mb"] = round(torch.cuda.memory_reserved() / (1024.0 * 1024.0), 1)
            except Exception:
                pass
        if query_ollama_ps:
            ollama_cfg_path = project_root() / MODEL_SPEC_BY_KEY["qwen25_7b_ollama"].artifact_relpath
            if ollama_cfg_path.is_file():
                cfg = self._load_llm_config("qwen25_7b_ollama")
                resolved_url = resolve_ollama_url(str(cfg.get("ollama_url", "http://localhost:11434")))
                fast_url = _ollama_candidate_urls(resolved_url)[0]
                info["ollama_active_vram_mb"] = _query_ollama_vram_mb(
                    fast_url,
                    str(cfg.get("ollama_model", "qwen2.5:7b")),
                )
        return info

    def _evict_heavy_cuda_models(self, *, keep: str | None = None) -> None:
        """Delete app-held heavy CUDA model references so 8 GB VRAM does not overflow."""
        changed = False
        if keep != "qwen25_1p5b_fp16" and "cuda" in self._llm_hf_cache:
            model, tokenizer, _ = self._llm_hf_cache.pop("cuda")
            del model, tokenizer
            changed = True
        if keep != "phobert_base_v1" and "cuda" in self._phobert_cache:
            bundle = self._phobert_cache.pop("cuda")
            del bundle
            changed = True
        if changed:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def release_gpu(self) -> dict[str, Any]:
        """Release all model references managed by this app and clear PyTorch CUDA cache."""
        before = self.get_gpu_memory_info()
        had_models = bool(self._bilstm_cache or self._phobert_cache or self._llm_hf_cache)
        self._bilstm_cache.clear()
        self._phobert_cache.clear()
        self._llm_hf_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        after = self.get_gpu_memory_info()
        return {
            "released_app_models": had_models,
            "before": before,
            "after": after,
            "note": (
                "torch.cuda.empty_cache() chỉ giải phóng VRAM PyTorch do app quản lý; "
                "VRAM của máy chủ Ollama (nếu đang giữ model) được quản lý độc lập bởi Ollama."
            ),
        }

    def _load_llm_config(self, model_key: str) -> dict[str, Any]:
        if model_key not in self._llm_configs:
            cfg_path = project_root() / MODEL_SPEC_BY_KEY[model_key].artifact_relpath
            if not cfg_path.is_file():
                raise InferenceError(
                    "missing_artifact",
                    f"Không tìm thấy tệp cấu hình LLM: {MODEL_SPEC_BY_KEY[model_key].artifact_relpath}.",
                )
            self._llm_configs[model_key] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        return self._llm_configs[model_key]

    def _get_frozen_few_shot_examples(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if self._few_shot_examples is not None and self._frozen_protocol is not None:
            return self._few_shot_examples, self._frozen_protocol

        proto_path = artifact_root() / "handover/llm/frozen_protocol.json"
        if not proto_path.is_file():
            raise InferenceError(
                "missing_artifact",
                "Thiếu tệp handover/llm/frozen_protocol.json để xác minh giao thức few-shot.",
            )
        protocol = json.loads(proto_path.read_text(encoding="utf-8"))

        train_path = data_directory() / "train_word.json"
        if not train_path.is_file():
            raise InferenceError(
                "missing_artifact",
                "Thiếu tập train PhoNER_COVID19 cục bộ (train_word.json) để lấy đúng 5 ví dụ few-shot đã đóng băng.",
            )
        train_split = load_official_split(train_path)
        train_pairs = [(row["tokens"], row["gold_labels"]) for row in train_split]
        bundle = select_few_shot_examples(
            train_pairs,
            num_examples=int(protocol["num_few_shot"]),
            seed=int(protocol["seed"]),
            max_example_tokens=int(protocol["max_example_tokens"]),
        )
        if bundle["train_sentence_ids"] != protocol["train_example_ids"]:
            raise InferenceError(
                "alignment_error",
                "Danh sách 5 ví dụ train few-shot không khớp với frozen_protocol.json.",
            )
        self._few_shot_examples = bundle["examples"]
        self._frozen_protocol = protocol
        return self._few_shot_examples, self._frozen_protocol

    def _get_bilstm(self, model_key: str, device: str) -> tuple[Any, dict[str, Any], float]:
        cache_key = (model_key, device)
        if cache_key in self._bilstm_cache:
            model, saved = self._bilstm_cache[cache_key]
            return model, saved, 0.0

        spec = MODEL_SPEC_BY_KEY[model_key]
        ckpt_path = artifact_root() / spec.artifact_relpath
        if not ckpt_path.is_file():
            raise InferenceError(
                "missing_artifact",
                f"Không tìm thấy checkpoint {spec.artifact_relpath}. Xem README mục 5–6 để khôi phục hoặc huấn luyện lại.",
            )
        t0 = time.perf_counter()
        model, saved = load_bilstm_checkpoint(ckpt_path, device)
        load_ms = (time.perf_counter() - t0) * 1000.0
        self._bilstm_cache[cache_key] = (model, saved)
        return model, saved, load_ms

    def _get_phobert(self, device: str) -> tuple[dict[str, Any], float]:
        if device in self._phobert_cache:
            return self._phobert_cache[device], 0.0

        if device == "cuda":
            self._evict_heavy_cuda_models(keep="phobert_base_v1")

        spec = MODEL_SPEC_BY_KEY["phobert_base_v1"]
        ckpt_path = artifact_root() / spec.artifact_relpath
        if not ckpt_path.is_file():
            raise InferenceError(
                "missing_artifact",
                f"Không tìm thấy checkpoint {spec.artifact_relpath} hoặc thư mục tokenizer/ đi kèm.",
            )
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        t0 = time.perf_counter()
        try:
            bundle = load_phobert_bundle(ckpt_path, device=device)
        except FileNotFoundError as exc:
            raise InferenceError(
                "missing_artifact",
                "Thiếu tokenizer hoặc checkpoint PhoBERT cục bộ.",
                technical_detail=str(exc),
            ) from exc
        load_ms = (time.perf_counter() - t0) * 1000.0
        self._phobert_cache[device] = bundle
        return bundle, load_ms

    def _get_hf_llm(self, device: str) -> tuple[Any, Any, str, float]:
        if device in self._llm_hf_cache:
            model, tokenizer, active_dev = self._llm_hf_cache[device]
            return model, tokenizer, active_dev, 0.0

        if device == "cuda":
            self._evict_heavy_cuda_models(keep="qwen25_1p5b_fp16")

        cfg = self._load_llm_config("qwen25_1p5b_fp16")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        t0 = time.perf_counter()
        try:
            model, tokenizer, active_dev = _load_llm(
                cfg["pretrained_model_name"],
                cfg["pretrained_revision"],
                local_files_only=True,
                device=device,
            )
        except Exception as exc:
            raise InferenceError(
                "missing_artifact",
                f"Không tải được mô hình cục bộ {cfg['pretrained_model_name']} từ cache offline.",
                technical_detail=str(exc),
            ) from exc
        load_ms = (time.perf_counter() - t0) * 1000.0
        self._llm_hf_cache[device] = (model, tokenizer, active_dev)
        return model, tokenizer, active_dev, load_ms

    def run_inference(
        self,
        model_key: str,
        raw_text: str,
        *,
        input_mode: str = "natural",
        device_preference: str = "auto",
        unload_after_ollama: bool = False,
        ollama_http_post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> NERResult:
        """Run actual inference for one model on arbitrary text."""
        if model_key not in MODEL_SPEC_BY_KEY:
            raise InferenceError("invalid_input", f"Mô hình không hợp lệ: {model_key!r}")

        spec = MODEL_SPEC_BY_KEY[model_key]
        t_total_start = time.perf_counter()

        t_prep0 = time.perf_counter()
        try:
            preprocessed = preprocess_text(
                raw_text,
                input_mode=input_mode,
                tokenization_level=spec.tokenization_level,
            )
        except PreprocessingError as exc:
            raise InferenceError("invalid_input", str(exc)) from exc
        preprocess_ms = (time.perf_counter() - t_prep0) * 1000.0

        token_texts = preprocessed.token_texts
        warnings = list(preprocessed.warnings)
        invalid_bio_violations: list[dict[str, Any]] = []
        details: dict[str, Any] = {}
        load_ms = 0.0
        inference_ms = 0.0
        used_device = ""
        backend_desc = ""

        try:
            if spec.family == "bilstm_crf":
                target_device = _resolved_torch_device(device_preference)
                model, saved, load_ms = self._get_bilstm(model_key, target_device)
                t_inf0 = time.perf_counter()
                out = predict_bilstm_tokens(model, saved, token_texts, device=target_device)
                inference_ms = (time.perf_counter() - t_inf0) * 1000.0
                bio_labels = list(out["pred_labels"])
                used_device = target_device
                backend_desc = f"PyTorch BiLSTM-CRF ({target_device})"
                details["char_inspection"] = _inspect_bilstm_tokens(token_texts, saved)
                details["use_char_cnn"] = bool(saved["model_config"].get("use_char_cnn", True))

            elif spec.family == "phobert":
                target_device = _resolved_torch_device(device_preference)
                bundle, load_ms = self._get_phobert(target_device)
                t_inf0 = time.perf_counter()
                out = predict_phobert_tokens(
                    bundle["model"],
                    bundle["tokenizer"],
                    token_texts,
                    bundle["labels"],
                    bundle["model_config"],
                    device=target_device,
                )
                inference_ms = (time.perf_counter() - t_inf0) * 1000.0
                bio_labels = list(out["pred_labels"])
                used_device = target_device
                backend_desc = f"PhoBERT Linear (HF local offline, {target_device})"
                details["subword_alignment"] = _inspect_phobert_subwords(
                    token_texts, bundle["tokenizer"], bundle["model_config"]
                )

                violations = find_bio_violations(bio_labels)
                invalid_transitions = count_invalid_bio_transitions(bio_labels)
                if violations or invalid_transitions:
                    invalid_bio_violations = [v.to_dict() for v in violations]
                    warnings.append(
                        f"PhoBERT (linear classifier không CRF) sinh {invalid_transitions} chuyển tiếp BIO không hợp lệ "
                        f"tại {len(violations)} vị trí; nhãn gốc được giữ nguyên theo đúng quy trình đánh giá."
                    )

            elif model_key == "qwen25_7b_ollama":
                cfg = self._load_llm_config("qwen25_7b_ollama")
                examples, protocol = self._get_frozen_few_shot_examples()
                # Free app-held HF CUDA models before asking Ollama for GPU execution.
                self._evict_heavy_cuda_models(keep=None)
                active_ollama_url = resolve_ollama_url(str(cfg["ollama_url"]))
                if ollama_http_post_fn is None:
                    ok, state, msg, probed_url = _probe_ollama_model(
                        active_ollama_url, str(cfg["ollama_model"])
                    )
                    if not ok:
                        raise InferenceError("ollama_unavailable", msg)
                    active_ollama_url = probed_url

                keep_alive_val = "0s" if unload_after_ollama else str(cfg.get("keep_alive", "5m"))
                t_inf0 = time.perf_counter()
                try:
                    _, bio_labels, audit = infer_sentence_ollama(
                        token_texts,
                        examples,
                        ollama_url=active_ollama_url,
                        ollama_model=str(cfg["ollama_model"]),
                        seed=int(cfg["seed"]),
                        temperature=float(cfg.get("temperature", 0.0)),
                        num_ctx=int(cfg.get("num_ctx", 4096)),
                        max_new_tokens=int(cfg.get("max_new_tokens", 320)),
                        use_json_schema=bool(cfg.get("use_json_schema", True)),
                        request_timeout_s=float(cfg.get("request_timeout_s", 120.0)),
                        max_retries=int(cfg.get("max_retries", 1)),
                        keep_alive=keep_alive_val,
                        http_post_fn=ollama_http_post_fn,
                    )
                except RuntimeError as exc:
                    logger.error("Ollama inference failed for %s: %s", cfg["ollama_model"], exc)
                    raise InferenceError(
                        "ollama_unavailable",
                        "Yêu cầu suy luận tới máy chủ Ollama cục bộ thất bại hoặc hết thời gian chờ.",
                        technical_detail=str(exc),
                    ) from exc
                inference_ms = (time.perf_counter() - t_inf0) * 1000.0
                _raise_if_llm_parse_failed(spec.display_name, audit)

                vram_mb = (
                    _query_ollama_vram_mb(active_ollama_url, str(cfg["ollama_model"]))
                    if ollama_http_post_fn is None and not unload_after_ollama
                    else None
                )
                used_device = "Ollama local"
                backend_desc = (
                    f"Ollama local ({cfg['ollama_model']}, {cfg.get('quantization', 'Q4_K_M')}, keep_alive={keep_alive_val})"
                )
                details["llm_audit"] = dict(audit)
                details["llm_protocol"] = {
                    "prompt_version": PROMPT_VERSION,
                    "train_example_ids": protocol["train_example_ids"],
                    "keep_alive": keep_alive_val,
                    "ollama_vram_mb": vram_mb,
                }

            elif model_key == "qwen25_1p5b_fp16":
                target_device = _resolved_torch_device(device_preference)
                cfg = self._load_llm_config("qwen25_1p5b_fp16")
                examples, protocol = self._get_frozen_few_shot_examples()
                model, tokenizer, active_dev, load_ms = self._get_hf_llm(target_device)
                t_inf0 = time.perf_counter()
                _, bio_labels, audit = infer_hf_llm_sentence(
                    model,
                    tokenizer,
                    token_texts,
                    examples,
                    device=active_dev,
                    max_new_tokens=int(cfg.get("max_new_tokens", 320)),
                )
                inference_ms = (time.perf_counter() - t_inf0) * 1000.0
                _raise_if_llm_parse_failed(spec.display_name, audit)
                precision_str = "FP16" if active_dev == "cuda" else "FP32"
                used_device = active_dev
                backend_desc = f"Transformers local ({cfg['pretrained_model_name']}, {precision_str}, {active_dev})"
                details["llm_audit"] = dict(audit)
                details["llm_protocol"] = {
                    "prompt_version": PROMPT_VERSION,
                    "train_example_ids": protocol["train_example_ids"],
                }
            else:
                raise InferenceError("invalid_input", f"Không hỗ trợ model_key={model_key!r}")

        except torch.cuda.OutOfMemoryError as exc:
            self.release_gpu()
            raise InferenceError(
                "cuda_oom",
                f"GPU tràn VRAM (CUDA Out Of Memory) khi chạy {spec.display_name}. "
                "Hãy bấm 'Giải phóng bộ nhớ GPU', giảm số mô hình so sánh hoặc chọn thiết bị CPU.",
                technical_detail=str(exc),
            ) from exc

        entities = build_entities_from_bio(preprocessed, bio_labels)
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        return NERResult(
            model_key=spec.key,
            model_name=spec.display_name,
            original_text=preprocessed.original_text,
            input_mode=preprocessed.input_mode,
            tokenization_level=preprocessed.tokenization_level,
            tokenizer_name=preprocessed.tokenizer_name,
            tokens=token_texts,
            token_spans=preprocessed.tokens,
            bio_labels=bio_labels,
            entities=entities,
            preprocess_ms=round(preprocess_ms, 2),
            load_ms=round(load_ms, 2),
            inference_ms=round(inference_ms, 2),
            total_ms=round(total_ms, 2),
            device=used_device,
            backend=backend_desc,
            warnings=warnings,
            invalid_bio_violations=invalid_bio_violations,
            details=details,
            offset_mapping_ok=preprocessed.offset_mapping_ok,
        )


@dataclass
class ComparisonOutcome:
    """Outcome container for sequential multi-model comparison."""

    results: dict[str, NERResult]
    errors: dict[str, InferenceError]
    ordered_keys: list[str]
    comparison_rows: list[dict[str, Any]]


def _classify_span_group(
    group_entities: dict[str, list[EntityRecord]],
    succeeding_keys: Sequence[str],
) -> str:
    present_types = {
        rec.entity_type for key in succeeding_keys for rec in group_entities.get(key, [])
    }
    has_missing = any(not group_entities.get(key) for key in succeeding_keys)
    all_spans = {
        (rec.char_start, rec.char_end)
        for key in succeeding_keys
        for rec in group_entities.get(key, [])
    }
    if len(all_spans) > 1:
        return "Khác ranh giới"
    if len(present_types) > 1:
        return "Khác loại thực thể"
    if not has_missing and len(present_types) == 1:
        return "Đồng thuận"
    return "Chỉ một số mô hình"


def build_entity_comparison_rows(
    results: Mapping[str, NERResult],
    ordered_keys: Sequence[str],
) -> list[dict[str, Any]]:
    """Align model entities by exact/overlapping original-text character spans for fair comparison."""
    succeeding_keys = [k for k in ordered_keys if k in results]
    if not succeeding_keys:
        return []

    items: list[tuple[str, EntityRecord]] = [
        (key, ent) for key in succeeding_keys for ent in results[key].entities
    ]
    if not items:
        return []

    can_use_char_spans = all(results[k].offset_mapping_ok for k in succeeding_keys)
    if not can_use_char_spans:
        # Fallback to normalized surface grouping when char offsets are disabled for safety.
        surface_groups: dict[str, dict[str, list[EntityRecord]]] = {}
        for key, ent in items:
            bucket = surface_groups.setdefault(ent.text, {})
            bucket.setdefault(key, []).append(ent)
        rows = []
        for surface, by_model in surface_groups.items():
            status = _classify_span_group(by_model, succeeding_keys)
            row: dict[str, Any] = {"Thực thể": surface, "Vị trí": "Không khả dụng", "Trạng thái": status}
            for key in succeeding_keys:
                ents = by_model.get(key, [])
                row[MODEL_SPEC_BY_KEY[key].short_name] = (
                    ", ".join(f"{e.entity_type}" for e in ents) if ents else "—"
                )
            rows.append(row)
        return rows

    # Cluster overlapping character intervals deterministically left-to-right.
    sorted_items = sorted(items, key=lambda pair: (pair[1].char_start, pair[1].char_end, pair[0]))
    clusters: list[dict[str, Any]] = []
    for key, ent in sorted_items:
        placed = False
        for cluster in clusters:
            if ent.char_start < cluster["end"] and ent.char_end > cluster["start"]:
                cluster["start"] = min(cluster["start"], ent.char_start)
                cluster["end"] = max(cluster["end"], ent.char_end)
                cluster["by_model"].setdefault(key, []).append(ent)
                placed = True
                break
        if not placed:
            clusters.append(
                {
                    "start": ent.char_start,
                    "end": ent.char_end,
                    "by_model": {key: [ent]},
                }
            )

    original_text = results[succeeding_keys[0]].original_text
    rows = []
    for cluster in clusters:
        c_start, c_end = cluster["start"], cluster["end"]
        by_model = cluster["by_model"]
        status = _classify_span_group(by_model, succeeding_keys)
        row = {
            "Thực thể": original_text[c_start:c_end],
            "Vị trí": f"[{c_start}:{c_end}]",
            "Trạng thái": status,
        }
        for key in succeeding_keys:
            short = MODEL_SPEC_BY_KEY[key].short_name
            ents = by_model.get(key, [])
            if not ents:
                row[short] = "—"
            elif status == "Khác ranh giới":
                row[short] = "; ".join(f"{e.entity_type} ({e.text})" for e in ents)
            else:
                row[short] = ", ".join(e.entity_type for e in ents)
        rows.append(row)
    return rows


def compare_models(
    manager: ModelManager,
    model_keys: Sequence[str],
    raw_text: str,
    *,
    input_mode: str = "natural",
    device_preference: str = "auto",
    progress_callback: Callable[[int, int, ModelSpec], None] | None = None,
    ollama_http_post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
) -> ComparisonOutcome:
    """Run multiple selected models sequentially from lightest to heaviest."""
    if not model_keys:
        raise InferenceError("invalid_input", "Vui lòng chọn ít nhất một mô hình để so sánh.")

    unique_keys = list(dict.fromkeys(model_keys))
    ordered_keys = sorted(unique_keys, key=lambda k: MODEL_SPEC_BY_KEY[k].execution_order)

    # Validate user input once before loading any model.
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise InferenceError("invalid_input", "Vui lòng nhập câu tiếng Việt trước khi so sánh.")

    has_multiple = len(ordered_keys) > 1
    results: dict[str, NERResult] = {}
    errors: dict[str, InferenceError] = {}

    for idx, key in enumerate(ordered_keys, 1):
        spec = MODEL_SPEC_BY_KEY[key]
        if progress_callback is not None:
            progress_callback(idx, len(ordered_keys), spec)
        try:
            res = manager.run_inference(
                key,
                raw_text,
                input_mode=input_mode,
                device_preference=device_preference,
                unload_after_ollama=(key == "qwen25_7b_ollama" and has_multiple),
                ollama_http_post_fn=ollama_http_post_fn if key == "qwen25_7b_ollama" else None,
            )
            results[key] = res
        except InferenceError as exc:
            errors[key] = exc

    rows = build_entity_comparison_rows(results, ordered_keys)
    return ComparisonOutcome(
        results=results,
        errors=errors,
        ordered_keys=ordered_keys,
        comparison_rows=rows,
    )


@dataclass(frozen=True)
class ModelRunEntry:
    """Normalized per-model outcome inside a Run Once – Compare Many session run."""

    model_key: str
    model_name: str
    short_name: str
    status: str  # STATUS_DONE | STATUS_UNAVAILABLE | STATUS_FAILED
    result: NERResult | None = None
    error_code: str | None = None
    error_message: str | None = None
    error_detail: str | None = None


@dataclass
class BatchInferenceRun:
    """Immutable-style snapshot of one Run Once inference across all six models."""

    run_id: str
    input_text: str
    device_preference: str
    status: str  # "completed" | "partial" | "failed"
    ordered_keys: list[str]
    entries: dict[str, ModelRunEntry]

    def successful_results(self, keys: Sequence[str] | None = None) -> dict[str, NERResult]:
        target_keys = keys if keys is not None else self.ordered_keys
        return {
            k: self.entries[k].result
            for k in target_keys
            if k in self.entries and self.entries[k].result is not None
        }

    def default_view_model_key(self) -> str:
        """Prefer PhoBERT-base Fine-tuned if successful, else first successful model."""
        phobert_entry = self.entries.get("phobert_base_v1")
        if phobert_entry is not None and phobert_entry.status == STATUS_DONE:
            return "phobert_base_v1"
        for key in self.ordered_keys:
            if self.entries[key].status == STATUS_DONE:
                return key
        return self.ordered_keys[0]

    def default_compare_keys(self) -> list[str]:
        """Default to BiLSTM No Char + BiLSTM Full + PhoBERT when successful, with safe fallback."""
        preferred = ("bilstm_crf_no_char", "bilstm_crf_full", "phobert_base_v1")
        chosen = [
            k
            for k in preferred
            if k in self.entries and self.entries[k].status == STATUS_DONE
        ]
        if len(chosen) >= 2:
            return chosen
        # Add other succeeding models so user sees a valid multi-model comparison if possible.
        for key in self.ordered_keys:
            if key not in chosen and self.entries[key].status == STATUS_DONE:
                chosen.append(key)
            if len(chosen) >= 3:
                break
        if len(chosen) >= 2:
            return chosen
        return list(self.ordered_keys[: min(3, len(self.ordered_keys))])

    def failed_or_unavailable_keys(self) -> list[str]:
        return [
            k
            for k in self.ordered_keys
            if self.entries[k].status in {STATUS_UNAVAILABLE, STATUS_FAILED}
        ]


def _classify_inference_error_status(code: str) -> str:
    if code in {"missing_artifact", "ollama_unavailable", "cuda_unavailable"}:
        return STATUS_UNAVAILABLE
    return STATUS_FAILED


def _compute_batch_status(entries: Mapping[str, ModelRunEntry]) -> str:
    done_count = sum(1 for entry in entries.values() if entry.status == STATUS_DONE)
    if done_count == len(entries):
        return "completed"
    if done_count > 0:
        return "partial"
    return "failed"


def _execute_one_model_entry(
    manager: ModelManager,
    model_key: str,
    raw_text: str,
    *,
    device_preference: str,
    unload_after_ollama: bool,
    ollama_http_post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
) -> ModelRunEntry:
    spec = MODEL_SPEC_BY_KEY[model_key]
    try:
        res = manager.run_inference(
            model_key,
            raw_text,
            input_mode="natural",
            device_preference=device_preference,
            unload_after_ollama=unload_after_ollama,
            ollama_http_post_fn=ollama_http_post_fn if model_key == "qwen25_7b_ollama" else None,
        )
        return ModelRunEntry(
            model_key=spec.key,
            model_name=spec.display_name,
            short_name=spec.short_name,
            status=STATUS_DONE,
            result=res,
        )
    except InferenceError as exc:
        entry_status = _classify_inference_error_status(exc.code)
        logger.warning(
            "Model %s ended with %s (%s): %s",
            spec.key,
            entry_status,
            exc.code,
            exc.message,
        )
        return ModelRunEntry(
            model_key=spec.key,
            model_name=spec.display_name,
            short_name=spec.short_name,
            status=entry_status,
            result=None,
            error_code=exc.code,
            error_message=exc.message,
            error_detail=exc.technical_detail,
        )
    except Exception as exc:
        logger.exception("Unexpected failure while running model %s", spec.key)
        return ModelRunEntry(
            model_key=spec.key,
            model_name=spec.display_name,
            short_name=spec.short_name,
            status=STATUS_FAILED,
            result=None,
            error_code="unexpected_error",
            error_message=f"Lỗi không mong đợi khi chạy {spec.display_name}.",
            error_detail=f"{type(exc).__name__}: {exc}",
        )


def run_all_models(
    manager: ModelManager,
    raw_text: str,
    *,
    device_preference: str = "auto",
    model_keys: Sequence[str] | None = None,
    status_callback: Callable[[int, int, str, str, dict[str, str]], None] | None = None,
    ollama_http_post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
) -> BatchInferenceRun:
    """Run natural-text NER sequentially across all registered models (Run Once – Compare Many)."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise InferenceError("invalid_input", "Vui lòng nhập văn bản tiếng Việt.")

    # Fail fast on text length guardrails before touching any model.
    try:
        preprocess_text(raw_text, input_mode="natural", tokenization_level="syllable")
    except PreprocessingError as exc:
        raise InferenceError("invalid_input", str(exc)) from exc

    target_keys = (
        list(dict.fromkeys(model_keys))
        if model_keys is not None
        else [spec.key for spec in MODEL_SPECS]
    )
    ordered_keys = sorted(target_keys, key=lambda k: MODEL_SPEC_BY_KEY[k].execution_order)
    total = len(ordered_keys)
    status_map: dict[str, str] = {k: STATUS_PENDING for k in ordered_keys}
    entries: dict[str, ModelRunEntry] = {}

    for idx, key in enumerate(ordered_keys, 1):
        status_map[key] = STATUS_RUNNING
        if status_callback is not None:
            status_callback(idx, total, key, STATUS_RUNNING, dict(status_map))

        entry = _execute_one_model_entry(
            manager,
            key,
            raw_text,
            device_preference=device_preference,
            unload_after_ollama=(key == "qwen25_7b_ollama" and total > 1),
            ollama_http_post_fn=ollama_http_post_fn,
        )
        entries[key] = entry
        status_map[key] = entry.status
        if status_callback is not None:
            status_callback(idx, total, key, entry.status, dict(status_map))

    return BatchInferenceRun(
        run_id=uuid.uuid4().hex[:12],
        input_text=raw_text,
        device_preference=device_preference,
        status=_compute_batch_status(entries),
        ordered_keys=ordered_keys,
        entries=entries,
    )


def retry_single_model(
    manager: ModelManager,
    run: BatchInferenceRun,
    model_key: str,
    *,
    ollama_http_post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
) -> BatchInferenceRun:
    """Retry only one failed/unavailable model without re-running the other models."""
    if model_key not in run.entries:
        raise InferenceError("invalid_input", f"Mô hình {model_key!r} không thuộc lượt chạy hiện tại.")

    updated_entry = _execute_one_model_entry(
        manager,
        model_key,
        run.input_text,
        device_preference=run.device_preference,
        unload_after_ollama=(model_key == "qwen25_7b_ollama" and len(run.ordered_keys) > 1),
        ollama_http_post_fn=ollama_http_post_fn,
    )
    new_entries = dict(run.entries)
    new_entries[model_key] = updated_entry
    return BatchInferenceRun(
        run_id=run.run_id,
        input_text=run.input_text,
        device_preference=run.device_preference,
        status=_compute_batch_status(new_entries),
        ordered_keys=list(run.ordered_keys),
        entries=new_entries,
    )


def parse_manual_gold_annotations(
    raw_text: str,
    annotation_lines: str,
) -> list[EntityRecord]:
    """Parse optional manual gold lines ``text | TYPE`` or ``start:end | TYPE`` on synthetic text."""
    lines = [line.strip() for line in annotation_lines.splitlines() if line.strip()]
    if not lines:
        return []

    allowed = set(PHONER_ENTITY_TYPES)
    parsed: list[EntityRecord] = []
    occupied = [False] * len(raw_text)

    for line_no, line in enumerate(lines, 1):
        if "|" not in line:
            raise ValueError(
                f"Dòng {line_no}: cần đúng định dạng 'Chuỗi thực thể | LOẠI_THỰC_THỂ' hoặc 'start:end | LOẠI'."
            )
        left, etype = (part.strip() for part in line.split("|", 1))
        if etype not in allowed:
            raise ValueError(f"Dòng {line_no}: loại thực thể không hợp lệ ({etype!r}).")

        range_match = re.fullmatch(r"(\d+)\s*:\s*(\d+)", left)
        if range_match:
            c_start, c_end = int(range_match.group(1)), int(range_match.group(2))
            if not (0 <= c_start < c_end <= len(raw_text)):
                raise ValueError(f"Dòng {line_no}: vị trí ký tự [{c_start}:{c_end}] nằm ngoài câu.")
        else:
            # Optional occurrence selector: "Hà Nội #2 | LOCATION"
            occ = 1
            surface = left
            occ_match = re.fullmatch(r"(.*?)\s*#\s*(\d+)", left)
            if occ_match and occ_match.group(1).strip():
                surface = occ_match.group(1).strip()
                occ = int(occ_match.group(2))
            matches = [m.span() for m in re.finditer(re.escape(surface), raw_text)]
            if not matches or occ < 1 or occ > len(matches):
                raise ValueError(
                    f"Dòng {line_no}: không tìm thấy lần xuất hiện thứ {occ} của '{surface}' trong câu gốc."
                )
            c_start, c_end = matches[occ - 1]

        if any(occupied[pos] for pos in range(c_start, c_end)):
            raise ValueError(f"Dòng {line_no}: thực thể gold bị chồng lấn vị trí [{c_start}:{c_end}].")
        for pos in range(c_start, c_end):
            occupied[pos] = True
        parsed.append(
            EntityRecord(
                text=raw_text[c_start:c_end],
                entity_type=etype,
                token_start=0,
                token_end=0,
                char_start=c_start,
                char_end=c_end,
                raw_token_text=raw_text[c_start:c_end],
            )
        )
    return parsed


def evaluate_against_manual_gold(
    results: Mapping[str, NERResult],
    ordered_keys: Sequence[str],
    gold_entities: Sequence[EntityRecord],
) -> list[dict[str, Any]]:
    """Compute exact (char_start, char_end, entity_type) P/R/F1 against user-supplied synthetic gold."""
    gold_set = {(e.char_start, e.char_end, e.entity_type) for e in gold_entities}
    rows: list[dict[str, Any]] = []
    for key in ordered_keys:
        res = results.get(key)
        if res is None or not res.offset_mapping_ok:
            continue
        pred_set = {(e.char_start, e.char_end, e.entity_type) for e in res.entities}
        correct = len(gold_set & pred_set)
        pred_n = len(pred_set)
        gold_n = len(gold_set)
        p = correct / pred_n if pred_n > 0 else 0.0
        r = correct / gold_n if gold_n > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        rows.append(
            {
                "Mô hình": MODEL_SPEC_BY_KEY[key].short_name,
                "Precision": round(p * 100.0, 2),
                "Recall": round(r * 100.0, 2),
                "F1 (%)": round(f1 * 100.0, 2),
                "Đúng / Dự đoán / Gold": f"{correct} / {pred_n} / {gold_n}",
            }
        )
    return rows
