"""Offline local LLM few-shot NER runner supporting HF Transformers and Ollama localhost."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from ner.evaluation import (
    PHONER_ALL_BIO_LABELS,
    align_and_validate,
    build_metrics_artifact,
    compute_metrics,
    compute_sentence_ids_fingerprint,
    load_official_split,
    save_json,
    select_subset,
    sha256_canonical_lf,
    verify_with_seqeval,
)
from ner.models.bilstm_crf.paths import data_directory, project_root
from ner.models.bilstm_crf.utils import save_jsonl
from ner.models.llm.parser import parse_llm_entities, validate_ollama_localhost_url
from ner.models.llm.prompt import (
    ENTITY_JSON_SCHEMA,
    PROMPT_VERSION,
    build_few_shot_messages,
    select_few_shot_examples,
)


def _load_llm(
    model_name: str,
    revision: str,
    *,
    local_files_only: bool = True,
    device: str | None = None,
):
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if target_device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, local_files_only=local_files_only
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, local_files_only=local_files_only, dtype=dtype
    ).to(target_device)
    model.eval()
    return model, tokenizer, target_device


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


@torch.no_grad()
def infer_sentence(
    model: Any,
    tokenizer: Any,
    tokens: Sequence[str],
    few_shot_examples: Sequence[dict[str, Any]],
    *,
    device: str,
    max_new_tokens: int = 512,
) -> tuple[str, list[str], dict[str, Any]]:
    """Run deterministic HF greedy decoding without artificial newline stop strings."""
    messages = build_few_shot_messages(tokens, few_shot_examples)
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    generated = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
    )
    new_tokens = generated[0][inputs["input_ids"].shape[1] :]
    raw_reply = tokenizer.decode(new_tokens, skip_special_tokens=True)
    pred_labels, audit = parse_llm_entities(raw_reply, tokens)
    audit["prompt_tokens"] = int(inputs["input_ids"].shape[1])
    audit["completion_tokens"] = int(len(new_tokens))
    return raw_reply, pred_labels, audit


def _default_http_post(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _query_ollama_vram_mb(base_url: str, ollama_model: str) -> float | None:
    """Best-effort query of Ollama `/api/ps` for active model VRAM usage."""
    try:
        url = f"{validate_ollama_localhost_url(base_url)}/api/ps"
        with urllib.request.urlopen(url, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for entry in data.get("models", []):
            if entry.get("name") == ollama_model or entry.get("model") == ollama_model:
                vram_bytes = int(entry.get("size_vram", 0))
                if vram_bytes > 0:
                    return round(vram_bytes / (1024.0 * 1024.0), 2)
    except Exception:
        return None
    return None


def infer_sentence_ollama(
    tokens: Sequence[str],
    few_shot_examples: Sequence[dict[str, Any]],
    *,
    ollama_url: str,
    ollama_model: str,
    seed: int = 42,
    temperature: float = 0.0,
    num_ctx: int = 4096,
    max_new_tokens: int = 512,
    use_json_schema: bool = True,
    request_timeout_s: float = 120.0,
    max_retries: int = 1,
    keep_alive: str = "5m",
    http_post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
) -> tuple[str, list[str], dict[str, Any]]:
    """Run deterministic local Ollama chat inference with optional structured JSON schema."""
    base_url = validate_ollama_localhost_url(ollama_url)
    endpoint = f"{base_url}/api/chat"
    post_fn = http_post_fn or _default_http_post
    messages = build_few_shot_messages(tokens, few_shot_examples)
    payload: dict[str, Any] = {
        "model": ollama_model,
        "messages": messages,
        "stream": False,
        "keep_alive": keep_alive,
        "format": ENTITY_JSON_SCHEMA if use_json_schema else "json",
        "options": {
            "temperature": float(temperature),
            "seed": int(seed),
            "num_ctx": int(num_ctx),
            "num_predict": int(max_new_tokens),
        },
    }

    last_err: Exception | None = None
    attempts = max(1, int(max_retries) + 1)
    response: dict[str, Any] | None = None
    retries_used = 0
    for attempt in range(attempts):
        try:
            response = post_fn(endpoint, payload, float(request_timeout_s))
            break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = exc
            retries_used = attempt + 1
            if attempt + 1 < attempts:
                time.sleep(min(2.0 * (attempt + 1), 5.0))

    if response is None:
        raise RuntimeError(f"Ollama request failed after {attempts} attempts: {last_err}") from last_err

    raw_reply = str((response.get("message") or {}).get("content", ""))
    pred_labels, audit = parse_llm_entities(raw_reply, tokens)
    audit["retries"] = retries_used
    if "prompt_eval_count" in response:
        audit["prompt_tokens"] = int(response["prompt_eval_count"])
    if "eval_count" in response:
        audit["completion_tokens"] = int(response["eval_count"])
    return raw_reply, pred_labels, audit


def _load_progress_cache(progress_path: Path, expected_meta: dict[str, Any]) -> dict[int, dict[str, Any]]:
    if not progress_path.exists():
        return {}
    cached: dict[int, dict[str, Any]] = {}
    for line in progress_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("model_id") != expected_meta.get("model_id") or rec.get("prompt_version") != expected_meta.get("prompt_version"):
            raise ValueError(
                f"Existing progress file {progress_path} does not match current run ({rec.get('model_id')} vs {expected_meta.get('model_id')}); pass --overwrite to start fresh."
            )
        cached[int(rec["sentence_id"])] = rec
    return cached


def run_few_shot_ner(
    config_path: str | Path,
    *,
    data_dir: str | Path | None = None,
    split_file: str | Path | None = None,
    subset_file: str | Path | None = None,
    split_name: str | None = None,
    output_dir: str | Path,
    handover_dir: str | Path | None = None,
    handover_prefix: str = "",
    device: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    backend = str(cfg.get("backend", "hf_transformers"))
    resolved_data = Path(data_dir) if data_dir is not None else data_directory()
    train_split = load_official_split(resolved_data / "train_word.json")
    target_split_path = Path(split_file) if split_file is not None else (resolved_data / "test_word.json")
    target_split = load_official_split(target_split_path)

    train_pairs = [(r["tokens"], r["gold_labels"]) for r in train_split]
    max_example_tokens = cfg.get("max_example_tokens", 35)
    demo_bundle = select_few_shot_examples(
        train_pairs,
        num_examples=int(cfg["num_few_shot"]),
        seed=int(cfg["seed"]),
        max_example_tokens=int(max_example_tokens) if max_example_tokens is not None else None,
    )

    if subset_file is not None:
        subset_spec = json.loads(Path(subset_file).read_text(encoding="utf-8"))
        subset_ids = [int(sid) for sid in subset_spec["sentence_ids"]]
    else:
        subset_spec = select_subset(
            target_split,
            size=int(cfg["subset_size"]),
            seed=int(cfg["seed"]),
            strategy=str(cfg["subset_strategy"]),
        )
        subset_ids = subset_spec["sentence_ids"]

    target_by_id = {r["sentence_id"]: r for r in target_split}

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "_progress.jsonl"
    if overwrite and progress_path.exists():
        progress_path.unlink()

    run_meta = {
        "model_id": cfg["model_id"],
        "prompt_version": str(cfg.get("prompt_version", PROMPT_VERSION)),
    }
    cached_by_sid = _load_progress_cache(progress_path, run_meta)

    missing_ids = [sid for sid in subset_ids if sid not in cached_by_sid]
    model = tokenizer = None
    active_device = "ollama"
    if missing_ids and backend == "hf_transformers":
        model, tokenizer, active_device = _load_llm(
            cfg["pretrained_model_name"],
            cfg["pretrained_revision"],
            local_files_only=bool(cfg.get("local_files_only", True)),
            device=device,
        )
        if active_device == "cuda":
            torch.cuda.reset_peak_memory_stats()
    elif backend == "ollama":
        validate_ollama_localhost_url(str(cfg["ollama_url"]))
        active_device = "cuda (ollama)"

    started = time.perf_counter()
    with progress_path.open("a", encoding="utf-8") as prog_f:
        for idx, sid in enumerate(subset_ids, 1):
            row = target_by_id[sid]
            if sid in cached_by_sid and cached_by_sid[sid].get("tokens") == row["tokens"]:
                continue
            t0 = time.perf_counter()
            if backend == "hf_transformers":
                raw_reply, pred_labels, audit = infer_sentence(
                    model,
                    tokenizer,
                    row["tokens"],
                    demo_bundle["examples"],
                    device=active_device,
                    max_new_tokens=int(cfg.get("max_new_tokens", 512)),
                )
            elif backend == "ollama":
                raw_reply, pred_labels, audit = infer_sentence_ollama(
                    row["tokens"],
                    demo_bundle["examples"],
                    ollama_url=str(cfg["ollama_url"]),
                    ollama_model=str(cfg["ollama_model"]),
                    seed=int(cfg["seed"]),
                    temperature=float(cfg.get("temperature", 0.0)),
                    num_ctx=int(cfg.get("num_ctx", 4096)),
                    max_new_tokens=int(cfg.get("max_new_tokens", 512)),
                    use_json_schema=bool(cfg.get("use_json_schema", True)),
                    request_timeout_s=float(cfg.get("request_timeout_s", 120.0)),
                    max_retries=int(cfg.get("max_retries", 1)),
                    keep_alive=str(cfg.get("keep_alive", "5m")),
                )
            else:
                raise ValueError(f"Unsupported LLM backend: {backend!r}")

            latency_s = round(time.perf_counter() - t0, 4)
            rec = {
                "model_id": run_meta["model_id"],
                "prompt_version": run_meta["prompt_version"],
                "sentence_id": sid,
                "tokens": row["tokens"],
                "pred_labels": pred_labels,
                "audit": audit,
                "latency_s": latency_s,
                "raw_reply_chars": len(raw_reply),
            }
            prog_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            prog_f.flush()
            cached_by_sid[sid] = rec
            if idx % 10 == 0 or idx == len(subset_ids):
                print(f"[llm:{cfg['model_id']}] processed {idx}/{len(subset_ids)} sentences", flush=True)

    elapsed_s = round(time.perf_counter() - started, 3)

    peak_vram_mb: float | None = None
    if backend == "hf_transformers" and active_device == "cuda":
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    elif backend == "ollama":
        peak_vram_mb = _query_ollama_vram_mb(str(cfg["ollama_url"]), str(cfg["ollama_model"]))

    pred_rows: list[dict[str, Any]] = []
    audit_totals: Counter[str] = Counter()
    latencies: list[float] = []
    prompt_tokens_list: list[int] = []
    completion_tokens_list: list[int] = []

    for sid in subset_ids:
        row = target_by_id[sid]
        rec = cached_by_sid[sid]
        audit = rec["audit"]
        latencies.append(float(rec.get("latency_s", 0.0)))
        if "prompt_tokens" in audit:
            prompt_tokens_list.append(int(audit["prompt_tokens"]))
        if "completion_tokens" in audit:
            completion_tokens_list.append(int(audit["completion_tokens"]))
        for k, v in audit.items():
            if isinstance(v, bool):
                if v:
                    audit_totals[k] += 1
            elif isinstance(v, int) and k not in {"prompt_tokens", "completion_tokens"}:
                audit_totals[k] += v
        pred_rows.append(
            {
                "sentence_id": sid,
                "tokens": row["tokens"],
                "gold_labels": row["gold_labels"],
                "pred_labels": rec["pred_labels"],
            }
        )

    aligned, report = align_and_validate(
        target_split,
        pred_rows,
        allowed_labels=PHONER_ALL_BIO_LABELS,
        subset_ids=subset_ids,
        strict_bio=False,
    )
    metrics_res = compute_metrics(aligned)
    seqeval_res = verify_with_seqeval(aligned, metrics_res)
    resolved_split_name = split_name or (
        f"{target_split_path.stem.replace('_word', '')} subset (n={len(subset_ids)}, {subset_spec.get('strategy', cfg.get('subset_strategy', 'custom'))}, seed={subset_spec.get('seed', cfg['seed'])})"
    )

    try:
        rel_pred_path = (out_dir / "predictions.jsonl").relative_to(project_root().resolve()).as_posix()
    except ValueError:
        rel_pred_path = (out_dir / "predictions.jsonl").name

    artifact = build_metrics_artifact(
        model_id=cfg["model_id"],
        config_id=cfg["config_id"],
        split=resolved_split_name,
        sentences=len(aligned),
        metrics_result=metrics_res,
        seed=int(cfg["seed"]),
        predictions_path=rel_pred_path,
        dataset_sha256_lf=sha256_canonical_lf(target_split_path),
        sentence_ids_fingerprint=compute_sentence_ids_fingerprint(subset_ids),
        validation_summary=report.to_summary_dict(),
        seqeval_verification=seqeval_res,
        subset_info=subset_spec,
    )
    total_lat = sum(latencies)
    runtime_summary = {
        "sentences": len(aligned),
        "wall_elapsed_seconds": elapsed_s,
        "sum_sentence_latency_seconds": round(total_lat, 3),
        "mean_latency_s": round(total_lat / max(1, len(latencies)), 4),
        "median_latency_s": round(_percentile(latencies, 0.50), 4),
        "p95_latency_s": round(_percentile(latencies, 0.95), 4),
        "sentences_per_minute": round((len(aligned) * 60.0) / total_lat, 2) if total_lat > 0 else 0.0,
        "peak_vram_mb": peak_vram_mb,
        "mean_prompt_tokens": round(sum(prompt_tokens_list) / len(prompt_tokens_list), 2) if prompt_tokens_list else None,
        "mean_completion_tokens": round(sum(completion_tokens_list) / len(completion_tokens_list), 2) if completion_tokens_list else None,
        "fallback_all_o_rate": round(audit_totals["fallback_all_o"] / max(1, len(aligned)), 4),
        "invalid_json_rate": round(audit_totals["invalid_json"] / max(1, len(aligned)), 4),
        "empty_response_rate": round(audit_totals["empty_response"] / max(1, len(aligned)), 4),
        "truncated_response_rate": round(audit_totals["truncated_response"] / max(1, len(aligned)), 4),
    }

    artifact["llm_metadata"] = {
        "backend": backend,
        "prompt_version": PROMPT_VERSION,
        "pretrained_model_name": cfg.get("pretrained_model_name", cfg.get("ollama_model")),
        "pretrained_revision": cfg.get("pretrained_revision", cfg.get("quantization", "ollama_local")),
        "ollama_model": cfg.get("ollama_model"),
        "quantization": cfg.get("quantization", "fp16" if active_device == "cuda" else "fp32"),
        "use_json_schema": bool(cfg.get("use_json_schema", False)) if backend == "ollama" else False,
        "num_ctx": int(cfg["num_ctx"]) if "num_ctx" in cfg else None,
        "max_example_tokens": demo_bundle.get("max_example_tokens"),
        "num_few_shot": int(cfg["num_few_shot"]),
        "train_example_ids": demo_bundle["train_sentence_ids"],
        "covered_entity_types_in_prompt": demo_bundle["covered_entity_types"],
        "do_sample": bool(cfg.get("do_sample", False)),
        "temperature": float(cfg.get("temperature", 0.0)),
        "max_new_tokens": int(cfg.get("max_new_tokens", 512)),
        "stop_strings": None,
        "device": active_device,
    }
    artifact["runtime_summary"] = runtime_summary

    save_jsonl(out_dir / "predictions.jsonl", aligned)
    save_json(out_dir / "metrics.json", artifact)
    parse_summary = {
        "model_id": cfg["model_id"],
        "prompt_version": PROMPT_VERSION,
        "sentences": len(aligned),
        "audit_totals": dict(sorted(audit_totals.items())),
        "runtime_summary": runtime_summary,
        "validation_summary": report.to_summary_dict(),
    }
    save_json(out_dir / "parse_summary.json", parse_summary)

    if handover_dir is not None:
        h_dir = Path(handover_dir)
        h_dir.mkdir(parents=True, exist_ok=True)
        save_json(h_dir / f"{handover_prefix}metrics.json", artifact)
        save_json(h_dir / f"{handover_prefix}parse_summary.json", parse_summary)
        if subset_file is None and not handover_prefix:
            save_json(h_dir / "subset_100_spec.json", subset_spec)

    return artifact


def main() -> int:
    root = project_root()
    parser = argparse.ArgumentParser(description="Run offline local LLM few-shot NER on PhoNER_COVID19.")
    parser.add_argument("--config", default=str(root / "configs/llm/qwen25_1p5b_fp16.yaml"))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--split-file", default=None)
    parser.add_argument("--subset-file", default=None)
    parser.add_argument("--split-name", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--handover-dir", default=None)
    parser.add_argument("--handover-prefix", default="")
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    res = run_few_shot_ner(
        args.config,
        data_dir=args.data_dir,
        split_file=args.split_file,
        subset_file=args.subset_file,
        split_name=args.split_name,
        output_dir=args.output_dir,
        handover_dir=args.handover_dir,
        handover_prefix=args.handover_prefix,
        device=args.device,
        overwrite=args.overwrite,
    )
    print(f"[{res['model_id']}] micro:", res["micro"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
