"""Offline CLI and API for PhoBERT word-level Vietnamese NER inference.

Implements ARCHITECTURE.md section 4 (``predict.py``):
- Loads ``best.pt`` and its fingerprint-verified sibling ``tokenizer/`` strictly offline
  (``local_files_only=True``, ``weights_only=True``, ``model.eval()``).
- Restores ``max_length``, ``doc_stride``, and ``allow_oversized_word_truncation`` directly
  from the checkpoint's ``model_config`` without requiring ``gold_labels``.
- Preserves Vietnamese word-level underscores (``_``) verbatim and extracts strict IOB2 spans.
- CLI output encoding contract:
  - ``--json`` emits strict finite JSON (``allow_nan=False``): literal UTF-8 when stdout uses
    UTF-8 encoding, and ASCII ``\\uXXXX`` Unicode escapes when stdout uses a non-UTF-8 encoding
    (e.g. redirected Windows CP1252 pipe) so ``json.loads()`` always decodes exact Vietnamese
    code points without ``UnicodeEncodeError`` or mojibake.
  - Plain-text output writes UTF-8 bytes directly via ``sys.stdout.buffer`` when available so
    Vietnamese tokens never raise ``UnicodeEncodeError`` on redirected pipes.
"""

from __future__ import annotations

import argparse
import codecs
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from .alignment import (
    build_windows,
    collate_windows,
    extract_batch_window_predictions,
    finalize_split_predictions,
)
from .io_utils import strict_json_dumps
from .metrics import extract_strict_iob2_entities
from .model import load_inference_bundle, validate_model_config


def _stdout_is_utf8() -> bool:
    encoding = getattr(sys.stdout, "encoding", None)
    if not encoding:
        return False
    try:
        return codecs.lookup(encoding).name == "utf-8"
    except LookupError:
        return False


def _write_stdout_utf8(text: str) -> None:
    """Write UTF-8 text to stdout safely even when piped under legacy Windows codepages."""
    payload = text if text.endswith("\n") else text + "\n"
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is not None:
        sys.stdout.flush()
        buffer.write(payload.encode("utf-8"))
        buffer.flush()
        return
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8")
        except (AttributeError, OSError, ValueError):
            pass
    sys.stdout.write(payload)
    sys.stdout.flush()


def _format_cli_json(result: Mapping[str, Any], *, utf8_stdout: bool) -> str:
    if utf8_stdout:
        return strict_json_dumps(result, indent=2)
    return json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False)


def predict_tokens(
    model: torch.nn.Module,
    tokenizer: Any,
    tokens: Sequence[str],
    labels: Sequence[str],
    model_config: Mapping[str, Any],
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Predict BIO labels and strict IOB2 entities for one word-level token sequence."""
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence) or not tokens:
        raise ValueError("tokens must be a non-empty sequence of word strings")

    token_list = list(tokens)
    validated_cfg = validate_model_config(model_config)
    max_length = validated_cfg["max_length"]
    doc_stride = validated_cfg["doc_stride"]
    allow_trunc = validated_cfg["allow_oversized_word_truncation"]

    specs = build_windows(
        token_list,
        tokenizer,
        sentence_id=0,
        tags=None,
        label_to_id=None,
        max_length=max_length,
        doc_stride=doc_stride,
        allow_oversized_word_truncation=allow_trunc,
        drop_unsupervised_windows=True,
    )
    items = [
        {
            "sentence_id": spec.sentence_id,
            "window_index": spec.window_index,
            "input_ids": spec.input_ids,
            "attention_mask": spec.attention_mask,
            "labels": spec.labels,
            "owner_word_indices": spec.owner_word_indices,
            "owner_subword_positions": spec.owner_subword_positions,
        }
        for spec in specs
    ]
    batch = collate_windows(items, pad_token_id=int(tokenizer.pad_token_id))

    target_device = torch.device(device)
    was_training = model.training
    grouped: dict[int, list[tuple[int, str]]] = {}

    try:
        model.eval()
        with torch.no_grad():
            input_ids = batch["input_ids"].to(target_device)
            attention_mask = batch["attention_mask"].to(target_device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask)["logits"]
            assert logits is not None
            extract_batch_window_predictions(
                logits,
                batch,
                labels,
                grouped,
                expected_sentence_ids={0},
            )
    finally:
        model.train(was_training)

    merged = finalize_split_predictions({0: len(token_list)}, grouped)[0]
    spans = extract_strict_iob2_entities(merged)
    entities = [
        {
            "text": " ".join(token_list[start:end]),
            "type": kind,
            "start": start,
            "end": end,
        }
        for kind, start, end in spans
    ]
    return {
        "tokens": token_list,
        "pred_labels": merged,
        "pairs": [[tok, lbl] for tok, lbl in zip(token_list, merged)],
        "entities": entities,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run offline PhoBERT NER inference on a word-level Vietnamese sentence."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt checkpoint.")
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Word-segmented Vietnamese text (whitespace-separated tokens, underscores preserved).",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Target device (default: cpu).")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON output instead of human-readable lines.",
    )
    args = parser.parse_args(argv)

    tokens = args.text.strip().split()
    if not tokens:
        raise ValueError("--text must contain at least one non-whitespace token")

    bundle = load_inference_bundle(Path(args.checkpoint), device=args.device)
    result = predict_tokens(
        bundle["model"],
        bundle["tokenizer"],
        tokens,
        bundle["labels"],
        bundle["model_config"],
        device=args.device,
    )

    if args.json:
        _write_stdout_utf8(_format_cli_json(result, utf8_stdout=_stdout_is_utf8()))
    else:
        lines = [f"{tok}\t{lbl}" for tok, lbl in result["pairs"]]
        if result["entities"]:
            lines.append("Entities:")
            for ent in result["entities"]:
                lines.append(f"  - [{ent['type']}] {ent['text']} ({ent['start']}:{ent['end']})")
        else:
            lines.append("Entities: (none)")
        _write_stdout_utf8("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
