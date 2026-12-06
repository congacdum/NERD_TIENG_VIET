"""Few-shot prompt construction and train-only example selection for Vietnamese NER."""

from __future__ import annotations

import json
import random
from typing import Any, Sequence

from ner.evaluation import PHONER_ENTITY_TYPES, extract_iob2_strict_entities

PROMPT_VERSION = "v3_text_span_schema"

ENTITY_DESCRIPTIONS: dict[str, str] = {
    "PATIENT_ID": "Mã định danh bệnh nhân (ví dụ: BN123)",
    "NAME": "Tên riêng của người",
    "AGE": "Tuổi hoặc số tuổi",
    "GENDER": "Giới tính (nam, nữ)",
    "JOB": "Nghề nghiệp, chức vụ",
    "LOCATION": "Địa danh, địa điểm, tỉnh, thành phố, bệnh viện dùng như địa điểm",
    "ORGANIZATION": "Tên cơ quan, tổ chức, đơn vị, ban ngành, công ty",
    "SYMPTOM_AND_DISEASE": "Triệu chứng, dấu hiệu hoặc tên bệnh",
    "DATE": "Ngày, tháng, thời gian cụ thể",
    "TRANSPORTATION": "Phương tiện di chuyển, số hiệu chuyến bay, tàu xe",
}

ENTITY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "minLength": 1},
                    "type": {"type": "string", "enum": list(PHONER_ENTITY_TYPES)},
                },
                "required": ["text", "type"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["entities"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "Bạn là hệ thống nhận dạng thực thể có tên (NER) cho câu tiếng Việt đã tách từ. "
    "Các token được cách nhau bằng dấu cách; từ ghép giữ nguyên dấu gạch dưới `_`. "
    "Chỉ trích xuất các thực thể thuộc đúng 10 loại sau:\n"
    + "\n".join(f"- {k}: {v}" for k, v in ENTITY_DESCRIPTIONS.items())
    + "\n\nQuy tắc đầu ra:\n"
    "1. Chỉ trả về DUY NHẤT một JSON object hợp lệ có dạng: "
    '{"entities": [{"text": "<chuỗi token y nguyên>", "type": "<ENTITY_TYPE>"}]}\n'
    "2. Trường `text` phải chép nguyên văn từ câu đầu vào (giữ nguyên dấu `_`), liệt kê đúng thứ tự từ trái sang phải.\n"
    "3. Nếu câu không có thực thể nào, trả về {\"entities\": []}.\n"
    "4. Chỉ trả về JSON hợp lệ, không giải thích thêm."
)


def format_indexed_tokens(tokens: Sequence[str]) -> str:
    """Format word-level tokens with 0-based indices (retained for diagnostic/legacy utilities)."""
    return "\n".join(f"{idx}: {tok}" for idx, tok in enumerate(tokens))


def spans_to_entity_dicts(
    tokens: Sequence[str],
    tags: Sequence[str],
    *,
    include_indices: bool = False,
) -> list[dict[str, Any]]:
    """Convert gold BIO tags into compact text-span dicts (with optional span indices)."""
    entities: list[dict[str, Any]] = []
    for entity_type, start, end in extract_iob2_strict_entities(tags):
        item: dict[str, Any] = {
            "text": " ".join(tokens[start:end]),
            "type": entity_type,
        }
        if include_indices:
            item["start"] = start
            item["end"] = end
        entities.append(item)
    return entities


def select_few_shot_examples(
    train_rows: Sequence[tuple[Sequence[str], Sequence[str]]],
    *,
    num_examples: int = 5,
    seed: int = 42,
    max_example_tokens: int | None = 35,
) -> dict[str, Any]:
    """Deterministically select diverse few-shot examples strictly from official train rows.

    When ``max_example_tokens`` is set and enough training sentences qualify, filters candidates
    by token length before greedy rarity/coverage selection while preserving original
    ``train_sentence_id`` indices.
    """
    if num_examples <= 0 or num_examples > len(train_rows):
        raise ValueError(f"num_examples must be in [1, {len(train_rows)}], got {num_examples}")

    candidate_indices = list(range(len(train_rows)))
    if max_example_tokens is not None:
        filtered = [i for i in candidate_indices if len(train_rows[i][0]) <= max_example_tokens]
        if len(filtered) >= num_examples:
            candidate_indices = filtered

    rng = random.Random(seed)
    shuffled = list(candidate_indices)
    rng.shuffle(shuffled)

    type_freq: dict[str, int] = {t: 0 for t in PHONER_ENTITY_TYPES}
    row_types: dict[int, set[str]] = {}
    for idx in range(len(train_rows)):
        types = {etype for etype, _, _ in extract_iob2_strict_entities(train_rows[idx][1])}
        row_types[idx] = types
        for etype in types:
            type_freq[etype] = type_freq.get(etype, 0) + 1

    covered: set[str] = set()
    chosen_indices: list[int] = []
    remaining = set(shuffled)

    while len(chosen_indices) < num_examples and remaining:
        best_idx = max(
            remaining,
            key=lambda i: (
                len(row_types[i] - covered),
                len(row_types[i]),
                -sum(type_freq.get(t, 0) for t in row_types[i]),
                -i,
            ),
        )
        chosen_indices.append(best_idx)
        covered.update(row_types[best_idx])
        remaining.remove(best_idx)

    examples = [
        {
            "train_sentence_id": idx,
            "tokens": list(train_rows[idx][0]),
            "gold_labels": list(train_rows[idx][1]),
        }
        for idx in chosen_indices
    ]
    return {
        "prompt_version": PROMPT_VERSION,
        "seed": seed,
        "max_example_tokens": max_example_tokens,
        "num_examples": len(examples),
        "train_sentence_ids": chosen_indices,
        "covered_entity_types": sorted(covered),
        "examples": examples,
    }


def build_few_shot_messages(
    tokens: Sequence[str],
    few_shot_examples: Sequence[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build chat messages containing system instructions, train demos, and target sentence."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in few_shot_examples:
        ex_tokens = ex["tokens"]
        ex_entities = spans_to_entity_dicts(ex_tokens, ex["gold_labels"], include_indices=False)
        messages.append(
            {
                "role": "user",
                "content": f"Câu: {' '.join(ex_tokens)}",
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps({"entities": ex_entities}, ensure_ascii=False),
            }
        )
    messages.append(
        {
            "role": "user",
            "content": f"Câu: {' '.join(tokens)}",
        }
    )
    return messages
