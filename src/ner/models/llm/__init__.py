"""Offline local LLM few-shot NER package (Person 3 extension)."""

from .parser import parse_llm_entities
from .prompt import (
    ENTITY_DESCRIPTIONS,
    SYSTEM_PROMPT,
    build_few_shot_messages,
    format_indexed_tokens,
    select_few_shot_examples,
)

__all__ = [
    "ENTITY_DESCRIPTIONS",
    "SYSTEM_PROMPT",
    "build_few_shot_messages",
    "format_indexed_tokens",
    "parse_llm_entities",
    "select_few_shot_examples",
]
