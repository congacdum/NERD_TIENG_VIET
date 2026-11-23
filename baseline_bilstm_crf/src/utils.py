"""Reproducibility and strict entity-span evaluation."""
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def entities(tags):
    """Return (type, start, end-exclusive); invalid I starts a new span."""
    spans = []
    kind = None
    start = None
    for i, tag in enumerate(list(tags) + ["O"]):
        prefix, _, current = tag.partition("-")
        continues = prefix == "I" and kind == current
        if kind is not None and not continues:
            spans.append((kind, start, i))
            kind = None
        if prefix == "B" or (prefix == "I" and not continues):
            kind, start = current, i
    return spans


def metrics(rows, entity_types):
    tp, predicted, gold = Counter(), Counter(), Counter()
    for row in rows:
        actual = set(entities(row["gold_labels"]))
        found = set(entities(row["pred_labels"]))
        for kind, _, _ in actual & found:
            tp[kind] += 1
        for kind, _, _ in actual:
            gold[kind] += 1
        for kind, _, _ in found:
            predicted[kind] += 1

    def scores(types):
        a, b, c = (sum(counter[t] for t in types) for counter in (tp, predicted, gold))
        precision = a / b if b else 0.0
        recall = a / c if c else 0.0
        return {"precision": precision, "recall": recall,
                "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                "correct": a, "predicted": b, "gold": c}

    return {"micro": scores(entity_types), "per_type": {t: scores([t]) for t in entity_types}}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
