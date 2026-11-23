"""PhoNER_COVID19 word-level JSONL loading and padded batches."""
import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset

PAD, UNK = "<PAD>", "<UNK>"


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if set(row) != {"words", "tags"} or not isinstance(row["words"], list) or not isinstance(row["tags"], list):
                raise ValueError(f"{path}:{number}: expected words/tags lists")
            if not row["words"] or len(row["words"]) != len(row["tags"]):
                raise ValueError(f"{path}:{number}: empty or misaligned sentence")
            if any(not isinstance(x, str) or not x for x in row["words"] + row["tags"]):
                raise ValueError(f"{path}:{number}: empty/non-string token or label")
            rows.append((row["words"], row["tags"]))
    if not rows:
        raise ValueError(f"{path}: no sentences")
    return rows


def build_vocabs(train_rows, min_word_freq=1):
    counts = Counter(token for words, _ in train_rows for token in words)
    words = {PAD: 0, UNK: 1}
    for token in sorted(counts):
        if counts[token] >= min_word_freq:
            words[token] = len(words)
    chars = {PAD: 0, UNK: 1}
    for char in sorted({c for sentence, _ in train_rows for token in sentence for c in token}):
        chars[char] = len(chars)
    labels = sorted({tag for _, tags in train_rows for tag in tags})
    if "O" not in labels or any(tag != "O" and not tag.startswith(("B-", "I-")) for tag in labels):
        raise ValueError("Expected BIO labels including O")
    return words, chars, {tag: i for i, tag in enumerate(labels)}


class NERDataset(Dataset):
    def __init__(self, rows, word_to_id, char_to_id, label_to_id):
        self.rows = rows
        self.word_to_id = word_to_id
        self.char_to_id = char_to_id
        self.label_to_id = label_to_id
        missing = {tag for _, tags in rows for tag in tags} - set(label_to_id)
        if missing:
            raise ValueError(f"Labels absent from training: {sorted(missing)}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        tokens, tags = self.rows[index]
        return {
            "sentence_id": index,
            "tokens": tokens,
            "gold_labels": tags,
            "word_ids": [self.word_to_id.get(w, 1) for w in tokens],
            "char_ids": [[self.char_to_id.get(c, 1) for c in w] for w in tokens],
            "labels": [self.label_to_id[t] for t in tags],
        }


def collate(batch):
    sizes = [len(row["word_ids"]) for row in batch]
    max_seq = max(sizes)
    max_char = max(len(chars) for row in batch for chars in row["char_ids"])
    count = len(batch)
    word_ids = torch.zeros(count, max_seq, dtype=torch.long)
    char_ids = torch.zeros(count, max_seq, max_char, dtype=torch.long)
    labels = torch.zeros(count, max_seq, dtype=torch.long)
    mask = torch.zeros(count, max_seq, dtype=torch.bool)
    for i, row in enumerate(batch):
        size = sizes[i]
        word_ids[i, :size] = torch.tensor(row["word_ids"])
        labels[i, :size] = torch.tensor(row["labels"])
        mask[i, :size] = True
        for j, chars in enumerate(row["char_ids"]):
            char_ids[i, j, :len(chars)] = torch.tensor(chars)
    return {
        "word_ids": word_ids, "char_ids": char_ids,
        "labels": labels, "mask": mask,
        "lengths": torch.tensor(sizes, dtype=torch.long),
        "sentence_ids": [row["sentence_id"] for row in batch],
        "tokens": [row["tokens"] for row in batch],
        "gold_labels": [row["gold_labels"] for row in batch],
    }
