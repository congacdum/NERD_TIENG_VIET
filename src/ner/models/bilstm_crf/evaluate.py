"""Checkpoint evaluation. Run on test only after model selection."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import NERDataset, collate, read_jsonl
from .model import BiLSTMCRF
from .utils import entities, metrics, save_json, save_jsonl


def load_checkpoint(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    labels = saved["labels"]
    model = BiLSTMCRF(len(saved["words"]), len(saved["chars"]), labels, **saved["model_config"]).to(device)
    model.load_state_dict(saved["model_state"])
    model.eval()
    return model, saved


@torch.no_grad()
def predict_rows(model, loader, labels, device):
    rows = []
    for batch in loader:
        paths = model.decode(*(batch[key].to(device) for key in ("word_ids", "char_ids", "lengths", "mask")))
        for i, path in enumerate(paths):
            rows.append({"sentence_id": batch["sentence_ids"][i], "tokens": batch["tokens"][i],
                         "gold_labels": batch["gold_labels"][i],
                         "pred_labels": [labels[j] for j in path]})
    return rows


def evaluate_checkpoint(checkpoint, data_file, output_dir, batch_size=64, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, saved = load_checkpoint(checkpoint, device)
    rows = read_jsonl(data_file)
    label_to_id = {label: i for i, label in enumerate(saved["labels"])}
    dataset = NERDataset(rows, saved["words"], saved["chars"], label_to_id)
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate)
    predictions = predict_rows(model, loader, saved["labels"], device)
    assert all(len(r["tokens"]) == len(r["gold_labels"]) == len(r["pred_labels"]) for r in predictions)
    types = sorted({label[2:] for label in saved["labels"] if label != "O"})
    result = metrics(predictions, types)
    result.update({"checkpoint": str(checkpoint), "data_file": str(data_file), "sentences": len(rows)})
    output_dir = Path(output_dir)
    save_json(output_dir / "metrics.json", result)
    save_jsonl(output_dir / "predictions.jsonl", predictions)
    false_positive = {kind: 0 for kind in types}
    false_negative = {kind: 0 for kind in types}
    examples = []
    for row in predictions:
        actual = set(entities(row["gold_labels"]))
        found = set(entities(row["pred_labels"]))
        missed, extra = actual - found, found - actual
        for kind, _, _ in missed:
            false_negative[kind] += 1
        for kind, _, _ in extra:
            false_positive[kind] += 1
        if (missed or extra) and len(examples) < 20:
            examples.append({"sentence_id": row["sentence_id"], "tokens": row["tokens"],
                             "gold_labels": row["gold_labels"], "pred_labels": row["pred_labels"],
                             "missed_spans": sorted(missed), "extra_spans": sorted(extra)})
    save_json(output_dir / "error_summary.json", {"false_positive_by_type": false_positive,
                                                   "false_negative_by_type": false_negative,
                                                   "examples": examples})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-file", required=True)
    parser.add_argument("--output-dir", default="results/test")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    result = evaluate_checkpoint(args.checkpoint, args.data_file, args.output_dir, args.batch_size)
    print(result)


if __name__ == "__main__":
    main()
