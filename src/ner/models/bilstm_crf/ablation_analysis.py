"""Compare fixed validation checkpoints, including entities containing OOV words."""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import NERDataset, collate, read_jsonl
from .paths import artifact_root, data_directory
from .evaluate import load_checkpoint, predict_rows
from .utils import entities, metrics, save_json


def oov_entity_metrics(rows, word_vocab, entity_types):
    correct, predicted, gold = Counter(), Counter(), Counter()
    for row in rows:
        tokens = row["tokens"]
        is_oov = lambda span: any(token not in word_vocab for token in tokens[span[1]:span[2]])
        actual = {span for span in entities(row["gold_labels"]) if is_oov(span)}
        found = {span for span in entities(row["pred_labels"]) if is_oov(span)}
        for kind, _, _ in actual & found:
            correct[kind] += 1
        for kind, _, _ in actual:
            gold[kind] += 1
        for kind, _, _ in found:
            predicted[kind] += 1

    def score(types):
        tp, n_pred, n_gold = (sum(counts[k] for k in types) for counts in (correct, predicted, gold))
        precision = tp / n_pred if n_pred else 0.0
        recall = tp / n_gold if n_gold else 0.0
        return {"precision": precision, "recall": recall,
                "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                "correct": tp, "predicted": n_pred, "gold": n_gold}

    return {"micro": score(entity_types), "per_type": {kind: score([kind]) for kind in entity_types}}


def analyze(full_checkpoint, no_char_checkpoint, data_file, output_file, batch_size=64):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    original = read_jsonl(data_file)
    full_model, full_saved = load_checkpoint(full_checkpoint, device)
    no_char_model, no_char_saved = load_checkpoint(no_char_checkpoint, device)
    if full_saved["words"] != no_char_saved["words"] or full_saved["labels"] != no_char_saved["labels"]:
        raise ValueError("Word vocabulary or BIO labels differ between checkpoints")
    if not full_model.use_char_cnn or no_char_model.use_char_cnn:
        raise ValueError("Checkpoint architectures do not match the comparison")
    full_config, no_char_config = full_saved["train_config"], no_char_saved["train_config"]
    comparable_keys = (set(full_config) | set(no_char_config)) - {"use_char_cnn"}
    if any(full_config.get(key) != no_char_config.get(key) for key in comparable_keys):
        raise ValueError("Training settings differ beyond the character branch")
    types = sorted({label[2:] for label in full_saved["labels"] if label != "O"})
    results = {}
    for name, model, saved, checkpoint in (("full", full_model, full_saved, full_checkpoint),
                                           ("no_char", no_char_model, no_char_saved, no_char_checkpoint)):
        labels = saved["labels"]
        dataset = NERDataset(original, saved["words"], saved["chars"], {label: i for i, label in enumerate(labels)})
        predictions = predict_rows(model, DataLoader(dataset, batch_size=batch_size, collate_fn=collate), labels, device)
        validation = metrics(predictions, types)
        if abs(validation["micro"]["f1"] - saved["validation_metrics"]["micro"]["f1"]) > 1e-12:
            raise ValueError(f"Validation F1 changed for {name}")
        summary = json.loads((Path(checkpoint).parent / "training_summary.json").read_text(encoding="utf-8"))
        results[name] = {"checkpoint": str(checkpoint), "best_epoch": saved["best_epoch"],
                         "trainable_parameters": sum(param.numel() for param in model.parameters() if param.requires_grad),
                         "training_seconds": summary["elapsed_seconds"], "validation": validation,
                         "oov_entity": oov_entity_metrics(predictions, saved["words"], types)}
    result = {"split": "dev_word.json", "sentences": len(original), "device": device,
              "oov_definition": "Entity span contains at least one token absent from training word vocabulary",
              "delta_f1_full_minus_no_char": results["full"]["validation"]["micro"]["f1"] - results["no_char"]["validation"]["micro"]["f1"],
              "models": results}
    save_json(output_file, result)
    return result


def main():
    root = artifact_root()
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-checkpoint", default=root / "checkpoints/bilstm_crf/full/best.pt")
    parser.add_argument("--no-char-checkpoint", default=root / "checkpoints/bilstm_crf/no_char/best.pt")
    parser.add_argument("--data-file", default=data_directory() / "dev_word.json")
    parser.add_argument("--output-file", required=True, help="Use a new path for a recomputed comparison.")
    args = parser.parse_args()
    result = analyze(args.full_checkpoint, args.no_char_checkpoint, args.data_file, args.output_file)
    print(json.dumps({"delta_f1_full_minus_no_char": result["delta_f1_full_minus_no_char"],
                      "models": {name: {"validation": value["validation"]["micro"],
                                         "oov": value["oov_entity"]["micro"],
                                         "trainable_parameters": value["trainable_parameters"],
                                         "training_seconds": value["training_seconds"]}
                                 for name, value in result["models"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
