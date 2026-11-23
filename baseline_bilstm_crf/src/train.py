"""Train on train split, select by validation entity F1, then evaluate test separately."""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from .data import NERDataset, build_vocabs, collate, read_jsonl
from .evaluate import predict_rows
from .model import BiLSTMCRF
from .utils import metrics, save_json, set_seed


def move(batch, device):
    return [batch[key].to(device) for key in ("word_ids", "char_ids", "lengths", "labels", "mask")]


def train_epoch(model, loader, optimizer, device, clip):
    model.train()
    total = 0.0
    for batch in loader:
        words, chars, lengths, labels, mask = move(batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(words, chars, lengths, labels, mask)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total += loss.item() * len(words)
    return total / len(loader.dataset)


def run(config, data_dir, output_dir, mode="train"):
    set_seed(config["seed"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    train_rows = read_jsonl(data_dir / "train_word.json")
    dev_rows = read_jsonl(data_dir / "dev_word.json")
    words, chars, label_to_id = build_vocabs(train_rows, config["min_word_freq"])
    if mode == "smoke":
        train_rows, dev_rows = train_rows[:64], dev_rows[:32]
    elif mode == "overfit":
        train_rows = train_rows[:8]
        dev_rows = train_rows
    labels = [tag for tag, _ in sorted(label_to_id.items(), key=lambda x: x[1])]
    train_set = NERDataset(train_rows, words, chars, label_to_id)
    dev_set = NERDataset(dev_rows, words, chars, label_to_id)
    batch_size = len(train_set) if mode == "overfit" else config["batch_size"]
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=mode != "overfit", collate_fn=collate)
    dev_loader = DataLoader(dev_set, batch_size=config["batch_size"], collate_fn=collate)
    model_config = {key: config[key] for key in ("word_dim", "char_dim", "char_filters", "hidden_dim", "dropout", "constrain_bio", "use_char_cnn")}
    model = BiLSTMCRF(len(words), len(chars), labels, **model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    entity_types = sorted({tag[2:] for tag in labels if tag != "O"})
    history, best_f1, best_epoch, stale = [], -1.0, None, 0
    epochs = 1 if mode == "smoke" else (60 if mode == "overfit" else config["epochs"])
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, device, config["grad_clip"])
        model.eval()
        predictions = predict_rows(model, dev_loader, labels, device)
        result = metrics(predictions, entity_types)
        f1 = result["micro"]["f1"]
        record = {"epoch": epoch, "train_loss": loss, "val_precision": result["micro"]["precision"],
                  "val_recall": result["micro"]["recall"], "val_f1": f1}
        history.append(record)
        print(json.dumps(record), flush=True)
        if f1 > best_f1:
            best_f1, best_epoch, stale = f1, epoch, 0
            checkpoint = {"model_state": model.state_dict(), "words": words, "chars": chars,
                          "labels": labels, "model_config": model_config, "train_config": config,
                          "best_epoch": epoch, "validation_metrics": result}
            torch.save(checkpoint, output_dir / "best.pt")
            save_json(output_dir / "validation_metrics.json", result)
        else:
            stale += 1
        if mode == "overfit":
            if f1 >= 0.99:
                break
        elif stale >= config["patience"]:
            break
    summary = {"mode": mode, "device": device, "train_sentences": len(train_set),
               "val_sentences": len(dev_set), "best_epoch": best_epoch, "best_val_f1": best_f1,
               "elapsed_seconds": round(time.time() - started, 2), "config": config, "history": history}
    save_json(output_dir / "training_summary.json", summary)
    if mode == "overfit" and (history[-1]["train_loss"] >= history[0]["train_loss"] * 0.5 or best_f1 < 0.9):
        raise RuntimeError("Overfit check failed: loss/F1 did not improve enough")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).parents[1] / "configs/default.yaml"))
    parser.add_argument("--data-dir", default=str(Path(__file__).parents[2] / "data/PhoNER_COVID19/data/word"))
    parser.add_argument("--output-dir", default="checkpoints/default")
    parser.add_argument("--mode", choices=["smoke", "overfit", "train"], default="train")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for assignment in args.set:
        key, sep, value = assignment.partition("=")
        if not sep or key not in config:
            parser.error(f"Invalid setting: {assignment}")
        config[key] = yaml.safe_load(value)
    print(json.dumps({"mode": args.mode, "config": config}, ensure_ascii=False), flush=True)
    run(config, args.data_dir, args.output_dir, args.mode)


if __name__ == "__main__":
    main()
