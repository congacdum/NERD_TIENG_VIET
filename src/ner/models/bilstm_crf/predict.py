"""Predict BIO tags for presegmented Vietnamese words."""
import argparse
import sys

import torch

from .dataset import NERDataset, collate
from .evaluate import load_checkpoint


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True, help="Whitespace-separated words; use underscores within segmented words")
    args = parser.parse_args()
    tokens = args.text.split()
    if not tokens:
        parser.error("--text must contain at least one token")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, saved = load_checkpoint(args.checkpoint, device)
    batch = collate([NERDataset([(tokens, ["O"] * len(tokens))], saved["words"], saved["chars"],
                                {label: i for i, label in enumerate(saved["labels"])})[0]])
    with torch.no_grad():
        path = model.decode(*(batch[key].to(device) for key in ("word_ids", "char_ids", "lengths", "mask")))[0]
    for token, tag in zip(tokens, (saved["labels"][i] for i in path)):
        print(f"{token}\t{tag}")


if __name__ == "__main__":
    main()
