"""Predict BIO tags for presegmented Vietnamese words."""
import argparse
import codecs
import json
import sys

import torch

from .dataset import NERDataset, collate
from .evaluate import load_checkpoint
from .utils import entities


def _stdout_is_utf8():
    encoding = getattr(sys.stdout, "encoding", None)
    if not encoding:
        return False
    try:
        return codecs.lookup(encoding).name == "utf-8"
    except LookupError:
        return False


def predict_tokens(model, saved, tokens, device="cpu"):
    """Predict BIO labels and strict IOB2 entity spans for presegmented words."""
    if isinstance(tokens, (str, bytes)) or not tokens:
        raise ValueError("tokens must be a non-empty sequence of words")
    token_list = list(tokens)
    batch = collate([NERDataset([(token_list, ["O"] * len(token_list))], saved["words"], saved["chars"],
                                {label: i for i, label in enumerate(saved["labels"])})[0]])
    with torch.no_grad():
        path = model.decode(*(batch[key].to(device) for key in ("word_ids", "char_ids", "lengths", "mask")))[0]
    pred_labels = [saved["labels"][i] for i in path]
    extracted = [
        {"type": kind, "start": start, "end": end, "text": " ".join(token_list[start:end])}
        for kind, start, end in entities(pred_labels)
    ]
    return {"tokens": token_list, "pred_labels": pred_labels, "entities": extracted}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True, help="Whitespace-separated words; use underscores within segmented words")
    parser.add_argument("--device", default=None, help="Device to run inference on (e.g., cpu or cuda)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON with tokens, pred_labels, and extracted entities")
    args = parser.parse_args()
    tokens = args.text.split()
    if not tokens:
        parser.error("--text must contain at least one token")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, saved = load_checkpoint(args.checkpoint, device)
    result = predict_tokens(model, saved, tokens, device=device)
    if args.as_json:
        print(json.dumps(result, ensure_ascii=not _stdout_is_utf8(), indent=2))
        return
    for token, tag in zip(result["tokens"], result["pred_labels"]):
        print(f"{token}\t{tag}")


if __name__ == "__main__":
    main()
