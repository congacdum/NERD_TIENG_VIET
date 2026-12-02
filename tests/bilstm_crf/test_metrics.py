from ner.models.bilstm_crf.utils import entities, metrics
from seqeval.metrics import f1_score, precision_score, recall_score
from seqeval.scheme import IOB2


def test_strict_entity_f1():
    assert entities(["B-X", "I-X", "O", "B-Y"]) == [("X", 0, 2), ("Y", 3, 4)]
    rows = [{"gold_labels": ["B-X", "I-X", "O", "B-Y"],
             "pred_labels": ["B-X", "O", "O", "B-Y"]}]
    result = metrics(rows, ["X", "Y"])
    assert result["micro"]["correct"] == 1
    assert result["micro"]["f1"] == 0.5
    assert result["per_type"]["X"]["f1"] == 0
    assert result["per_type"]["Y"]["f1"] == 1


def test_metrics_match_seqeval_strict_iob2():
    gold = [["B-X", "I-X", "O", "B-Y"], ["O", "B-Y", "I-Y", "B-X"]]
    pred = [["B-X", "O", "O", "B-Y"], ["O", "B-Y", "I-Y", "O"]]
    rows = [{"gold_labels": a, "pred_labels": b} for a, b in zip(gold, pred)]
    result = metrics(rows, ["X", "Y"])["micro"]
    assert result["precision"] == precision_score(gold, pred, mode="strict", scheme=IOB2)
    assert result["recall"] == recall_score(gold, pred, mode="strict", scheme=IOB2)
    assert result["f1"] == f1_score(gold, pred, mode="strict", scheme=IOB2)
