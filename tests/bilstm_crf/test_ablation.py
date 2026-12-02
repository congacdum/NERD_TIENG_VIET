import torch
from torch.utils.data import DataLoader

from ner.models.bilstm_crf.ablation_analysis import oov_entity_metrics
from ner.models.bilstm_crf.dataset import NERDataset, build_vocabs, collate
from ner.models.bilstm_crf.evaluate import load_checkpoint, predict_rows
from ner.models.bilstm_crf.model import BiLSTMCRF
from ner.models.bilstm_crf.utils import metrics


def test_no_char_forward_backward_decode_and_invariance():
    torch.manual_seed(31)
    model = BiLSTMCRF(12, 12, ["B-X", "I-X", "O"], word_dim=8, char_dim=5,
                      char_filters=7, hidden_dim=6, dropout=0, use_char_cnn=False)
    assert not hasattr(model, "char_embedding")
    assert not hasattr(model, "char_cnn")
    assert model.lstm.input_size == 8
    assert not any("char" in name for name, _ in model.named_parameters())
    words = torch.tensor([[2, 3], [4, 0]])
    chars = torch.tensor([[[2, 3], [4, 0]], [[5, 0], [0, 0]]])
    lengths = torch.tensor([2, 1])
    mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)
    emissions = model.emissions(words, None, lengths)
    assert emissions.shape == (2, 2, 3)
    assert torch.equal(emissions, model.emissions(words, chars, lengths))
    assert torch.equal(emissions, model.emissions(words, torch.ones_like(chars), lengths))
    loss = model(words, None, lengths, torch.tensor([[0, 1], [2, 0]]), mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.word_embedding.weight.grad[2:].abs().sum() > 0
    assert model.lstm.weight_ih_l0.grad.abs().sum() > 0
    assert model.crf.transitions.grad.abs().sum() > 0
    paths = model.decode(words, None, lengths, mask)
    assert [len(path) for path in paths] == [2, 1]
    assert all(path[0] != 1 for path in paths)


def test_no_char_checkpoint_and_small_evaluation(tmp_path):
    rows = [(["Hà_Nội", "đẹp"], ["B-X", "O"]), (["Huế"], ["B-X"])]
    words, chars, label_to_id = build_vocabs(rows)
    labels = sorted(label_to_id)
    config = {"word_dim": 8, "char_dim": 5, "char_filters": 7, "hidden_dim": 6,
              "dropout": 0, "constrain_bio": True, "use_char_cnn": False}
    model = BiLSTMCRF(len(words), len(chars), labels, **config)
    checkpoint = tmp_path / "no_char.pt"
    torch.save({"model_state": model.state_dict(), "words": words, "chars": chars,
                "labels": labels, "model_config": config}, checkpoint)
    loaded, saved = load_checkpoint(checkpoint, "cpu")
    assert not hasattr(loaded, "char_embedding")
    assert loaded.lstm.input_size == config["word_dim"]
    ds = NERDataset(rows, saved["words"], saved["chars"], label_to_id)
    predictions = predict_rows(loaded, DataLoader(ds, batch_size=2, collate_fn=collate), labels, "cpu")
    assert [len(row["pred_labels"]) for row in predictions] == [2, 1]
    assert 0 <= metrics(predictions, ["X"])["micro"]["f1"] <= 1


def test_old_checkpoint_config_defaults_to_char(tmp_path):
    config = {"word_dim": 8, "char_dim": 5, "char_filters": 7, "hidden_dim": 6,
              "dropout": 0, "constrain_bio": True}
    model = BiLSTMCRF(5, 5, ["B-X", "I-X", "O"], **config)
    checkpoint = tmp_path / "old.pt"
    torch.save({"model_state": model.state_dict(), "words": {"<PAD>": 0, "<UNK>": 1, "a": 2, "b": 3, "c": 4},
                "chars": {"<PAD>": 0, "<UNK>": 1, "a": 2, "b": 3, "c": 4},
                "labels": ["B-X", "I-X", "O"], "model_config": config}, checkpoint)
    loaded, _ = load_checkpoint(checkpoint, "cpu")
    assert loaded.use_char_cnn
    assert loaded.lstm.input_size == 15


def test_oov_entity_metric_uses_training_word_vocab():
    rows = [
        {"tokens": ["known", "new"], "gold_labels": ["B-X", "I-X"], "pred_labels": ["B-X", "O"]},
        {"tokens": ["new"], "gold_labels": ["B-X"], "pred_labels": ["B-X"]},
    ]
    result = oov_entity_metrics(rows, {"known": 2}, ["X"])["micro"]
    assert result["gold"] == 2
    assert result["predicted"] == 1
    assert result["correct"] == 1
    assert result["f1"] == 2 / 3


def test_oov_entity_metric_counts_wrong_span_type_and_extra_prediction():
    rows = [
        {"tokens": ["new"], "gold_labels": ["B-X"], "pred_labels": ["B-X"]},
        {"tokens": ["known", "new"], "gold_labels": ["B-X", "I-X"],
         "pred_labels": ["O", "B-X"]},
        {"tokens": ["new"], "gold_labels": ["B-X"], "pred_labels": ["B-Y"]},
        {"tokens": ["new"], "gold_labels": ["O"], "pred_labels": ["B-X"]},
    ]
    result = oov_entity_metrics(rows, {"<PAD>": 0, "<UNK>": 1, "known": 2}, ["X", "Y"])
    assert result["micro"]["gold"] == 3
    assert result["micro"]["predicted"] == 4
    assert result["micro"]["correct"] == 1
    assert result["micro"]["precision"] == 1 / 4
    assert result["micro"]["recall"] == 1 / 3
    assert abs(result["micro"]["f1"] - 2 / 7) < 1e-12
    assert result["per_type"]["Y"]["predicted"] == 1
    assert result["per_type"]["Y"]["correct"] == 0
