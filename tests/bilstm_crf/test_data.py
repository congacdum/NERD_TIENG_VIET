import json

from ner.models.bilstm_crf.dataset import NERDataset, build_vocabs, collate, read_jsonl


def test_data_alignment_and_train_only_vocab(tmp_path):
    path = tmp_path / "mini.json"
    path.write_text(json.dumps({"words": ["Hà_Nội", "đẹp"], "tags": ["B-LOCATION", "O"]}, ensure_ascii=False) + "\n", encoding="utf-8")
    rows = read_jsonl(path)
    words, chars, labels = build_vocabs(rows)
    assert "Huế" not in words
    batch = collate([NERDataset(rows + [(["Huế"], ["O"])], words, chars, labels)[i] for i in range(2)])
    assert tuple(batch["word_ids"].shape) == (2, 2)
    assert tuple(batch["char_ids"].shape) == (2, 2, 6)
    assert batch["word_ids"][1, 0].item() == words["<UNK>"]
    assert batch["mask"].tolist() == [[True, True], [True, False]]
    assert batch["gold_labels"][0] == ["B-LOCATION", "O"]
