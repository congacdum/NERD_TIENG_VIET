import itertools

import torch

from ner.models.bilstm_crf.crf import CRF
from ner.models.bilstm_crf.model import BiLSTMCRF


def test_crf_matches_bruteforce_and_padding():
    torch.manual_seed(3)
    crf = CRF(["B-X", "I-X", "O"], constrain_bio=False)
    emissions = torch.randn(2, 3, 3, requires_grad=True)
    tags = torch.tensor([[0, 1, 2], [2, 0, 0]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    partitions = crf.log_partition(emissions, mask)
    paths = crf.decode(emissions, mask)
    for i, length in enumerate([3, 2]):
        candidates = list(itertools.product(range(3), repeat=length))
        scores = []
        for path in candidates:
            score = crf.start_transitions[path[0]] + emissions[i, 0, path[0]]
            for t in range(1, length):
                score = score + crf.transitions[path[t - 1], path[t]] + emissions[i, t, path[t]]
            scores.append(score + crf.end_transitions[path[-1]])
        brute = torch.stack(scores)
        assert torch.allclose(partitions[i], torch.logsumexp(brute, dim=0), atol=1e-6)
        assert tuple(paths[i]) == candidates[brute.argmax().item()]
        gold_path = tuple(tags[i, :length].tolist())
        assert torch.allclose(crf.sequence_score(emissions, tags, mask)[i], brute[candidates.index(gold_path)], atol=1e-6)
    loss = crf(emissions, tags, mask)
    assert torch.isfinite(loss) and loss.item() >= 0
    loss.backward()
    assert emissions.grad[1, 2].abs().sum() == 0
    assert crf.transitions.grad.abs().sum() > 0


def test_bio_constraints():
    crf = CRF(["B-X", "I-X", "B-Y", "I-Y", "O"])
    assert not crf.allowed_start[1]
    assert not crf.allowed_transitions[4, 1]
    assert not crf.allowed_transitions[2, 1]
    assert crf.allowed_transitions[0, 1]
    assert crf.allowed_transitions[1, 1]
    paths = crf.decode(torch.tensor([[[0., 100., 0., 0., 0.], [0., 100., 0., 0., 0.]]]), torch.ones(1, 2, dtype=torch.bool))
    assert paths == [[0, 1]]


def test_bio_constraint_is_exact_for_large_emissions():
    crf = CRF(["B-X", "I-X", "O"])
    emissions = torch.tensor([[[0., 20000., 0.]]])
    mask = torch.ones(1, 1, dtype=torch.bool)
    assert crf.decode(emissions, mask)[0][0] != 1
    valid_scores = torch.stack([crf.start_transitions[j] + emissions[0, 0, j] + crf.end_transitions[j] for j in (0, 2)])
    assert torch.allclose(crf.log_partition(emissions, mask)[0], torch.logsumexp(valid_scores, dim=0))


def test_constrained_crf_matches_valid_paths_bruteforce():
    torch.manual_seed(23)
    crf = CRF(["B-X", "I-X", "B-Y", "I-Y", "O"])
    emissions = torch.randn(1, 3, 5)
    mask = torch.ones(1, 3, dtype=torch.bool)
    paths = [p for p in itertools.product(range(5), repeat=3)
             if crf.allowed_start[p[0]] and all(crf.allowed_transitions[a, b] for a, b in zip(p, p[1:]))]
    scores = []
    for path in paths:
        score = crf.start_transitions[path[0]] + emissions[0, 0, path[0]]
        for t in (1, 2):
            score = score + crf.transitions[path[t - 1], path[t]] + emissions[0, t, path[t]]
        scores.append(score + crf.end_transitions[path[-1]])
    brute = torch.stack(scores)
    assert torch.allclose(crf.log_partition(emissions, mask)[0], torch.logsumexp(brute, dim=0), atol=1e-6)
    assert tuple(crf.decode(emissions, mask)[0]) == paths[brute.argmax().item()]


def test_manual_gold_score_and_finite_difference_gradient():
    crf = CRF(["B-X", "I-X", "O"], constrain_bio=False).double()
    with torch.no_grad():
        crf.start_transitions.copy_(torch.tensor([0.1, 0.2, 0.3]))
        crf.end_transitions.copy_(torch.tensor([0.4, 0.5, 0.6]))
        crf.transitions.copy_(torch.tensor([[0.7, 0.8, 0.9], [1.0, 1.1, 1.2], [1.3, 1.4, 1.5]]))
    emissions = torch.tensor([[[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]]], dtype=torch.double, requires_grad=True)
    tags = torch.tensor([[0, 1]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    assert torch.allclose(crf.sequence_score(emissions, tags, mask), torch.tensor([0.1 + 0.2 + 0.8 + 0.6 + 0.5], dtype=torch.double))
    loss = crf(emissions, tags, mask)
    analytic = torch.autograd.grad(loss, emissions)[0][0, 0, 0]
    eps = 1e-5
    with torch.no_grad():
        plus, minus = emissions.detach().clone(), emissions.detach().clone()
        plus[0, 0, 0] += eps
        minus[0, 0, 0] -= eps
        numerical = (crf(plus, tags, mask) - crf(minus, tags, mask)) / (2 * eps)
    assert torch.allclose(analytic, numerical, atol=1e-7, rtol=1e-5)


def test_crf_padding_and_batch_consistency():
    torch.manual_seed(17)
    crf = CRF(["B-X", "I-X", "O"])
    short = torch.randn(1, 2, 3)
    long = torch.randn(1, 4, 3)
    padded = torch.cat((short, torch.full((1, 2, 3), 50000.)), dim=1)
    batch = torch.cat((padded, long), dim=0)
    masks = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    short_mask = torch.ones(1, 2, dtype=torch.bool)
    short_tags = torch.tensor([[0, 1]])
    batch_tags = torch.tensor([[0, 1, 2, 2], [2, 0, 1, 2]])
    assert torch.allclose(crf.log_partition(batch, masks)[0], crf.log_partition(short, short_mask)[0])
    assert torch.allclose(crf.sequence_score(batch, batch_tags, masks)[0], crf.sequence_score(short, short_tags, short_mask)[0])
    assert crf.decode(batch, masks)[0] == crf.decode(short, short_mask)[0]
    assert torch.allclose(crf(batch, batch_tags, masks) * 2, crf(short, short_tags, short_mask) + crf(long, batch_tags[1:], masks[1:]))


def test_model_shapes_gradients_and_padding_invariance():
    torch.manual_seed(4)
    model = BiLSTMCRF(12, 12, ["B-X", "I-X", "O"], word_dim=8, char_dim=5, char_filters=7, hidden_dim=6, dropout=0)
    words = torch.tensor([[2, 3], [4, 0]])
    chars = torch.tensor([[[2, 3, 0, 0], [4, 0, 0, 0]], [[5, 6, 7, 0], [0, 0, 0, 0]]])
    lengths = torch.tensor([2, 1])
    mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)
    emissions = model.emissions(words, chars, lengths)
    assert emissions.shape == (2, 2, 3)
    wider = torch.nn.functional.pad(chars, (0, 4))
    assert torch.allclose(emissions[mask], model.emissions(words, wider, lengths)[mask], atol=1e-6)
    loss = model(words, chars, lengths, torch.tensor([[0, 1], [2, 0]]), mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.word_embedding.weight.grad[2:].abs().sum() > 0
    assert model.char_embedding.weight.grad[2:].abs().sum() > 0
    assert model.char_cnn.weight.grad.abs().sum() > 0
    assert model.lstm.weight_ih_l0.grad.abs().sum() > 0
    assert model.lstm.weight_ih_l0_reverse.grad.abs().sum() > 0
    assert model.crf.transitions.grad.abs().sum() > 0
    assert len(model.decode(words, chars, lengths, mask)[1]) == 1


def test_model_single_vs_mixed_batch_eval():
    torch.manual_seed(19)
    model = BiLSTMCRF(12, 12, ["B-X", "I-X", "O"], word_dim=8, char_dim=5, char_filters=7, hidden_dim=6, dropout=0.5).eval()
    single_words = torch.tensor([[2, 3]])
    single_chars = torch.tensor([[[2, 3], [4, 0]]])
    mixed_words = torch.tensor([[2, 3, 0, 0], [4, 5, 6, 7]])
    mixed_chars = torch.tensor([[[2, 3, 0], [4, 0, 0], [0, 0, 0], [0, 0, 0]],
                                [[2, 3, 4], [5, 0, 0], [6, 0, 0], [7, 0, 0]]])
    single_emissions = model.emissions(single_words, single_chars, torch.tensor([2]))
    mixed_emissions = model.emissions(mixed_words, mixed_chars, torch.tensor([2, 4]))
    assert torch.allclose(single_emissions[0], mixed_emissions[0, :2], atol=1e-6)
    assert model.decode(single_words, single_chars, torch.tensor([2]), torch.ones(1, 2, dtype=torch.bool))[0] == model.decode(mixed_words, mixed_chars, torch.tensor([2, 4]), torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool))[0]
