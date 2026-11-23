"""Linear-chain CRF. transitions[previous, next]; BIO constraints are optional."""
import torch
from torch import nn


class CRF(nn.Module):
    def __init__(self, labels, constrain_bio=True):
        super().__init__()
        self.labels = list(labels)
        n = len(labels)
        self.transitions = nn.Parameter(torch.empty(n, n))
        self.start_transitions = nn.Parameter(torch.empty(n))
        self.end_transitions = nn.Parameter(torch.empty(n))
        for param in (self.transitions, self.start_transitions, self.end_transitions):
            nn.init.uniform_(param, -0.1, 0.1)
        allowed_start = torch.ones(n, dtype=torch.bool)
        allowed_transitions = torch.ones(n, n, dtype=torch.bool)
        if constrain_bio:
            for j, tag in enumerate(labels):
                if tag.startswith("I-"):
                    allowed_start[j] = False
                    for i, previous in enumerate(labels):
                        allowed_transitions[i, j] = previous in ("B-" + tag[2:], "I-" + tag[2:])
        self.register_buffer("allowed_start", allowed_start)
        self.register_buffer("allowed_transitions", allowed_transitions)

    def _scores(self):
        penalty = float("-inf")
        return (self.transitions.masked_fill(~self.allowed_transitions, penalty),
                self.start_transitions.masked_fill(~self.allowed_start, penalty))

    @staticmethod
    def _check(emissions, mask):
        if emissions.ndim != 3 or mask.shape != emissions.shape[:2] or not mask[:, 0].all():
            raise ValueError("Expected nonempty [batch, length, labels] with mask [batch, length]")
        if not torch.equal(mask, mask.cumprod(dim=1).bool()):
            raise ValueError("Mask must be contiguous from position zero")

    def sequence_score(self, emissions, tags, mask):
        self._check(emissions, mask)
        transitions, start = self._scores()
        batch = emissions.shape[0]
        score = start[tags[:, 0]] + emissions[torch.arange(batch, device=tags.device), 0, tags[:, 0]]
        for t in range(1, emissions.shape[1]):
            step = transitions[tags[:, t - 1], tags[:, t]] + emissions[torch.arange(batch, device=tags.device), t, tags[:, t]]
            score = score + torch.where(mask[:, t], step, 0.0)
        last = mask.long().sum(dim=1) - 1
        return score + self.end_transitions[tags.gather(1, last[:, None]).squeeze(1)]

    def log_partition(self, emissions, mask):
        self._check(emissions, mask)
        transitions, start = self._scores()
        alpha = start + emissions[:, 0]
        for t in range(1, emissions.shape[1]):
            candidate = torch.logsumexp(alpha[:, :, None] + transitions[None, :, :] + emissions[:, t, None, :], dim=1)
            alpha = torch.where(mask[:, t, None], candidate, alpha)
        return torch.logsumexp(alpha + self.end_transitions, dim=1)

    def forward(self, emissions, tags, mask):
        return (self.log_partition(emissions, mask) - self.sequence_score(emissions, tags, mask)).mean()

    @torch.no_grad()
    def decode(self, emissions, mask):
        self._check(emissions, mask)
        transitions, start = self._scores()
        score = start + emissions[:, 0]
        history = []
        for t in range(1, emissions.shape[1]):
            candidate = score[:, :, None] + transitions[None, :, :]
            best_score, previous = candidate.max(dim=1)
            best_score = best_score + emissions[:, t]
            score = torch.where(mask[:, t, None], best_score, score)
            history.append(previous)
        score = score + self.end_transitions
        last_tags = score.argmax(dim=1).tolist()
        lengths = mask.sum(dim=1).tolist()
        paths = []
        for i, length in enumerate(lengths):
            path = [last_tags[i]]
            for t in range(length - 2, -1, -1):
                path.append(history[t][i, path[-1]].item())
            paths.append(path[::-1])
        return paths
