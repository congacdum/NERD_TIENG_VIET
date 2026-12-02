"""Trainable word and character features, BiLSTM emissions and CRF."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .crf import CRF


class BiLSTMCRF(nn.Module):
    def __init__(self, n_words, n_chars, labels, word_dim=100, char_dim=32, char_filters=64,
                 hidden_dim=128, dropout=0.3, constrain_bio=True, use_char_cnn=True):
        super().__init__()
        self.use_char_cnn = use_char_cnn
        self.word_embedding = nn.Embedding(n_words, word_dim, padding_idx=0)
        if use_char_cnn:
            self.char_embedding = nn.Embedding(n_chars, char_dim, padding_idx=0)
            self.char_cnn = nn.Conv1d(char_dim, char_filters, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(word_dim + (char_filters if use_char_cnn else 0), hidden_dim, batch_first=True, bidirectional=True)
        self.projection = nn.Linear(hidden_dim * 2, len(labels))
        self.crf = CRF(labels, constrain_bio)

    def emissions(self, word_ids, char_ids, lengths):
        batch, steps = word_ids.shape
        features = self.word_embedding(word_ids)
        if self.use_char_cnn:
            _, _, width = char_ids.shape
            chars = char_ids.reshape(batch * steps, width)
            char_lengths = chars.ne(0).sum(dim=1)
            embedded = self.char_embedding(chars).transpose(1, 2)
            convoluted = torch.relu(self.char_cnn(embedded))
            valid = torch.arange(width, device=chars.device)[None, :] < char_lengths[:, None]
            convoluted = convoluted.masked_fill(~valid[:, None, :], torch.finfo(convoluted.dtype).min)
            char_features = convoluted.max(dim=-1).values
            char_features = torch.where(char_lengths[:, None] > 0, char_features, 0.0)
            features = torch.cat((features, char_features.reshape(batch, steps, -1)), dim=-1)
        features = self.dropout(features)
        packed = pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.lstm(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=steps)
        return self.projection(self.dropout(encoded))

    def forward(self, word_ids, char_ids, lengths, labels, mask):
        return self.crf(self.emissions(word_ids, char_ids, lengths), labels, mask)

    def decode(self, word_ids, char_ids, lengths, mask):
        return self.crf.decode(self.emissions(word_ids, char_ids, lengths), mask)
