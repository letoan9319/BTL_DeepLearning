"""Seq2seq LSTM with Luong dot attention and shared decoding integration."""

from dataclasses import dataclass

import torch
from torch import nn

from scripts.decoding import BOS, EOS, PAD, UNK, decode_batch


@dataclass
class Config:
    embedding_dim: int = 256
    hidden_size: int = 256
    layers: int = 2
    dropout: float = 0.2
    limit: int = 128


def luong_attention(query, encoder_states, valid_source):
    """Compute Luong dot-product attention over valid (non-PAD) source positions."""
    scores = torch.bmm(encoder_states, query.unsqueeze(2)).squeeze(2)
    weights = scores.float().masked_fill(~valid_source, float("-inf")).softmax(dim=-1).to(encoder_states.dtype)
    context = torch.bmm(weights.unsqueeze(1), encoder_states).squeeze(1)
    return context, weights


class Seq2SeqLSTM(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, c):
        super().__init__()
        self.source = nn.Embedding(src_vocab, c.embedding_dim, padding_idx=PAD)
        self.target = nn.Embedding(tgt_vocab, c.embedding_dim, padding_idx=PAD)
        lstm_dropout = c.dropout if c.layers > 1 else 0.0
        self.encoder = nn.LSTM(c.embedding_dim, c.hidden_size, num_layers=c.layers,
                               batch_first=True, dropout=lstm_dropout)
        self.decoder = nn.LSTM(c.embedding_dim, c.hidden_size, num_layers=c.layers,
                               batch_first=True, dropout=lstm_dropout)
        self.combine = nn.Linear(c.hidden_size * 2, c.hidden_size)
        self.output = nn.Linear(c.hidden_size, tgt_vocab)
        self.dropout = nn.Dropout(c.dropout)

    def encode(self, source):
        valid = source.ne(PAD)
        lengths = valid.sum(dim=1).clamp(min=1).cpu()
        embedded = self.dropout(self.source(source))
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        packed_out, state = self.encoder(packed)
        memory, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=source.size(1))
        return memory, state, valid

    def decode(self, target, state, memory, valid):
        dec_out, _ = self.decoder(self.dropout(self.target(target)), state)
        scores = torch.bmm(dec_out, memory.transpose(1, 2))
        weights = scores.float().masked_fill(~valid[:, None, :], float("-inf")).softmax(dim=-1).to(memory.dtype)
        context = torch.bmm(weights, memory)
        attentional = torch.tanh(self.combine(torch.cat((context, dec_out), dim=-1)))
        logits = self.output(self.dropout(attentional))
        return logits, weights

    def decode_step(self, token, state, memory, valid):
        if token.ndim == 1:
            token = token.unsqueeze(1)
        out, next_state = self.decoder(self.dropout(self.target(token)), state)
        query = out[:, 0]
        context, weights = luong_attention(query, memory, valid)
        attentional = torch.tanh(self.combine(torch.cat((context, query), dim=-1)))
        logits = self.output(self.dropout(attentional))
        return logits, next_state, weights

    def forward(self, source, target):
        memory, state, valid = self.encode(source)
        return self.decode(target, state, memory, valid)


@torch.inference_mode()
def translate_batch(model, source, width=1, limit=128, alpha=1.0, force_beam=False):
    """Translate a batch of source token IDs using greedy (width=1) or beam search."""
    was_training = model.training
    model.eval()
    try:
        memory, (h, c), valid = model.encode(source)
        memory = memory.repeat_interleave(width, dim=0)
        valid = valid.repeat_interleave(width, dim=0)
        state = (h.repeat_interleave(width, dim=1), c.repeat_interleave(width, dim=1))

        def step_fn(tokens, _pos, cur_state):
            logits, next_state, _ = model.decode_step(tokens, cur_state, memory, valid)
            return logits, next_state

        def reorder_fn(cur_state, flat_parents):
            return (
                cur_state[0].index_select(1, flat_parents),
                cur_state[1].index_select(1, flat_parents),
            )

        return decode_batch(
            step_fn, reorder_fn, state, len(source), source.device,
            width=width, limit=limit, alpha=alpha, force_beam=force_beam,
        )
    finally:
        model.train(was_training)


def translate(model, source, width=1, limit=128, alpha=1.0):
    return translate_batch(model, source, width=width, limit=limit, alpha=alpha)[0]
