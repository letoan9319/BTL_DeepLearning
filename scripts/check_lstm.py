"""Fast acceptance check for Seq2seq LSTM + Luong attention and shared decoder parity."""

from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from scripts.corpus import records
from scripts.decoding import BOS, EOS, PAD, decode_batch
from scripts.lstm_attention import Config, Seq2SeqLSTM, luong_attention, translate, translate_batch
from scripts.transformer import Config as TransformerConfig
from scripts.transformer import Transformer
from scripts.transformer import translate_batch as transformer_translate_batch
from scripts.tv3_data import Tokenizer, collate, encode_rows


def _check_shared_decoder_with_transformer(src, tgt, toks):
    tc = TransformerConfig(width=32, heads=4, layers=2, ff=64, limit=32, dropout=0.0)
    tmodel = Transformer(*(len(t.vocab) for t in toks), tc).eval()
    with torch.inference_mode():
        memory, mask = tmodel.encode(src)
        for width in (1, 4):
            expected = transformer_translate_batch(tmodel, src, width=width, limit=tc.limit)
            exp_mem = memory.repeat_interleave(width, 0)
            exp_mask = mask.repeat_interleave(width, 0)
            cross_keys = [layer.cross.project_memory(exp_mem) for layer in tmodel.decoder]
            cache = [None] * len(tmodel.decoder)

            def step_fn(tokens, pos, cur_cache):
                return tmodel.decode_step(tokens, pos, cur_cache, cross_keys, exp_mask)

            def reorder_fn(cur_cache, flat_parents):
                return [(k.index_select(0, flat_parents), v.index_select(0, flat_parents))
                        for k, v in cur_cache]

            actual = decode_batch(step_fn, reorder_fn, cache, len(src), src.device,
                                  width=width, limit=tc.limit)
            assert actual == expected, f"Decoder parity mismatch for Transformer at width={width}"


def check():
    torch.manual_seed(42)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        return _run_checks()
    finally:
        torch.set_num_threads(previous_threads)


def _run_checks():

    states = torch.randn(2, 4, 64)
    valid = torch.tensor([[True, True, True, False], [True] * 4])
    context, weights = luong_attention(torch.zeros(2, 64), states, valid)
    assert context.shape == (2, 64)
    assert weights[0, -1] == 0 and torch.allclose(weights.sum(1), torch.ones(2))

    rows = list(islice(records("train"), 4))
    c = Config(embedding_dim=64, hidden_size=64, layers=2, dropout=0.0, limit=32)
    with TemporaryDirectory() as tmp:
        toks = [Tokenizer(tmp, lang, "bpe", rows) for lang in ("en", "vi")]
        pairs, _ = encode_rows(rows, toks, c.limit)
        src, tgt = collate(pairs)

        model = Seq2SeqLSTM(*(len(t.vocab) for t in toks), c)
        before, attn = model(src, tgt[:, :-1])
        assert attn.shape == (len(src), tgt.size(1) - 1, src.size(1))
        assert (attn.masked_select(src.eq(PAD)[:, None, :]) == 0).all()
        torch.testing.assert_close(attn.sum(-1), torch.ones_like(attn[..., 0]))

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for step in range(100):
            logits, _ = model(src, tgt[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), tgt[:, 1:].reshape(-1), ignore_index=PAD)
            if step == 0:
                initial = loss.item()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        assert loss.item() < initial * 0.2

        model.eval()
        path = Path(tmp) / "mini_lstm.pt"
        torch.save(model.state_dict(), path)
        restored = Seq2SeqLSTM(*(len(t.vocab) for t in toks), c).eval()
        restored.load_state_dict(torch.load(path, weights_only=True))

        orig_logits, orig_attn = model(src, tgt[:, :-1])
        rest_logits, rest_attn = restored(src, tgt[:, :-1])
        torch.testing.assert_close(orig_logits, rest_logits)
        torch.testing.assert_close(orig_attn, rest_attn)

        with torch.inference_mode():
            memory, state, valid_mask = restored.encode(src)
            full_logits, full_attn = restored(src, tgt[:, :-1])
            for j in range(min(5, tgt.size(1) - 1)):
                step_logits, state, step_weights = restored.decode_step(
                    tgt[:, j:j + 1], state, memory, valid_mask
                )
                torch.testing.assert_close(step_logits, full_logits[:, j], rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(step_weights, full_attn[:, j], rtol=1e-4, atol=1e-5)

        for width in (1, 4):
            ids = translate(restored, src[:1], width, c.limit)
            assert ids == translate(model, src[:1], width, c.limit)
            assert 0 < len(ids) <= c.limit
            assert translate_batch(restored, src, width, c.limit) == [
                translate(restored, row[None], width, c.limit) for row in src
            ]

        prefix = [BOS]
        with torch.inference_mode():
            for _ in range(c.limit):
                logits = restored(src[:1], torch.tensor([prefix]))[0][0, -1]
                logits[[PAD, BOS]] = -torch.inf
                prefix.append(logits.argmax().item())
                if prefix[-1] == EOS:
                    break
        assert translate(restored, src[:1], 1, c.limit) == prefix[1:]

        greedy_no_norm = translate_batch(restored, src, width=1, limit=c.limit, alpha=0.0, force_beam=False)
        beam1_no_norm = translate_batch(restored, src, width=1, limit=c.limit, alpha=0.0, force_beam=True)
        assert greedy_no_norm == beam1_no_norm

        _check_shared_decoder_with_transformer(src, tgt, toks)
        return {
            "initial_loss": initial,
            "final_loss": loss.item(),
            "steps": 100,
            "decoder_parity_with_transformer": True,
        }


if __name__ == "__main__":
    print(check())
