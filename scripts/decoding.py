"""Shared greedy and beam-search decoding interface for sequence-to-sequence models."""

import torch

PAD, UNK, BOS, EOS = range(4)


@torch.inference_mode()
def decode_batch(step_fn, reorder_fn, state, batch_size, device, width=1, limit=128, alpha=1.0, force_beam=False):
    """Run batched greedy or beam decoding using model-provided step and state-reorder callbacks."""
    if width < 1:
        raise ValueError(f"Beam width must be >= 1, got {width}")
    use_beam = width > 1 or force_beam
    active = torch.full((batch_size, width, 1), BOS, dtype=torch.long, device=device)
    scores = torch.full((batch_size, width), -torch.inf, dtype=torch.float32, device=device)
    scores[:, 0] = 0.0
    best_score = torch.full((batch_size,), -torch.inf, dtype=torch.float32, device=device)
    best = torch.full((batch_size, limit), PAD, dtype=torch.long, device=device)
    done = torch.zeros(batch_size, dtype=torch.bool, device=device)
    rows = torch.arange(batch_size, device=device)

    step = 0
    for step in range(1, limit + 1):
        logits, state = step_fn(active[:, :, -1].reshape(-1, 1), step - 1, state)
        probs = logits.float().log_softmax(-1).reshape(batch_size, width, -1)
        probs[:, :, [PAD, BOS]] = -torch.inf

        if not use_beam:
            tokens = probs.argmax(-1)
            best[:, step - 1] = torch.where(done, PAD, tokens[:, 0])
            done |= tokens[:, 0].eq(EOS)
            active = torch.cat((active, tokens.unsqueeze(-1)), -1)
        else:
            candidates = probs + scores.unsqueeze(-1)
            values, indices = candidates.flatten(1).topk(2 * width, dim=1)
            parents, tokens = indices // probs.size(-1), indices % probs.size(-1)

            ends = values[:, :width].masked_fill(tokens[:, :width] != EOS, -torch.inf)
            end_score, end_rank = ends.max(1)
            end_score = end_score / (step ** alpha)
            improved = (end_score > best_score) & ~done
            completed = active[rows, parents[rows, end_rank], 1:]
            best[improved] = PAD
            best[improved, :step - 1] = completed[improved]
            best[improved, step - 1] = EOS
            best_score = torch.maximum(best_score, end_score)

            scores, keep = values.masked_fill(tokens == EOS, -torch.inf).topk(width, dim=1)
            kept_parents = parents.gather(1, keep)
            flat_parents = (rows[:, None] * width + kept_parents).flatten()
            state = reorder_fn(state, flat_parents)
            prefix = active[rows[:, None], kept_parents]
            active = torch.cat((prefix, tokens.gather(1, keep).unsqueeze(-1)), -1)
            done |= best_score >= scores[:, 0] / (limit ** alpha)

        if done.all():
            break

    if use_beam and step > 0:
        fallback = ~best_score.isfinite()
        best[fallback, :step] = active[fallback, 0, 1:]
    return [[i for i in row if i != PAD] for row in best.tolist()]
