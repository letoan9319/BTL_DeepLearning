"""From the repository root: python -m scripts.train_lstm --kind bpe"""

import argparse
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from scripts.corpus import ROOT, clean_train_records, records
from scripts.download_data import download
from scripts.lstm_attention import BOS, Config, EOS, PAD, Seq2SeqLSTM, UNK, translate_batch
from scripts.tv3_data import Tokenizer, collate, encode_rows, words


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def build_scheduler(optimizer, total_steps, warmup_steps, min_lr_ratio=0.02):
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, (step - warmup_steps) / decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _prepare_word_data(folder, train_rows, limit):
    tok_dir = folder / "tokenizers"
    tok_dir.mkdir(parents=True, exist_ok=True)
    paths = [tok_dir / f"{lang}-word.json" for lang in ("en", "vi")]
    if all(p.exists() for p in paths):
        toks = [Tokenizer(tok_dir, lang, "word") for lang in ("en", "vi")]
        train, train_clip = encode_rows(train_rows, toks, limit)
        return toks, train, train_clip

    en_tokens_list, vi_tokens_list = [], []
    total = len(train_rows)
    for idx, row in enumerate(train_rows, 1):
        en_tokens_list.append(words(row["en"], "en"))
        vi_tokens_list.append(words(row["vi"], "vi"))
        if total >= 25000 and idx % 25000 == 0:
            print(f"Word tokenization: {idx:,}/{total:,} pairs...", flush=True)

    for lang, token_lists in (("en", en_tokens_list), ("vi", vi_tokens_list)):
        path = tok_dir / f"{lang}-word.json"
        if not path.exists():
            freq = Counter(w for toks in token_lists for w in toks)
            vocab = ["<pad>", "<unk>", "<s>", "</s>"]
            for special in vocab:
                freq.pop(special, None)
            vocab.extend(w for w, _ in freq.most_common(7996))
            path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf8")

    toks = [Tokenizer(tok_dir, lang, "word") for lang in ("en", "vi")]
    pairs, clipped = [], [0, 0]
    for en_toks, vi_toks in zip(en_tokens_list, vi_tokens_list, strict=True):
        pair = []
        for i, (tok, wlist) in enumerate(zip(toks, (en_toks, vi_toks), strict=True)):
            ids = [tok.lookup.get(w, UNK) for w in wlist]
            clipped[i] += len(ids) + 2 > limit
            pair.append(torch.tensor([BOS, *ids[:limit - 2], EOS]))
        pairs.append(pair)
    return toks, pairs, clipped


def batches(pairs, size, shuffle, seed):
    """Shuffle examples, then bucket by length locally to reduce padding."""
    indices = list(range(len(pairs)))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(indices)
    groups = []
    for start in range(0, len(indices), size * 32):
        bucket = sorted(indices[start:start + size * 32],
                        key=lambda i: max(map(len, pairs[i])))
        groups.extend(bucket[j:j + size] for j in range(0, len(bucket), size))
    if shuffle:
        rng.shuffle(groups)
    for group in groups:
        yield collate([pairs[i] for i in group])


def epoch(model, pairs, device, batch, seed, optimizer=None, scheduler=None, label_smoothing=0.0, log_every=0):
    model.train(optimizer is not None)
    total, tokens = 0.0, 0
    smoothing = label_smoothing if model.training else 0.0
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for idx, (src, tgt) in enumerate(batches(pairs, batch, model.training, seed), 1):
        src, tgt = src.to(device), tgt.to(device)
        labels = tgt[:, 1:].reshape(-1)
        count = labels.ne(PAD).sum().item()
        with torch.set_grad_enabled(model.training), torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=bf16):
            logits, _ = model(src, tgt[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), labels, ignore_index=PAD, label_smoothing=smoothing)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        total += loss.item() * count
        tokens += count
        if model.training and log_every > 0 and idx % log_every == 0:
            print(f"batch {idx}/{math.ceil(len(pairs) / batch)} loss {total / tokens:.4f}", flush=True)
    return total / tokens


def load_best(folder, device):
    state = torch.load(folder / "best.pt", map_location=device, weights_only=True)
    c = Config(**state["config"])
    toks = [Tokenizer(folder / "tokenizers", lang, state["kind"]) for lang in ("en", "vi")]
    model = Seq2SeqLSTM(*(len(tok.vocab) for tok in toks), c).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), toks, c


def fit(kind, folder, device, epochs=30, batch=64, patience=5, lr=1e-3, warmup_ratio=0.05,
        label_smoothing=0.1, min_delta=1e-4, dedup=True, log_every=0):
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    if (folder / "best.pt").exists():
        raise FileExistsError(f"Existing checkpoint in {folder}. Use --export-only or another --output.")
    download()
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer_package = "underthesea" if kind == "word" else "sentencepiece"
    libraries = {pkg: version(pkg) for pkg in (tokenizer_package, "sacrebleu")}
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    c = Config()
    train_rows = list(clean_train_records()) if dedup else list(records("train"))
    if kind == "word":
        toks, train, train_clip = _prepare_word_data(folder, train_rows, c.limit)
    else:
        toks = [Tokenizer(folder / "tokenizers", lang, kind, train_rows) for lang in ("en", "vi")]
        train, train_clip = encode_rows(train_rows, toks, c.limit)
    valid, valid_clip = encode_rows(records("validation"), toks, c.limit)
    model = Seq2SeqLSTM(*(len(t.vocab) for t in toks), c).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=device.type == "cuda")
    steps_per_epoch = math.ceil(len(train) / batch)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    scheduler = build_scheduler(optimizer, total_steps, warmup_steps)
    details = dict(
        config=asdict(c), kind=kind, seed=42, epochs=epochs, batch=batch, patience=patience,
        lr=lr, weight_decay=0.01, warmup_ratio=warmup_ratio, warmup_steps=warmup_steps,
        total_steps=total_steps, scheduler="linear_warmup_cosine", label_smoothing=label_smoothing,
        min_delta=min_delta, dedup=dedup, deduplicated_train=dedup, optimizer="AdamW",
        parameters=sum(p.numel() for p in model.parameters()),
        train=len(train), validation=len(valid),
        clipped_en_vi={"train": train_clip, "validation": valid_clip},
        vocab_en_vi=[len(tok.vocab) for tok in toks],
        libraries=libraries,
        pytorch=str(torch.__version__),
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    )
    save_json(folder / "config.json", details)
    best, history = math.inf, []
    best_epoch = 0
    with SummaryWriter(str(folder / "tensorboard")) as writer:
        for n in range(1, epochs + 1):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            loss = epoch(model, train, device, batch, 42 + n, optimizer, scheduler,
                         label_smoothing=label_smoothing, log_every=log_every)
            val = epoch(model, valid, device, batch, 42)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not math.isfinite(val):
                raise FloatingPointError(f"Non-finite validation loss at epoch {n}: {val}")
            current_lr = optimizer.param_groups[0]["lr"]
            history.append(dict(epoch=n, train_loss=loss, validation_loss=val, lr=current_lr, seconds=elapsed))
            print(f"[{kind}] epoch {n:02d}/{epochs} | train {loss:.4f} | val {val:.4f} | lr {current_lr:.2e} | {elapsed:.1f}s",
                  flush=True)
            for name in ("train_loss", "validation_loss", "lr"):
                writer.add_scalar(name, history[-1][name], n)
            if val < best - min_delta:
                best = val
                best_epoch = n
                torch.save(dict(config=asdict(c), kind=kind, epoch=n, model=model.state_dict()),
                           folder / "best.tmp")
                os.replace(folder / "best.tmp", folder / "best.pt")
            save_json(folder / "history.json", history)
            if n - best_epoch >= patience:
                print(f"Early stopping at epoch {n}. Best epoch: {best_epoch} (loss {best:.4f}).", flush=True)
                break
    save_json(folder / "training_summary.json", dict(
        epochs_run=n, best_epoch=best_epoch, best_validation_loss=best,
        stop_reason="patience" if n - best_epoch >= patience else "epoch_limit"))


def attention_example(model, toks, src, ids, row, folder, decoder):
    from matplotlib import pyplot as plt

    prefix = src.new_tensor([[BOS, *ids[:-1]]])
    with torch.inference_mode():
        _, attn = model(src, prefix)
    weights = attn[0].cpu()
    source = [toks[0].vocab[i] for i in src[0].tolist()]
    target = [toks[1].vocab[i] for i in ids]
    stem = folder / f"attention-{row['id']}-{decoder}"
    save_json(
        stem.with_suffix(".json"),
        dict(**row, prediction=toks[1].decode(ids), model="lstm",
             source_tokens=source, target_tokens=target, weights=weights.tolist()),
    )
    fig, ax = plt.subplots(figsize=(max(6, len(source) * 0.32), max(3, len(target) * 0.28)))
    ax.imshow(weights, aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(source)), labels=source, rotation=90)
    ax.set_yticks(range(len(target)), labels=target)
    ax.set(title=f"{row['id']} | lstm | {decoder}", xlabel="English", ylabel="Vietnamese")
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".png"))
    plt.close(fig)


def export(folder, device, kind, predictions):
    from sacrebleu.metrics import BLEU

    download()
    torch.set_float32_matmul_precision("high")
    model, toks, c = load_best(folder, device)
    for split in ("validation", "test"):
        rows = list(records(split))
        sources = [torch.tensor([BOS, *toks[0].encode(row["en"])[:c.limit - 2], EOS]) for row in rows]
        destination = predictions / split
        destination.mkdir(parents=True, exist_ok=True)
        for decoder, width in (("greedy", 1), ("beam4", 4)):
            outputs, capped = [], 0
            examples = []
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            batch = 32
            for offset in range(0, len(sources), batch):
                src = torch.nn.utils.rnn.pad_sequence(sources[offset:offset + batch], batch_first=True)
                decoded = translate_batch(model, src.to(device), width, c.limit)
                outputs.extend(toks[1].decode(ids) for ids in decoded)
                capped += sum(ids[-1] != EOS for ids in decoded)
                if split == "validation":
                    examples.extend((i, ids) for i, ids in enumerate(decoded, offset)
                                    if rows[i]["id"] in ("tst2012-1", "tst2012-2", "tst2012-7"))
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            stem = f"lstm-{kind}-{decoder}-seed42"
            path = destination / (stem + ".jsonl")
            with path.with_suffix(".tmp").open("w", encoding="utf8") as stream:
                for row, pred in zip(rows, outputs, strict=True):
                    print(json.dumps(dict(id=row["id"], prediction=pred), ensure_ascii=False), file=stream)
            os.replace(path.with_suffix(".tmp"), path)
            metric = BLEU(tokenize="13a", lowercase=False, force=True)
            bleu = metric.corpus_score(outputs, [[r["vi"] for r in rows]]).score
            save_json(
                folder / f"{split}-{decoder}.json",
                dict(bleu=bleu, signature=str(metric.get_signature()),
                     checkpoint="best.pt", count=len(rows), capped=capped,
                     capped_fraction=capped / len(rows),
                     sentences_per_second=len(rows) / elapsed, inference_batch=batch),
            )
            print(f"{kind} {split} {decoder}: {len(rows)} rows, BLEU {bleu:.2f}", flush=True)
            if split == "validation":
                with SummaryWriter(str(folder / "tensorboard")) as writer:
                    writer.add_scalar(f"validation_bleu/{decoder}", bleu)
            for i, ids in examples:
                attention_example(model, toks, sources[i][None].to(device), ids, rows[i], folder, decoder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("word", "bpe", "unigram"), required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = args.output / "lstm" / args.kind
    if not args.export_only:
        fit(
            args.kind,
            run,
            device,
            args.epochs,
            args.batch,
            patience=args.patience,
            lr=args.lr,
            warmup_ratio=args.warmup_ratio,
            label_smoothing=args.label_smoothing,
            dedup=not args.no_dedup,
        )
    if not args.train_only:
        export(run, device, args.kind, args.output / "predictions")
