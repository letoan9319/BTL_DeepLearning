"""Shared aligned records with stable IDs across all notebooks (Python 3.10+)."""

import html
from pathlib import Path
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"train": "train", "validation": "tst2012", "test": "tst2013"}


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", html.unescape(text)).split())


def records(split):
    base = ROOT / "data" / "raw" / "iwslt15"
    stem = SPLITS[split]
    with (base / f"{stem}.en").open(encoding="utf8") as en, (base / f"{stem}.vi").open(encoding="utf8") as vi:
        for row, (source, target) in enumerate(zip(en, vi, strict=True), 1):
            source, target = normalize(source), normalize(target)
            if split == "train" and (not source or not target):
                continue
            yield {"id": f"{stem}-{row}", "en": source, "vi": target}


def clean_train_records(ids_path=None):
    """Yield deduplicated train pairs excluding any English sentence present in validation/test."""
    blocked_en = {r["en"] for r in records("validation")} | {r["en"] for r in records("test")}
    seen_pairs = set()
    kept = []
    for r in records("train"):
        pair = (r["en"], r["vi"])
        if pair in seen_pairs or r["en"] in blocked_en:
            continue
        seen_pairs.add(pair)
        kept.append(r)
    path = Path(ids_path) if ids_path is not None else ROOT / "artifacts" / "train_ids.txt"
    if path.is_file():
        expected_ids = [line.strip() for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
        actual_ids = [r["id"] for r in kept]
        if actual_ids != expected_ids:
            raise ValueError(f"Train ID mismatch with {path}: expected {len(expected_ids)}, got {len(actual_ids)}")
    yield from kept
