"""Chấm lại bảng BLEU và bootstrap của báo cáo từ thư mục gốc của repo."""
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sacrebleu.metrics import BLEU

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from scripts.corpus import records
from scripts.download_data import download


def main():
    download()
    rows = list(records("test"))
    ids = [r["id"] for r in rows]
    refs = [[r["vi"] for r in rows]]
    metric = BLEU(tokenize="13a", lowercase=False, force=True)
    stats = {}
    with ZipFile(HERE / "bang-chung.zip") as archive:
        lstm = json.loads(archive.read("lstm-official/bleu_notebook05.json"))
        for tokenizer, scores in lstm["scores"].items():
            print(f"LSTM {tokenizer} (đầu ra notebook 05)", scores["greedy"], scores["beam4"])
        original = json.loads(archive.read("mbart-lora/bleu_test.json"))["results"]
        print("mBART gốc (log Colab)", *(round(original[d]["before"]["bleu"], 2)
                                       for d in ("greedy", "beam4")))
        for name in sorted(n for n in archive.namelist() if n.endswith(".jsonl")):
            output = [json.loads(line) for line in archive.read(name).splitlines()]
            if [r["id"] for r in output] != ids:
                raise ValueError(f"Sai ID hoặc thứ tự câu: {name}")
            hypotheses = [r["prediction"] for r in output]
            result = metric.corpus_score(hypotheses, refs)
            print(f"{name:40} {result.score:7.3f}")
            if name.endswith("/beam4.jsonl"):
                # Thống kê theo câu của SacreBLEU 2.5.1 để lấy lại mẫu theo cặp.
                stats[name.split("/")[0]] = np.array(metric._extract_corpus_statistics(hypotheses, refs))
    print(metric.get_signature())
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(2000):
        index = rng.integers(len(ids), size=len(ids))
        scores = [metric._compute_score_from_stats(stats[k][index].sum(axis=0).tolist()).score
                  for k in ("transformer-unigram", "transformer-bpe", "transformer-word")]
        differences.append((scores[0] - scores[1], scores[0] - scores[2]))
    print("Khoảng 95%: Unigram − BPE, Unigram − mức từ")
    print(np.quantile(differences, [0.025, 0.975], axis=0))


if __name__ == "__main__":
    main()
