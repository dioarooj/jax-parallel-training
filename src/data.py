"""GoEmotions (Demszky et al., 2020) mapped to Ekman's six basic emotions plus neutral.

58k Reddit comments annotated with 27 emotions. Following the dataset authors'
Ekman mapping, every label is collapsed to one of anger, disgust, fear, joy,
sadness, surprise or neutral, and comments whose labels fall into more than one
of these groups are dropped, leaving a single-label 7-class task. The official
train/dev/test splits are kept.

Text is encoded as UTF-8 bytes, so there is no tokenizer or vocabulary file.
"""
from __future__ import annotations

import csv
import json
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
CACHE = Path("data")
LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
PAD = 0
MAX_LEN = 128


def _fetch(name: str) -> Path:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / name
    if not path.exists():
        urllib.request.urlretrieve(BASE + name, path)
    return path


def _ekman_lookup() -> dict[int, str]:
    emotions = _fetch("emotions.txt").read_text().split()
    groups = json.loads(_fetch("ekman_mapping.json").read_text())
    fine_to_ekman = {fine: ek for ek, fines in groups.items() for fine in fines}
    fine_to_ekman["neutral"] = "neutral"
    return {i: fine_to_ekman[e] for i, e in enumerate(emotions)}


def load_split(split: str) -> tuple[list[str], np.ndarray]:
    lookup = _ekman_lookup()
    texts, labels = [], []
    with open(_fetch(f"{split}.tsv"), newline="", encoding="utf-8") as f:
        for text, ids, _ in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            ekman = {lookup[int(i)] for i in ids.split(",")}
            if len(ekman) == 1:
                texts.append(text)
                labels.append(LABELS.index(ekman.pop()))
    return texts, np.asarray(labels, np.int32)


def encode(texts: list[str], max_len: int = MAX_LEN) -> np.ndarray:
    out = np.full((len(texts), max_len), PAD, dtype=np.int32)
    for i, t in enumerate(texts):
        b = list(t.encode("utf-8"))[:max_len]
        out[i, : len(b)] = np.asarray(b, dtype=np.int32) + 1  # 0 is padding
    return out


def load(max_len: int = MAX_LEN):
    (xtr, ytr), (xte, yte) = load_split("train"), load_split("test")
    return (encode(xtr, max_len), ytr), (encode(xte, max_len), yte), LABELS


if __name__ == "__main__":
    for s in ("train", "dev", "test"):
        _, y = load_split(s)
        print(s, len(y), dict(zip(LABELS, np.bincount(y, minlength=7).tolist())))
