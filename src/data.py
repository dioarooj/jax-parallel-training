"""Byte-level encoding of the NPS Chat dialogue-act corpus.

Bytes need no tokenizer or vocabulary file, so the whole pipeline is
self-contained. Three chat sessions (one teens, one 20s, one adults room)
are held out as the test set, so test posts come from unseen conversations.
"""
from __future__ import annotations

import numpy as np

from src.nps import load_posts

TEST_SESSIONS = {"11-09-teens_706posts", "11-09-20s_706posts", "11-09-adults_706posts"}
PAD = 0
MAX_LEN = 64


def encode(texts: list[str], max_len: int = MAX_LEN) -> np.ndarray:
    out = np.full((len(texts), max_len), PAD, dtype=np.int32)
    for i, t in enumerate(texts):
        b = list(t.encode("utf-8"))[:max_len]
        out[i, : len(b)] = np.asarray(b, dtype=np.int32) + 1  # 0 is padding
    return out


def load(max_len: int = MAX_LEN):
    df = load_posts()
    labels = sorted(df.label.unique())
    y = df.label.map({l: i for i, l in enumerate(labels)}).to_numpy(np.int32)
    x = encode(df.text.tolist(), max_len)
    test = df.session.isin(TEST_SESSIONS).to_numpy()
    return (x[~test], y[~test]), (x[test], y[test]), labels
