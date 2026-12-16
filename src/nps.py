"""Load the NPS Chat corpus as a table of posts with their dialogue-act labels.

Each XML file in the corpus is one chat session from an age-specific room
(teens, 20s, 30s, 40s, adults). Posts labelled ``System`` (JOIN, PART, NICK...)
are dropped because they are trivially identifiable server messages, not
dialogue acts written by people.
"""
from __future__ import annotations

import re

import pandas as pd

USER_RE = re.compile(r"\b\d{2}-\d{2}-[a-z0-9]+User\d+\b", re.IGNORECASE)


def ensure_corpus() -> None:
    import nltk

    try:
        nltk.data.find("corpora/nps_chat")
    except LookupError:
        nltk.download("nps_chat", quiet=True)


def normalise(text: str) -> str:
    """Replace anonymised user names (e.g. 10-19-20sUser7) with one token."""
    return USER_RE.sub("<user>", text).strip()


def load_posts(keep_system: bool = False) -> pd.DataFrame:
    ensure_corpus()
    from nltk.corpus import nps_chat

    rows = []
    for fileid in nps_chat.fileids():
        session = fileid.replace(".xml", "")
        room = session.split("-")[2].split("_")[0]  # teens / 20s / 30s / 40s / adults
        prev_text = ""
        for i, post in enumerate(nps_chat.xml_posts(fileid)):
            label = post.get("class")
            text = normalise(post.text or "")
            if label != "System":
                rows.append(
                    {
                        "session": session,
                        "room": room,
                        "position": i,
                        "text": text,
                        "prev_text": prev_text,
                        "label": label,
                    }
                )
                prev_text = text
            elif keep_system:
                rows.append({"session": session, "room": room, "position": i,
                             "text": text, "prev_text": prev_text, "label": label})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = load_posts()
    print(df.shape)
    print(df.label.value_counts())
    print(df.groupby("room").size())
