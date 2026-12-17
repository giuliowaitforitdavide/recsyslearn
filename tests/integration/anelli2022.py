"""The data and the most-popular baseline of

    V. W. Anelli, A. Bellogín, T. Di Noia, D. Jannach, C. Pomo. "Top-N recommendation
    algorithms: a quest for the state-of-the-art". UMAP 2022.
    https://arxiv.org/abs/2203.01155

shared by the integration tests that reproduce its tables: the five train/test folds the
authors publish (https://github.com/sisinflab/Top-N-Recommendation-Algorithms-A-Quest-for-the-State-of-the-Art)
and the deterministic recommender MostPop, which recommends to every user the items with
the most training users among those the user has not interacted with. The order of
equally popular items is not documented by the paper; each test states the one it
assumes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from paper_data import fetch

REPOSITORY = "sisinflab/Top-N-Recommendation-Algorithms-A-Quest-for-the-State-of-the-Art"
COMMIT = "2e6645ed27fbfd7b84f02c50ab9dccc435b60b1a"
FOLDS = range(5)
LENGTH = 20


def read(dataset: str, fold: int, split: str) -> pd.DataFrame:
    """The ``split`` (``"train"`` or ``"test"``) of ``fold`` of ``dataset``."""
    path = fetch(REPOSITORY, COMMIT, f"data/{dataset}/splitting/{fold}/{split}.tsv")
    return pd.read_csv(path, sep="\t", header=None, names=["user", "item", "rating", "timestamp"])


def most_popular(
    train: pd.DataFrame, users: np.ndarray, descending_ties: bool, length: int = LENGTH
) -> pd.DataFrame:
    """Top-``length`` most popular unseen items of every user."""
    pairs = train.drop_duplicates(["user", "item"])
    popularity = pairs["item"].value_counts()
    ranking = (
        popularity.rename("popularity")
        .rename_axis("item")
        .reset_index()
        .sort_values(["popularity", "item"], ascending=[False, not descending_ties])["item"]
        .to_numpy()
    )
    seen = pairs.groupby("user")["item"].agg(set)
    rows = []
    for user in users:
        unseen = [item for item in ranking[: length + len(seen[user])] if item not in seen[user]]
        rows += [(user, item, rank) for rank, item in enumerate(unseen[:length], 1)]
    return pd.DataFrame(rows, columns=["user", "item", "rank"])
