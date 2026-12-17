"""Reproduce the Precision@20 and the Recall@20 of Table 1 of

    Y.-M. Tamm, R. Damdinov, A. Vasilev. "Quality metrics in recommender systems: do we
    calculate metrics consistently?". RecSys 2021. https://doi.org/10.1145/3460231.3478848

from the recommendations and the test set published in the companion repository
https://github.com/Darel13712/compare_metrics: the top 20 of EASE on MovieLens-20m, with
their scores, and the held-out interactions, every one of which is relevant.

Precision and recall are the only metrics on which every library of Table 1 agrees
(Section 4): every row prints 0.058 and 0.096, and ``res.csv`` in the same repository
holds the unrounded values the libraries returned, checked here to the sixth decimal.
The recall of the paper divides by |Rel_u| (Section 4.1), here
``normalization="relevant"``; no library of the paper computes the truncated variant.
The paper averages "across all the users" (Section 4) without saying which; the
published values are reproduced by averaging over the users of the test set, which are
the users with a relevant item and the users recsyslearn averages over.
"""

from __future__ import annotations

import functools

import pandas as pd
import pytest
from paper_data import fetch

from recsyslearn.accuracy import precision, recall

pytestmark = pytest.mark.integration

REPOSITORY = "Darel13712/compare_metrics"
COMMIT = "88603f821216b845acb433606668d271010b518f"
K = 20

#: metric -> (value printed in Table 1, unrounded value of ``res.csv``, the same for
#: every library up to its own rounding).
PUBLISHED = {
    "precision": (0.058, 0.0575192096597146),
    "recall": (0.096, 0.09632131280310641),
}


@functools.cache
def tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The published recommendations (with their scores) and test pairs."""
    recommendations = pd.read_csv(fetch(REPOSITORY, COMMIT, "pred.csv")).rename(
        columns={"user_id": "user", "item_id": "item"}
    )
    test = pd.read_csv(fetch(REPOSITORY, COMMIT, "test.csv"), usecols=["user_id", "item_id"])
    return recommendations, test.rename(columns={"user_id": "user", "item_id": "item"})


def compute(metric: str, recommendations: pd.DataFrame, test: pd.DataFrame) -> float:
    if metric == "precision":
        return precision(recommendations, test, k=K)
    return recall(recommendations, test, k=K, normalization="relevant")


@pytest.mark.parametrize("metric", sorted(PUBLISHED))
def test_table_1_is_reproduced_from_the_scores(metric):
    recommendations, test = tables()
    printed, unrounded = PUBLISHED[metric]
    value = compute(metric, recommendations, test)
    assert round(value, 3) == printed
    assert value == pytest.approx(unrounded, abs=5e-7)


@pytest.mark.parametrize("metric", sorted(PUBLISHED))
def test_the_single_tie_does_not_change_the_value(metric):
    # The lists hold one tie, at positions 14 and 15, within the cutoff: ordering the
    # rows by score and reading their order as the ranking gives the same value.
    recommendations, test = tables()
    ordered = recommendations.sort_values(
        ["user", "score"], ascending=[True, False], kind="stable"
    ).drop(columns="score")
    scored = compute(metric, recommendations, test)
    ranked = compute(metric, ordered, test)
    assert ranked == pytest.approx(scored, rel=1e-12)
