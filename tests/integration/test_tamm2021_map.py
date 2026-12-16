"""Reproduce the MAP@20 of Table 1 of

    Y.-M. Tamm, R. Damdinov, A. Vasilev. "Quality metrics in recommender systems: do we
    calculate metrics consistently?". RecSys 2021. https://doi.org/10.1145/3460231.3478848

from the recommendations and the test set published in the companion repository
https://github.com/Darel13712/compare_metrics: the top 20 of EASE on MovieLens-20m, with
their scores, and the held-out interactions, every one of which is relevant.

Table 1 prints three values of MAP@20 for the same lists, one per normalisation of the
sum of the precisions at the hits (Section 4.4): 0.032 dividing by |Rel_u| (the
original definition, here ``normalization="relevant"``), 0.039 dividing by
min(k, |Rel_u|) (here ``"truncated"``) and 0.023 dividing by k, which recsyslearn does
not offer. ``res.csv`` in the same repository holds the unrounded values the libraries
returned; they are checked to the sixth decimal.
"""

from __future__ import annotations

import functools

import pandas as pd
import pytest
from paper_data import fetch

from recsyslearn.accuracy import map as mean_average_precision

pytestmark = pytest.mark.integration

REPOSITORY = "Darel13712/compare_metrics"
COMMIT = "88603f821216b845acb433606668d271010b518f"
K = 20

#: normalization -> (value printed in Table 1, unrounded value of ``res.csv``).
PUBLISHED = {
    # Beta_recsys, MS_Recommenders and RS_metrics.
    "relevant": (0.032, 0.031690245847362415),
    # RecBole and RecSys2019_DL_Eval.
    "truncated": (0.039, 0.03927176078866248),
}


@functools.cache
def tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The published recommendations (with their scores) and test pairs."""
    recommendations = pd.read_csv(fetch(REPOSITORY, COMMIT, "pred.csv")).rename(
        columns={"user_id": "user", "item_id": "item"}
    )
    test = pd.read_csv(fetch(REPOSITORY, COMMIT, "test.csv"), usecols=["user_id", "item_id"])
    return recommendations, test.rename(columns={"user_id": "user", "item_id": "item"})


@pytest.mark.parametrize("normalization", sorted(PUBLISHED))
def test_table_1_is_reproduced_from_the_scores(normalization):
    recommendations, test = tables()
    printed, unrounded = PUBLISHED[normalization]
    value = mean_average_precision(recommendations, test, k=K, normalization=normalization)
    assert round(value, 3) == printed
    assert value == pytest.approx(unrounded, abs=5e-7)


@pytest.mark.parametrize("normalization", sorted(PUBLISHED))
def test_the_single_tie_does_not_change_the_value(normalization):
    # The lists hold one tie, between two items that are not relevant: ordering the
    # rows by score and reading their order as the ranking gives the same value.
    recommendations, test = tables()
    ordered = recommendations.sort_values(
        ["user", "score"], ascending=[True, False], kind="stable"
    ).drop(columns="score")
    scored = mean_average_precision(recommendations, test, k=K, normalization=normalization)
    ranked = mean_average_precision(ordered, test, k=K, normalization=normalization)
    assert ranked == pytest.approx(scored, rel=1e-12)
