"""Reproduce the precision and the recall of the most-popular baseline in Tables 4 and 6
of Anelli et al. (2022), from the five train/test folds the authors publish for
MovieLens 1M and Epinions (see :mod:`anelli2022`).

The published folds are unary, so every test pair is relevant: the ratings of MovieLens 1M
above 3 become positive signals, and Epinions holds trust statements that are already
unary (Section 2.1). The users evaluated are those with at least one test item,
and the paper prints the mean over the five folds (Section 2.3) of the mean over the
users (columns "Pre" and "Rec"). The order of equally popular items is not documented; ascending
identifier is assumed, as in the reproduction of the coverage of the same paper, and
the last test shows that the opposite order gives the same printed values.

One assumption is not about the data. In the @10 block of Table 6 (Epinions) the
columns "Pre" and "Rec" appear swapped: the precision computed here is the value printed
under "Rec" and the recall the value printed under "Pre". The table itself supports
this. With the printed values, UserKNN's precision halves from 10 to 20 (0.157 to
0.076), so it gains no hit, while its recall more than doubles (0.102 to 0.219), which
needs new hits. With the two columns swapped the precision goes from 0.102 to 0.076 and
the recall from 0.157 to 0.219: both say that the hits grow by about 1.4 to 1.5 times.
Every row of the @10 block but Random behaves the same way: the printed precisions say
that the hits grow by 0.9 to 1.4 times, the printed recalls by 2.0 to 2.3 times, and with
the columns swapped both say 1.4 to 1.7 times. Random is left out: its values (0.001 and
0.002) are at the limit of the rounding and support neither reading. The MovieLens 1M
table and the @20 block of Table 6 need no such assumption.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from anelli2022 import FOLDS, most_popular, read

from recsyslearn.accuracy import precision, recall

pytestmark = pytest.mark.integration

#: (dataset, k) -> (printed precision, printed recall), the columns "Pre" and "Rec".
PRINTED = {
    ("movielens_1m", 10): (0.137, 0.084),  # Table 4
    ("movielens_1m", 20): (0.114, 0.137),
    ("epinions", 10): (0.036, 0.029),  # Table 6, columns swapped (see the module)
    ("epinions", 20): (0.025, 0.061),
}

#: Where the columns of the printed table are swapped.
SWAPPED = {("epinions", 10)}


@functools.cache
def accuracy(dataset: str, k: int, descending_ties: bool) -> tuple[float, float]:
    """Precision and recall at ``k``, averaged over the folds."""
    values = []
    for fold in FOLDS:
        train, test = read(dataset, fold, "train"), read(dataset, fold, "test")
        users = np.intersect1d(train["user"].unique(), test["user"].unique())
        recommendations = most_popular(train, users, descending_ties)
        truth = test[["user", "item"]].drop_duplicates()
        values.append((precision(recommendations, truth, k=k), recall(recommendations, truth, k=k)))
    return tuple(float(value) for value in np.mean(values, axis=0))


def printed_values(dataset: str, k: int) -> tuple[float, float]:
    """(precision, recall) as printed, with the swap undone where it applies."""
    pre, rec = PRINTED[dataset, k]
    return (rec, pre) if (dataset, k) in SWAPPED else (pre, rec)


@pytest.mark.parametrize(("dataset", "k"), sorted(set(PRINTED) - SWAPPED))
def test_precision_and_recall_of_most_popular(dataset, k):
    computed = accuracy(dataset, k, descending_ties=False)
    assert tuple(round(value, 3) for value in computed) == PRINTED[dataset, k]


def test_epinions_at_10_matches_with_the_columns_swapped():
    computed = accuracy("epinions", 10, descending_ties=False)
    assert tuple(round(value, 3) for value in computed) == printed_values("epinions", 10)
    assert tuple(round(value, 3) for value in computed) != PRINTED["epinions", 10]


@pytest.mark.parametrize(("dataset", "k"), sorted(PRINTED))
def test_result_does_not_depend_on_the_order_of_ties(dataset, k):
    computed = accuracy(dataset, k, descending_ties=True)
    assert tuple(round(value, 3) for value in computed) == printed_values(dataset, k)
