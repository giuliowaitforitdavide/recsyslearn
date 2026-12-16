"""nDCG@k against the formulas of Järvelin & Kekäläinen (2002), Burges et al. (2005)
and Krichene & Rendle (2020, Eq. 8); MAP@k against those of McSherry & Najork (2008,
Section 2.4) and Tamm et al. (2021, Section 4.4); P@k and R@k against McSherry &
Najork (2008, Sections 2.1 and 2.2), Tamm et al. (2021, Section 4.1) and Liang et al.
(2018, Section 4.2)."""

from __future__ import annotations

import math

import pandas as pd
import pytest
from conftest import frame
from reference import average_precision as reference_average_precision
from reference import lists_from_rows
from reference import ndcg as reference_ndcg
from reference import precision as reference_precision
from reference import recall as reference_recall

from recsyslearn.accuracy import map as mean_average_precision
from recsyslearn.accuracy import ndcg, precision, recall
from recsyslearn.errors import InvalidInputError, MissingColumnsError


def recommend(user, items):
    return [(user, item, rank) for rank, item in enumerate(items, 1)]


RECOMMENDATIONS = frame(recommend("u", "abcde"), ["user", "item", "rank"])


class TestBinaryRelevance:
    """rec = [a, b, c, d, e], Rel = {b, e, z}: hits at positions 2 and 5."""

    truth = frame([("u", "b"), ("u", "e"), ("u", "z")], ["user", "item"])
    dcg = 1 / math.log2(3) + 1 / math.log2(6)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)

    def test_ideal_uses_min_k_relevant_positions(self):
        assert ndcg(RECOMMENDATIONS, self.truth, k=5) == pytest.approx(self.dcg / self.idcg)
        assert ndcg(RECOMMENDATIONS, self.truth, k=5) == pytest.approx(0.477624, abs=1e-6)

    def test_ideal_is_truncated_at_k(self):
        expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
        assert ndcg(RECOMMENDATIONS, self.truth, k=2) == pytest.approx(expected)
        assert ndcg(RECOMMENDATIONS, self.truth, k=2) == pytest.approx(0.386853, abs=1e-6)

    def test_k_beyond_the_list_adds_nothing(self):
        assert ndcg(RECOMMENDATIONS, self.truth, k=10) == pytest.approx(0.477624, abs=1e-6)
        assert ndcg(RECOMMENDATIONS, self.truth) == pytest.approx(0.477624, abs=1e-6)

    def test_gain_is_irrelevant(self):
        linear = ndcg(RECOMMENDATIONS, self.truth, k=5, gain="linear")
        exponential = ndcg(RECOMMENDATIONS, self.truth, k=5, gain="exponential")
        assert linear == pytest.approx(exponential)

    def test_short_list_is_not_padded(self):
        recommendations = frame(recommend("u", "qb"), ["user", "item", "rank"])
        truth = frame([("u", "b"), ("u", "e")], ["user", "item"])
        # One hit at position 2, two relevant items: DCG = 1 / log2(3), IDCG = 1 + 1 / log2(3).
        second = 1 / math.log2(3)
        assert ndcg(recommendations, truth, k=5) == pytest.approx(second / (1 + second))

    @pytest.mark.parametrize("k", [None, 5])
    def test_ideal_ranking_holds_every_relevant_item(self, k):
        # Three relevant items against a list of one: the ideal DCG is built from all of
        # them, not from as many as the list is long.
        recommendations = frame([("u", "a")], ["user", "item"])
        truth = frame([("u", "a"), ("u", "b"), ("u", "c")], ["user", "item"])
        ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
        assert ndcg(recommendations, truth, k=k) == pytest.approx(1 / ideal)


class TestGradedRelevance:
    """Ground truth {a: 3, b: 2, c: 1, x: 3, y: 2}: the ideal gains are [3, 3, 2, 2, 1]."""

    truth = frame(
        [("u", "a", 3), ("u", "b", 2), ("u", "c", 1), ("u", "x", 3), ("u", "y", 2)],
        ["user", "item", "rating"],
    )

    @pytest.mark.parametrize(
        ("k", "gain", "rounded"),
        [
            (3, "linear", 0.808082),
            (3, "exponential", 0.727193),
            (5, "linear", 0.666834),
            (5, "exponential", 0.643545),
        ],
    )
    def test_matches_the_formula(self, k, gain, rounded):
        def discounted(relevances):
            gains = [r if gain == "linear" else 2**r - 1 for r in relevances[:k]]
            return sum(g / math.log2(position + 1) for position, g in enumerate(gains, 1))

        # The list [a, b, c, d, e] has relevances [3, 2, 1, 0, 0]; the ideal one [3, 3, 2, 2, 1].
        expected = discounted([3, 2, 1, 0, 0]) / discounted([3, 3, 2, 2, 1])
        score = ndcg(RECOMMENDATIONS, self.truth, k=k, gain=gain)
        assert score == pytest.approx(expected)
        assert score == pytest.approx(rounded, abs=1e-6)

    def test_linear_gain_by_hand(self):
        dcg = 3 + 2 / math.log2(3) + 1 / math.log2(4)
        idcg = 3 + 3 / math.log2(3) + 2 / math.log2(4)
        assert ndcg(RECOMMENDATIONS, self.truth, k=3) == pytest.approx(dcg / idcg)

    def test_exponential_gain_by_hand(self):
        dcg = 7 + 3 / math.log2(3) + 1 / math.log2(4)
        idcg = 7 + 7 / math.log2(3) + 3 / math.log2(4)
        assert ndcg(RECOMMENDATIONS, self.truth, k=3, gain="exponential") == pytest.approx(
            dcg / idcg
        )

    @pytest.mark.parametrize("gain", ["linear", "exponential"])
    def test_a_relevance_of_zero_is_not_relevant(self, gain):
        # a has relevance 0 and b relevance 1: only b, at position 2, has a gain, and the
        # ideal ranking holds b alone, so nDCG = (1 / log2(3)) / 1.
        recommendations = frame(recommend("u", "ab"), ["user", "item", "rank"])
        truth = frame([("u", "a", 0.0), ("u", "b", 1.0)], ["user", "item", "rating"])
        assert ndcg(recommendations, truth, gain=gain) == pytest.approx(1 / math.log2(3))

    def test_perfect_ranking_scores_one(self):
        recommendations = frame(recommend("u", "axbyc"), ["user", "item", "rank"])
        assert ndcg(recommendations, self.truth, gain="exponential") == pytest.approx(1.0)


class TestInputHandling:
    truth = frame([("u", "b"), ("u", "e"), ("u", "z")], ["user", "item"])

    def test_rows_are_ordered_by_rank(self):
        shuffled = RECOMMENDATIONS.sample(frac=1, random_state=3)
        assert ndcg(shuffled, self.truth, k=5) == pytest.approx(0.477624, abs=1e-6)

    def test_row_order_is_the_ranking_without_a_rank_column(self):
        implicit = RECOMMENDATIONS[["user", "item"]]
        assert ndcg(implicit, self.truth, k=5) == pytest.approx(0.477624, abs=1e-6)
        assert ndcg(implicit.iloc[::-1], self.truth, k=5) != pytest.approx(0.477624, abs=1e-6)

    def test_identifiers_can_be_integers(self):
        recommendations = frame([(1, 10, 1), (1, 11, 2)], ["user", "item", "rank"])
        truth = frame([(1, 11)], ["user", "item"])
        assert ndcg(recommendations, truth) == pytest.approx(1 / math.log2(3))

    def test_extra_columns_are_ignored(self):
        recommendations = RECOMMENDATIONS.assign(score=0.5)
        assert ndcg(recommendations, self.truth.assign(timestamp=1), k=5) == pytest.approx(
            0.477624, abs=1e-6
        )

    def test_inputs_are_not_modified(self):
        recommendations, truth = RECOMMENDATIONS.copy(), self.truth.copy()
        ndcg(recommendations, truth, k=5)
        pd.testing.assert_frame_equal(recommendations, RECOMMENDATIONS)
        pd.testing.assert_frame_equal(truth, self.truth)


class TestAveraging:
    recommendations = frame(
        recommend("hit", "ab") + recommend("miss", "ab") + recommend("unjudged", "ab"),
        ["user", "item", "rank"],
    )
    truth = frame([("hit", "b"), ("miss", "c"), ("no-list", "a")], ["user", "item"])

    def test_per_user_scores(self):
        scores = ndcg(self.recommendations, self.truth, k=2, per_user=True)
        assert isinstance(scores, pd.Series)
        assert scores.index.name == "user"
        assert scores.name == "ndcg"
        assert scores.to_dict() == pytest.approx(
            {"hit": 1 / math.log2(3), "miss": 0.0, "no-list": 0.0}
        )

    def test_users_without_relevant_items_are_excluded(self):
        scores = ndcg(self.recommendations, self.truth, k=2, per_user=True)
        assert "unjudged" not in scores.index

    def test_users_with_relevant_items_but_no_list_score_zero(self):
        # "no-list": DCG is an empty sum, IDCG = 1, so nDCG = 0 / 1.
        scores = ndcg(self.recommendations, self.truth, k=2, per_user=True)
        assert scores["no-list"] == 0.0

    def test_mean_is_over_the_evaluated_users(self):
        expected = (1 / math.log2(3)) / 3
        assert ndcg(self.recommendations, self.truth, k=2) == pytest.approx(expected)


class TestErrors:
    truth = frame([("u", "b")], ["user", "item"])

    def test_missing_columns(self):
        with pytest.raises(MissingColumnsError, match="item"):
            ndcg(RECOMMENDATIONS[["user", "rank"]], self.truth)
        with pytest.raises(MissingColumnsError, match="user"):
            ndcg(RECOMMENDATIONS, self.truth[["item"]])

    def test_not_a_dataframe(self):
        with pytest.raises(TypeError, match="DataFrame"):
            ndcg([("u", "a", 1)], self.truth)

    @pytest.mark.parametrize("k", [0, -1, 1.5, "10", True])
    def test_invalid_k(self, k):
        with pytest.raises(InvalidInputError, match="k must be a positive integer"):
            ndcg(RECOMMENDATIONS, self.truth, k=k)

    def test_invalid_gain(self):
        with pytest.raises(InvalidInputError, match="gain"):
            ndcg(RECOMMENDATIONS, self.truth, gain="quadratic")

    def test_duplicate_recommendation(self):
        duplicated = frame([("u", "a", 1), ("u", "a", 2)], ["user", "item", "rank"])
        with pytest.raises(InvalidInputError, match="more than once"):
            ndcg(duplicated, self.truth)

    def test_duplicate_ground_truth(self):
        with pytest.raises(InvalidInputError, match="more than once"):
            ndcg(RECOMMENDATIONS, pd.concat([self.truth, self.truth]))

    def test_negative_relevance(self):
        with pytest.raises(InvalidInputError, match="non-negative"):
            ndcg(RECOMMENDATIONS, self.truth.assign(rating=-1.0))

    def test_an_infinite_relevance_is_refused(self):
        with pytest.raises(InvalidInputError, match="finite"):
            ndcg(RECOMMENDATIONS, self.truth.assign(rating=math.inf))

    def test_missing_identifier(self):
        with pytest.raises(InvalidInputError, match="missing"):
            ndcg(RECOMMENDATIONS, frame([("u", None)], ["user", "item"]))

    def test_no_relevant_item_at_all(self):
        with pytest.raises(InvalidInputError, match="contains no relevant item"):
            ndcg(RECOMMENDATIONS, self.truth.assign(rating=0.0))


@pytest.mark.parametrize("k", [1, 5, 10, 50, None])
@pytest.mark.parametrize("gain", ["linear", "exponential"])
def test_agrees_with_the_reference_implementation(random_data, k, gain):
    recommendations, truth = random_data["recommendations"], random_data["ground_truth"]
    lists = lists_from_rows(recommendations.itertuples(index=False))
    relevance = {}
    for user, item, grade in truth.itertuples(index=False):
        relevance.setdefault(user, {})[item] = grade
    expected = reference_ndcg(lists, relevance, k, exponential=gain == "exponential")
    assert ndcg(recommendations, truth, k=k, gain=gain) == pytest.approx(expected, rel=1e-12)


class TestReviewRegressions:
    """Inputs that used to give a wrong value or an undocumented exception."""

    recommendations = frame([("u", "a", 1), ("v", "a", 1)], ["user", "item", "rank"])

    def test_relevance_too_large_for_the_exponential_gain(self):
        # 2 ** 1024 is not a finite float: the perfectly ranked user "u" used to be dropped.
        truth = frame([("u", "a", 1024.0), ("v", "b", 1.0)], ["user", "item", "rating"])
        with pytest.raises(InvalidInputError, match="exponential"):
            ndcg(self.recommendations, truth, gain="exponential")
        scores = ndcg(self.recommendations, truth, gain="linear", per_user=True)
        assert scores.to_dict() == {"u": 1.0, "v": 0.0}
        truth = truth.assign(rating=[1023.0, 1.0])
        scores = ndcg(self.recommendations, truth, gain="exponential", per_user=True)
        assert scores.to_dict() == {"u": 1.0, "v": 0.0}

    def test_two_items_of_a_user_cannot_share_a_rank(self):
        tied = frame([("u", "a", 1), ("u", "b", 1)], ["user", "item", "rank"])
        truth = frame([("u", "a")], ["user", "item"])
        for table in (tied, tied.iloc[::-1]):
            with pytest.raises(InvalidInputError, match="same rank"):
                ndcg(table, truth)

    def test_identifiers_of_different_types_are_an_error_not_a_zero(self):
        recommendations = frame([(1, 10, 1), (1, 20, 2)], ["user", "item", "rank"])
        truth = frame([(1, 20)], ["user", "item"])
        assert ndcg(recommendations, truth) == pytest.approx(1 / math.log2(3))
        with pytest.raises(InvalidInputError, match=r"integer.*string|string.*integer"):
            ndcg(recommendations, truth.astype(str))

    def test_a_user_without_hits_scores_positive_zero(self):
        # "w" has a relevant item but no recommendation: its DCG is an empty sum.
        truth = frame([("w", "a")], ["user", "item"])
        score = ndcg(self.recommendations, truth, per_user=True)["w"]
        assert score == 0.0
        assert not math.copysign(1.0, score) < 0

    def test_any_cutoff_beyond_the_lists_is_the_whole_list(self):
        truth = frame([("u", "a")], ["user", "item"])
        assert ndcg(self.recommendations, truth, k=2**70) == ndcg(self.recommendations, truth)

    def test_user_without_hits_scores_positive_zero(self):
        import numpy as np

        truth = frame([("u", "z")], ["user", "item"])
        scores = ndcg(self.recommendations, truth, per_user=True)
        assert scores["u"] == 0.0
        assert not np.signbit(scores["u"])

    @pytest.mark.parametrize(("gain", "relevance"), [("exponential", 1023.0), ("linear", 1e308)])
    def test_gains_too_large_to_add(self, gain, relevance):
        # Every gain is finite, but three of them overflow when added: user "u", whose
        # ranking is perfect, used to be dropped as if nothing were relevant for them.
        recommendations = frame(
            [("u", "a", 1), ("u", "b", 2), ("u", "c", 3), ("v", "a", 1)], ["user", "item", "rank"]
        )
        truth = frame(
            [("u", "a", relevance), ("u", "b", relevance), ("u", "c", relevance), ("v", "z", 1.0)],
            ["user", "item", "rating"],
        )
        with pytest.raises(InvalidInputError, match="too large to be added"):
            ndcg(recommendations, truth, gain=gain)

    def test_integer_ranks_too_large_to_tell_apart(self):
        # 2**53 and 2**53 + 1 are the same float: say so, instead of reporting a tie.
        recommendations = frame(
            [("u", "a", 2**53), ("u", "b", 2**53 + 1)], ["user", "item", "rank"]
        )
        with pytest.raises(InvalidInputError, match=r"rank.*2\^53"):
            ndcg(recommendations, frame([("u", "a")], ["user", "item"]))


class TestScores:
    """Lists ordered by a ``score`` column: the largest score is the best item."""

    truth = frame([("u", "c")], ["user", "item"])

    def test_scores_order_the_list(self):
        scored = frame(
            [("u", "a", 0.2), ("u", "b", 0.9), ("u", "c", 0.5)], ["user", "item", "score"]
        )
        # c is second: DCG = 1 / log2(3), and the ideal DCG is 1.
        assert ndcg(scored, self.truth) == pytest.approx(1 / math.log2(3))
        ranked = frame([("u", "b", 1), ("u", "c", 2), ("u", "a", 3)], ["user", "item", "rank"])
        assert ndcg(scored, self.truth) == ndcg(ranked, self.truth)

    def test_only_the_order_of_the_scores_matters(self):
        scored = frame(
            [("u", "a", 0.2), ("u", "b", 0.9), ("u", "c", 0.5)], ["user", "item", "score"]
        )
        rescaled = scored.assign(score=[-30, 40, 0])
        assert ndcg(rescaled, self.truth) == ndcg(scored, self.truth)

    def test_tied_scores_give_the_expected_value(self):
        # McSherry & Najork (2008): b and c are tied, so c is second or third with the
        # same probability, and the DCG is the mean of the two cases.
        scored = frame(
            [("u", "a", 2.0), ("u", "b", 1.0), ("u", "c", 1.0)], ["user", "item", "score"]
        )
        expected = (1 / math.log2(3) + 1 / math.log2(4)) / 2
        assert ndcg(scored, self.truth) == pytest.approx(expected)
        # Cutoff 2: c is within it in one order out of two.
        assert ndcg(scored, self.truth, k=2) == pytest.approx((1 / math.log2(3)) / 2)
        # Cutoff 1: the tie starts after it.
        assert ndcg(scored, self.truth, k=1) == 0.0

    def test_all_candidates_tied(self):
        # One relevant item among 31 tied candidates, cutoff 10: the expected nDCG is
        # the mean discount of the 31 positions, counting zero after the tenth.
        scored = frame([("u", item, 0.0) for item in range(31)], ["user", "item", "score"])
        truth = frame([("u", 7)], ["user", "item"])
        expected = sum(1 / math.log2(position + 1) for position in range(1, 11)) / 31
        assert ndcg(scored, truth, k=10) == pytest.approx(expected)

    @pytest.mark.parametrize("length", [3, 7, 20, 150])
    def test_a_perfect_list_with_ties_does_not_exceed_one(self, length):
        # Every order of the tie is ideal. The achieved DCG adds the mean discount of
        # the tie and the ideal one the discounts one by one, which round differently.
        rows = [("u", item, 1.0) for item in range(length)]
        scored = frame(rows, ["user", "item", "score"])
        truth = frame([("u", item, 3.0) for item in range(length)], ["user", "item", "rating"])
        for k in (None, length // 2 + 1):
            assert ndcg(scored, truth, k=k) <= 1.0
            assert ndcg(scored, truth, k=k) == pytest.approx(1.0)

    def test_rank_takes_precedence_over_score(self):
        both = frame([("u", "a", 2, 0.9), ("u", "c", 1, 0.1)], ["user", "item", "rank", "score"])
        assert ndcg(both, self.truth) == 1.0
        assert ndcg(both.drop(columns="rank"), self.truth) == pytest.approx(1 / math.log2(3))

    def test_invalid_scores(self):
        scored = frame([("u", "a", 2.0), ("u", "c", 1.0)], ["user", "item", "score"])
        with pytest.raises(InvalidInputError, match="NaN score"):
            ndcg(scored.assign(score=[1.0, None]), self.truth)
        with pytest.raises(InvalidInputError, match="'score' column of recommendations"):
            ndcg(scored.assign(score=["high", "low"]), self.truth)
        with pytest.raises(InvalidInputError, match="more than one column named 'score'"):
            ndcg(pd.concat([scored, scored[["score"]]], axis=1), self.truth)

    def test_infinite_scores_are_ordered_like_any_other(self):
        scored = frame(
            [("u", "a", float("-inf")), ("u", "c", float("inf"))], ["user", "item", "score"]
        )
        assert ndcg(scored, self.truth) == 1.0

    @pytest.mark.parametrize("gain", ["linear", "exponential"])
    @pytest.mark.parametrize("k", [1, 3, 6, 9, None])
    def test_agrees_with_the_average_over_every_order_of_the_ties(self, tied_data, k, gain):
        from conftest import scored_lists
        from reference import expected_per_user

        recommendations, truth = tied_data["recommendations"], tied_data["ground_truth"]
        relevance = {}
        for user, item, grade in truth.itertuples(index=False):
            relevance.setdefault(user, {})[item] = grade

        def value(user, order):
            return reference_ndcg(
                {user: order}, {user: relevance[user]}, k, exponential=gain == "exponential"
            )

        lists = {
            user: scored
            for user, scored in scored_lists(recommendations).items()
            if user in relevance
        }
        expected = expected_per_user(lists, value)
        actual = ndcg(recommendations, truth, k=k, gain=gain, per_user=True)
        assert actual.to_dict() == pytest.approx(expected, rel=1e-12)


class TestMeanAveragePrecision:
    """The example of issue #113. Ground truth: u1 -> {a, c, f}, u2 -> {y}, u3 -> {}
    (only a pair of relevance 0). Lists: u1 -> a, b, c, d, e; u2 -> x, y; u3 -> p, q."""

    recommendations = frame(
        recommend("u1", "abcde") + recommend("u2", "xy") + recommend("u3", "pq"),
        ["user", "item", "rank"],
    )
    truth = frame(
        [("u1", "a", 1.0), ("u1", "c", 1.0), ("u1", "f", 1.0), ("u2", "y", 1.0), ("u3", "p", 0.0)],
        ["user", "item", "rating"],
    )

    @pytest.mark.parametrize("normalization", ["truncated", "relevant"])
    @pytest.mark.parametrize("k", [5, 10, None])
    def test_worked_example(self, k, normalization):
        # u1: hits at 1 and 3, (1 + 2/3) / 3 = 5/9; u2: hit at 2, (1/2) / 1.
        user1 = (1 + 2 / 3) / 3
        user2 = (1 / 2) / 1
        scores = mean_average_precision(
            self.recommendations, self.truth, k=k, normalization=normalization, per_user=True
        )
        assert scores.to_dict() == pytest.approx({"u1": user1, "u2": user2})
        value = mean_average_precision(
            self.recommendations, self.truth, k=k, normalization=normalization
        )
        assert value == pytest.approx((user1 + user2) / 2)
        assert value == pytest.approx(19 / 36)

    def test_the_normalizations_differ_at_a_cutoff(self):
        # u1 at k = 2: one hit, at position 1, out of 3 relevant items.
        truncated = mean_average_precision(self.recommendations, self.truth, k=2, per_user=True)
        assert truncated["u1"] == pytest.approx(1 / min(2, 3))
        relevant = mean_average_precision(
            self.recommendations, self.truth, k=2, normalization="relevant", per_user=True
        )
        assert relevant["u1"] == pytest.approx(1 / 3)
        assert truncated["u2"] == relevant["u2"] == pytest.approx(1 / 2)

    def test_default_normalization_is_truncated(self):
        default = mean_average_precision(self.recommendations, self.truth, k=2)
        truncated = mean_average_precision(
            self.recommendations, self.truth, k=2, normalization="truncated"
        )
        assert default == truncated

    def test_per_user_series(self):
        scores = mean_average_precision(self.recommendations, self.truth, per_user=True)
        assert isinstance(scores, pd.Series)
        assert scores.index.name == "user"
        assert scores.name == "map"
        assert "u3" not in scores.index

    def test_users_with_relevant_items_but_no_list_score_zero(self):
        truth = pd.concat([self.truth, frame([("u4", "a", 2.0)], ["user", "item", "rating"])])
        scores = mean_average_precision(self.recommendations, truth, k=5, per_user=True)
        assert scores["u4"] == 0.0
        assert mean_average_precision(self.recommendations, truth, k=5) == pytest.approx(
            ((1 + 2 / 3) / 3 + 1 / 2 + 0) / 3
        )

    def test_users_without_relevant_items_are_left_out(self):
        # u3 has only a pair of relevance 0: the mean is over u1 and u2.
        scores = mean_average_precision(self.recommendations, self.truth, per_user=True)
        assert "u3" not in scores.index
        user1, user2 = (1 + 2 / 3) / 3, 1 / 2
        assert mean_average_precision(self.recommendations, self.truth) == pytest.approx(
            (user1 + user2) / 2
        )

    def test_relevant_items_never_recommended_lower_the_score(self):
        # f is relevant for u1 but never recommended: |Rel_u1| = 3, so AP = (1 + 2/3) / 3;
        # without f the two hits would be divided by 2.
        scores = mean_average_precision(self.recommendations, self.truth, per_user=True)
        assert scores["u1"] == pytest.approx((1 + 2 / 3) / 3)
        without_f = self.truth[self.truth["item"] != "f"]
        scores = mean_average_precision(self.recommendations, without_f, per_user=True)
        assert scores["u1"] == pytest.approx((1 + 2 / 3) / 2)

    def test_truncated_normalization_divides_by_min_of_k_and_relevant_not_by_the_list_length(
        self,
    ):
        # One item recommended, three relevant, k = 5: one hit at position 1, so the sum
        # is P@1 = 1. min(k, |Rel_u|) = 3, while min(|L_u|, |Rel_u|) would be 1.
        recommendations = frame([("u", "a", 1)], ["user", "item", "rank"])
        truth = frame([("u", item) for item in "abc"], ["user", "item"])
        score = mean_average_precision(recommendations, truth, k=5, normalization="truncated")
        assert score == pytest.approx(1 / 3)

    def test_graded_relevance_is_binarized(self):
        rated = self.truth.assign(rating=[5.0, 0.5, 3.0, 2.0, 0.0])
        assert mean_average_precision(self.recommendations, rated) == pytest.approx(19 / 36)

    def test_a_perfect_list_scores_one_at_every_cutoff(self):
        truth = frame([("u", item) for item in "abc"], ["user", "item"])
        for k in (1, 2, 3, 5, None):
            assert mean_average_precision(RECOMMENDATIONS, truth, k=k) == 1.0
        assert mean_average_precision(
            RECOMMENDATIONS, truth, k=2, normalization="relevant"
        ) == pytest.approx(2 / 3)

    def test_tied_scores_give_the_mean_over_the_orders(self):
        # McSherry & Najork (2008, Section 2.4): a and b tied at the top, only a is
        # relevant; the orders (a, b) and (b, a) have AP 1 and 1/2.
        scored = frame([("u", "a", 1.0), ("u", "b", 1.0)], ["user", "item", "score"])
        truth = frame([("u", "a")], ["user", "item"])
        assert mean_average_precision(scored, truth) == pytest.approx((1 + 1 / 2) / 2)
        assert mean_average_precision(scored, truth, k=1) == pytest.approx(1 / 2)

    def test_inputs_are_not_modified(self):
        recommendations, truth = self.recommendations.copy(), self.truth.copy()
        mean_average_precision(self.recommendations, self.truth, k=2, per_user=True)
        pd.testing.assert_frame_equal(self.recommendations, recommendations)
        pd.testing.assert_frame_equal(self.truth, truth)


class TestMeanAveragePrecisionErrors:
    truth = frame([("u", "b")], ["user", "item"])

    def test_missing_columns(self):
        with pytest.raises(MissingColumnsError):
            mean_average_precision(RECOMMENDATIONS[["user", "rank"]], self.truth)
        with pytest.raises(MissingColumnsError):
            mean_average_precision(RECOMMENDATIONS, self.truth[["item"]])

    @pytest.mark.parametrize("k", [0, -1, 2.5, "3", True])
    def test_invalid_k(self, k):
        with pytest.raises(InvalidInputError, match="k must be a positive integer"):
            mean_average_precision(RECOMMENDATIONS, self.truth, k=k)

    def test_unknown_normalization(self):
        with pytest.raises(InvalidInputError, match="normalization must be 'truncated'"):
            mean_average_precision(RECOMMENDATIONS, self.truth, normalization="k")

    def test_negative_relevance(self):
        with pytest.raises(InvalidInputError, match="finite and non-negative"):
            mean_average_precision(RECOMMENDATIONS, self.truth.assign(rating=-1.0))

    def test_an_infinite_relevance_is_refused(self):
        with pytest.raises(InvalidInputError, match="finite and non-negative"):
            mean_average_precision(RECOMMENDATIONS, self.truth.assign(rating=math.inf))

    def test_no_relevant_item_at_all(self):
        with pytest.raises(InvalidInputError, match="contains no relevant item"):
            mean_average_precision(RECOMMENDATIONS, self.truth.assign(rating=0.0))


@pytest.mark.parametrize("k", [1, 5, 10, 50, None])
@pytest.mark.parametrize("normalization", ["truncated", "relevant"])
def test_map_agrees_with_the_reference_implementation(random_data, k, normalization):
    recommendations, truth = random_data["recommendations"], random_data["ground_truth"]
    # Some pairs of relevance 0, which are not relevant.
    truth = truth.assign(rating=truth["rating"].where(truth.index % 4 != 0, 0.0))
    lists = lists_from_rows(recommendations.itertuples(index=False))
    relevance = {}
    for user, item, grade in truth.itertuples(index=False):
        relevance.setdefault(user, {})[item] = grade
    expected = reference_average_precision(lists, relevance, k, normalization)
    actual = mean_average_precision(recommendations, truth, k=k, normalization=normalization)
    assert actual == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("normalization", ["truncated", "relevant"])
@pytest.mark.parametrize("k", [1, 3, 6, 9, None])
def test_map_agrees_with_the_average_over_every_order_of_the_ties(tied_data, k, normalization):
    from conftest import scored_lists
    from reference import expected_per_user

    recommendations, truth = tied_data["recommendations"], tied_data["ground_truth"]
    relevance = {}
    for user, item, grade in truth.itertuples(index=False):
        relevance.setdefault(user, {})[item] = grade

    def value(user, order):
        return reference_average_precision({user: order}, {user: relevance[user]}, k, normalization)

    lists = {
        user: scored
        for user, scored in scored_lists(recommendations).items()
        if any(grade > 0 for grade in relevance.get(user, {}).values())
    }
    expected = expected_per_user(lists, value)
    actual = mean_average_precision(
        recommendations, truth, k=k, normalization=normalization, per_user=True
    )
    assert actual.to_dict() == pytest.approx(expected, rel=1e-12)


class TestPrecision:
    """The example of issue #118. Ground truth: u1 -> {a, c, f}, u2 -> {y}, u3 -> {}
    (only a pair of relevance 0). Lists: u1 -> a, b, c, d, e; u2 -> x, y; u3 -> p, q."""

    recommendations = frame(
        recommend("u1", "abcde") + recommend("u2", "xy") + recommend("u3", "pq"),
        ["user", "item", "rank"],
    )
    truth = frame(
        [("u1", "a", 1.0), ("u1", "c", 1.0), ("u1", "f", 1.0), ("u2", "y", 1.0), ("u3", "p", 0.0)],
        ["user", "item", "rating"],
    )

    @pytest.mark.parametrize(
        ("k", "user1", "user2"),
        [
            # u1: hits a and c; u2: hit y.
            (5, 2 / 5, 1 / 5),
            (2, 1 / 2, 1 / 2),
            # Without a cutoff each list is divided by its own length.
            (None, 2 / 5, 1 / 2),
        ],
    )
    def test_worked_example(self, k, user1, user2):
        scores = precision(self.recommendations, self.truth, k=k, per_user=True)
        assert scores.to_dict() == pytest.approx({"u1": user1, "u2": user2})
        value = precision(self.recommendations, self.truth, k=k)
        assert value == pytest.approx((user1 + user2) / 2)

    def test_worked_example_values(self):
        assert precision(self.recommendations, self.truth, k=5) == pytest.approx(3 / 10)
        assert precision(self.recommendations, self.truth, k=2) == pytest.approx(1 / 2)
        assert precision(self.recommendations, self.truth) == pytest.approx(9 / 20)

    def test_short_list_keeps_k_in_the_denominator(self):
        # Choice 1 of #118: u2 has a list of 2 with one hit, so P@5 = 1/5, not 1/2.
        scores = precision(self.recommendations, self.truth, k=5, per_user=True)
        assert scores["u2"] == pytest.approx(1 / 5)
        scores = precision(self.recommendations, self.truth, k=50, per_user=True)
        assert scores["u1"] == pytest.approx(2 / 50)

    def test_without_cutoff_divides_by_the_list_length(self):
        # Choice 2 of #118.
        scores = precision(self.recommendations, self.truth, per_user=True)
        assert scores.to_dict() == pytest.approx({"u1": 2 / 5, "u2": 1 / 2})

    def test_users_without_relevant_items_are_left_out(self):
        # Choice 3 of #118: P@k of u3 would be 0, but u3 is not averaged.
        scores = precision(self.recommendations, self.truth, k=5, per_user=True)
        assert "u3" not in scores.index
        assert precision(self.recommendations, self.truth, k=5) == pytest.approx(
            (2 / 5 + 1 / 5) / 2
        )

    @pytest.mark.parametrize("k", [5, None])
    def test_users_with_relevant_items_but_no_list_score_zero(self, k):
        # Choice 4 of #118: also without a cutoff, where the formula is 0/0.
        truth = pd.concat([self.truth, frame([("u4", "a", 2.0)], ["user", "item", "rating"])])
        scores = precision(self.recommendations, truth, k=k, per_user=True)
        assert scores["u4"] == 0.0
        assert math.copysign(1.0, scores["u4"]) == 1.0

    def test_graded_relevance_is_binarized(self):
        # Choice 5 of #118: any positive rating is relevant, a rating of 0 is not.
        rated = self.truth.assign(rating=[5.0, 0.5, 3.0, 2.0, 0.0])
        assert precision(self.recommendations, rated, k=5) == pytest.approx(3 / 10)
        unrated = self.truth.assign(rating=[5.0, 0.0, 3.0, 2.0, 0.0])
        scores = precision(self.recommendations, unrated, k=5, per_user=True)
        assert scores["u1"] == pytest.approx(1 / 5)

    def test_tied_scores_give_the_mean_over_the_orders(self):
        # McSherry & Najork (2008, Section 2.1): a and b tied at the top, only a is
        # relevant; the orders (a, b) and (b, a) have P@1 of 1 and 0.
        scored = frame([("u", "a", 1.0), ("u", "b", 1.0)], ["user", "item", "score"])
        truth = frame([("u", "a")], ["user", "item"])
        assert precision(scored, truth, k=1) == pytest.approx((1 + 0) / 2)
        assert precision(scored, truth, k=2) == pytest.approx(1 / 2)
        assert precision(scored, truth) == pytest.approx(1 / 2)

    def test_tied_scores_in_a_list_shorter_than_k(self):
        # Choice 6 of #118: every group lies within the cutoff.
        scored = frame([("u", "a", 1.0), ("u", "b", 1.0)], ["user", "item", "score"])
        truth = frame([("u", "a")], ["user", "item"])
        assert precision(scored, truth, k=4) == pytest.approx(1 / 4)

    def test_per_user_series(self):
        scores = precision(self.recommendations, self.truth, per_user=True)
        assert isinstance(scores, pd.Series)
        assert scores.index.name == "user"
        assert scores.name == "precision"

    def test_inputs_are_not_modified(self):
        recommendations, truth = self.recommendations.copy(), self.truth.copy()
        precision(self.recommendations, self.truth, k=2, per_user=True)
        pd.testing.assert_frame_equal(self.recommendations, recommendations)
        pd.testing.assert_frame_equal(self.truth, truth)


class TestPrecisionErrors:
    truth = frame([("u", "b")], ["user", "item"])

    def test_missing_columns(self):
        with pytest.raises(MissingColumnsError):
            precision(RECOMMENDATIONS[["user", "rank"]], self.truth)
        with pytest.raises(MissingColumnsError):
            precision(RECOMMENDATIONS, self.truth[["item"]])

    def test_not_a_dataframe(self):
        with pytest.raises(TypeError):
            precision(RECOMMENDATIONS.to_dict(), self.truth)

    @pytest.mark.parametrize("k", [0, -1, 2.5, "3", True])
    def test_invalid_k(self, k):
        with pytest.raises(InvalidInputError, match="k must be a positive integer"):
            precision(RECOMMENDATIONS, self.truth, k=k)

    def test_invalid_per_user(self):
        with pytest.raises(InvalidInputError, match="per_user"):
            precision(RECOMMENDATIONS, self.truth, per_user="yes")

    def test_negative_relevance(self):
        with pytest.raises(InvalidInputError, match="finite and non-negative"):
            precision(RECOMMENDATIONS, self.truth.assign(rating=-1.0))

    def test_no_relevant_item_at_all(self):
        with pytest.raises(InvalidInputError, match="contains no relevant item: precision"):
            precision(RECOMMENDATIONS, self.truth.assign(rating=0.0))


def relevance_of(truth):
    """``{user: {item: grade}}`` from a ground truth with a ``rating`` column."""
    relevance = {}
    for user, item, grade in truth.itertuples(index=False):
        relevance.setdefault(user, {})[item] = grade
    return relevance


@pytest.mark.parametrize("k", [1, 5, 10, 50, None])
def test_precision_agrees_with_the_reference_implementation(random_data, k):
    recommendations, truth = random_data["recommendations"], random_data["ground_truth"]
    # Some pairs of relevance 0, which are not relevant, and lists of different lengths.
    truth = truth.assign(rating=truth["rating"].where(truth.index % 4 != 0, 0.0))
    length = 3 + recommendations["user"].str[1:].astype(int) % 10
    recommendations = recommendations[recommendations["rank"] <= length]
    lists = lists_from_rows(recommendations.itertuples(index=False))
    expected = reference_precision(lists, relevance_of(truth), k)
    assert precision(recommendations, truth, k=k) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("k", [1, 3, 6, 9, None])
def test_precision_agrees_with_the_average_over_every_order_of_the_ties(tied_data, k):
    from conftest import scored_lists
    from reference import expected_per_user

    recommendations, truth = tied_data["recommendations"], tied_data["ground_truth"]
    relevance = relevance_of(truth)

    def value(user, order):
        return reference_precision({user: order}, {user: relevance[user]}, k)

    lists = {
        user: scored
        for user, scored in scored_lists(recommendations).items()
        if any(grade > 0 for grade in relevance.get(user, {}).values())
    }
    expected = expected_per_user(lists, value)
    actual = precision(recommendations, truth, k=k, per_user=True)
    assert actual.to_dict() == pytest.approx(expected, rel=1e-12)


class TestRecall:
    """The example of issue #119. Ground truth: u1 -> {a, c, f}, u2 -> {y}, u3 -> {}
    (only a pair of relevance 0). Lists: u1 -> a, b, c, d, e; u2 -> x, y; u3 -> p, q."""

    recommendations = TestPrecision.recommendations
    truth = TestPrecision.truth

    @pytest.mark.parametrize("normalization", ["relevant", "truncated"])
    @pytest.mark.parametrize("k", [5, 10, None])
    def test_worked_example(self, k, normalization):
        # u1: 2 of its 3 relevant items; u2: its only one. min(k, |Rel_u|) = |Rel_u|.
        scores = recall(
            self.recommendations, self.truth, k=k, normalization=normalization, per_user=True
        )
        assert scores.to_dict() == pytest.approx({"u1": 2 / 3, "u2": 1})
        value = recall(self.recommendations, self.truth, k=k, normalization=normalization)
        assert value == pytest.approx(5 / 6)

    def test_the_normalizations_differ_at_a_cutoff(self):
        # Choice 1 of #119. u1 at k = 2: one hit out of 3 relevant items.
        relevant = recall(self.recommendations, self.truth, k=2, per_user=True)
        assert relevant.to_dict() == pytest.approx({"u1": 1 / 3, "u2": 1})
        truncated = recall(
            self.recommendations, self.truth, k=2, normalization="truncated", per_user=True
        )
        assert truncated.to_dict() == pytest.approx({"u1": 1 / min(2, 3), "u2": 1})
        assert recall(self.recommendations, self.truth, k=2) == pytest.approx(2 / 3)
        assert recall(
            self.recommendations, self.truth, k=2, normalization="truncated"
        ) == pytest.approx(3 / 4)

    def test_default_normalization_is_relevant(self):
        # Choice 1 of #119: unlike `map`, whose default is "truncated".
        default = recall(self.recommendations, self.truth, k=2)
        relevant = recall(self.recommendations, self.truth, k=2, normalization="relevant")
        assert default == relevant

    def test_relevant_items_never_recommended_count(self):
        # Choice 2 of #119: f is never recommended to u1 and still lowers its recall.
        scores = recall(self.recommendations, self.truth, per_user=True)
        assert scores["u1"] == pytest.approx(2 / 3)

    def test_users_without_relevant_items_are_left_out(self):
        # Choice 3 of #119.
        scores = recall(self.recommendations, self.truth, per_user=True)
        assert "u3" not in scores.index

    @pytest.mark.parametrize("normalization", ["relevant", "truncated"])
    def test_users_with_relevant_items_but_no_list_score_zero(self, normalization):
        # Choice 4 of #119.
        truth = pd.concat([self.truth, frame([("u4", "a", 2.0)], ["user", "item", "rating"])])
        scores = recall(
            self.recommendations, truth, k=5, normalization=normalization, per_user=True
        )
        assert scores["u4"] == 0.0
        assert math.copysign(1.0, scores["u4"]) == 1.0
        assert recall(
            self.recommendations, truth, k=5, normalization=normalization
        ) == pytest.approx((2 / 3 + 1 + 0) / 3)

    def test_short_list_keeps_the_denominator(self):
        # Choice 5 of #119: u has a list of 2 with one hit and 4 relevant items; at
        # k = 5 the truncated denominator is min(5, 4) = 4, not min(2, 4) = 2.
        recommendations = frame(recommend("u", "ab"), ["user", "item", "rank"])
        truth = frame([("u", item) for item in "bcde"], ["user", "item"])
        for normalization in ("relevant", "truncated"):
            value = recall(recommendations, truth, k=5, normalization=normalization)
            assert value == pytest.approx(1 / 4)

    def test_graded_relevance_is_binarized(self):
        # Choice 6 of #119.
        rated = self.truth.assign(rating=[5.0, 0.5, 3.0, 2.0, 0.0])
        assert recall(self.recommendations, rated) == pytest.approx(5 / 6)
        unrated = self.truth.assign(rating=[5.0, 0.0, 3.0, 2.0, 0.0])
        scores = recall(self.recommendations, unrated, per_user=True)
        # u1 now has the relevant items {a, f}, of which a is recommended.
        assert scores["u1"] == pytest.approx(1 / 2)

    def test_tied_scores_give_the_mean_over_the_orders(self):
        # Choice 7 of #119 (McSherry & Najork, 2008, Section 2.2): a and b tied at the
        # top, only a is relevant; the orders (a, b) and (b, a) have R@1 of 1 and 0.
        scored = frame([("u", "a", 1.0), ("u", "b", 1.0)], ["user", "item", "score"])
        truth = frame([("u", "a")], ["user", "item"])
        assert recall(scored, truth, k=1) == pytest.approx((1 + 0) / 2)
        assert recall(scored, truth, k=2) == pytest.approx(1)
        assert recall(scored, truth) == pytest.approx(1)

    @pytest.mark.parametrize("normalization", ["relevant", "truncated"])
    def test_tied_scores_in_a_list_shorter_than_k(self, normalization):
        # Choice 7 of #119: a, b, c tied, a and z relevant, k = 4 beyond the list of 3:
        # the tie lies within the cutoff, so a is always found and z never is.
        scored = frame([("u", item, 1.0) for item in "abc"], ["user", "item", "score"])
        truth = frame([("u", "a"), ("u", "z")], ["user", "item"])
        value = recall(scored, truth, k=4, normalization=normalization)
        assert value == pytest.approx(1 / min(4, 2))

    def test_a_perfect_list_scores_one_only_when_truncated(self):
        # Liang et al. (2018, Section 4.2): min(k, |Rel_u|) lets a perfect list reach 1.
        truth = frame([("u", item) for item in "abc"], ["user", "item"])
        for k in (1, 2, 3, 5, None):
            assert recall(RECOMMENDATIONS, truth, k=k, normalization="truncated") == 1.0
        assert recall(RECOMMENDATIONS, truth, k=2) == pytest.approx(2 / 3)

    def test_per_user_series(self):
        scores = recall(self.recommendations, self.truth, per_user=True)
        assert isinstance(scores, pd.Series)
        assert scores.index.name == "user"
        assert scores.name == "recall"

    def test_inputs_are_not_modified(self):
        recommendations, truth = self.recommendations.copy(), self.truth.copy()
        recall(self.recommendations, self.truth, k=2, normalization="truncated", per_user=True)
        pd.testing.assert_frame_equal(self.recommendations, recommendations)
        pd.testing.assert_frame_equal(self.truth, truth)


class TestRecallErrors:
    truth = frame([("u", "b")], ["user", "item"])

    def test_missing_columns(self):
        with pytest.raises(MissingColumnsError):
            recall(RECOMMENDATIONS[["user", "rank"]], self.truth)
        with pytest.raises(MissingColumnsError):
            recall(RECOMMENDATIONS, self.truth[["item"]])

    def test_not_a_dataframe(self):
        with pytest.raises(TypeError):
            recall(RECOMMENDATIONS, self.truth.to_dict())

    @pytest.mark.parametrize("k", [0, -1, 2.5, "3", True])
    def test_invalid_k(self, k):
        with pytest.raises(InvalidInputError, match="k must be a positive integer"):
            recall(RECOMMENDATIONS, self.truth, k=k)

    def test_unknown_normalization(self):
        with pytest.raises(InvalidInputError, match="normalization must be 'relevant'"):
            recall(RECOMMENDATIONS, self.truth, normalization="k")

    def test_invalid_per_user(self):
        with pytest.raises(InvalidInputError, match="per_user"):
            recall(RECOMMENDATIONS, self.truth, per_user=1)

    def test_negative_relevance(self):
        with pytest.raises(InvalidInputError, match="finite and non-negative"):
            recall(RECOMMENDATIONS, self.truth.assign(rating=-1.0))

    def test_no_relevant_item_at_all(self):
        with pytest.raises(InvalidInputError, match="contains no relevant item: recall"):
            recall(RECOMMENDATIONS, self.truth.assign(rating=0.0))


@pytest.mark.parametrize("normalization", ["relevant", "truncated"])
@pytest.mark.parametrize("k", [1, 5, 10, 50, None])
def test_recall_agrees_with_the_reference_implementation(random_data, k, normalization):
    recommendations, truth = random_data["recommendations"], random_data["ground_truth"]
    truth = truth.assign(rating=truth["rating"].where(truth.index % 4 != 0, 0.0))
    length = 3 + recommendations["user"].str[1:].astype(int) % 10
    recommendations = recommendations[recommendations["rank"] <= length]
    lists = lists_from_rows(recommendations.itertuples(index=False))
    expected = reference_recall(lists, relevance_of(truth), k, normalization)
    actual = recall(recommendations, truth, k=k, normalization=normalization)
    assert actual == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("normalization", ["relevant", "truncated"])
@pytest.mark.parametrize("k", [1, 3, 6, 9, None])
def test_recall_agrees_with_the_average_over_every_order_of_the_ties(tied_data, k, normalization):
    from conftest import scored_lists
    from reference import expected_per_user

    recommendations, truth = tied_data["recommendations"], tied_data["ground_truth"]
    relevance = relevance_of(truth)

    def value(user, order):
        return reference_recall({user: order}, {user: relevance[user]}, k, normalization)

    lists = {
        user: scored
        for user, scored in scored_lists(recommendations).items()
        if any(grade > 0 for grade in relevance.get(user, {}).values())
    }
    expected = expected_per_user(lists, value)
    actual = recall(recommendations, truth, k=k, normalization=normalization, per_user=True)
    assert actual.to_dict() == pytest.approx(expected, rel=1e-12)
