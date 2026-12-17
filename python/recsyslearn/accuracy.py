"""Accuracy metrics: how well the recommendations rank the relevant items.

The mean average precision is named :func:`map`, after the metric: inside this module
it hides the built-in ``map``, which the module does not use. Import it qualified
(``accuracy.map``) or under another name to keep the built-in at hand.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from recsyslearn import _core
from recsyslearn._frames import (
    ITEM,
    USER,
    Recommendations,
    check_choice,
    check_flag,
    check_frame,
    check_k,
)
from recsyslearn.errors import InvalidInputError

__all__ = ["map", "ndcg", "precision", "recall"]


def ndcg(
    recommendations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    k: int | None = None,
    *,
    gain: Literal["linear", "exponential"] = "linear",
    per_user: bool = False,
) -> float | pd.Series:
    r"""Normalized discounted cumulative gain at ``k``.

    For a user :math:`u` with recommendation list :math:`L_u` and relevance
    :math:`rel_u(i)` in the ground truth,

    .. math::

        \mathrm{DCG@}k(u) = \sum_{p=1}^{\min(k, |L_u|)}
            \frac{g(rel_u(L_u[p]))}{\log_2(p + 1)},
        \qquad
        \mathrm{nDCG@}k(u) = \frac{\mathrm{DCG@}k(u)}{\mathrm{IDCG@}k(u)}

    where :math:`\mathrm{IDCG@}k(u)` is the DCG\@k of the ideal ranking: *all* the
    ground-truth items of the user sorted by decreasing gain. With implicit feedback
    this is :math:`\sum_{p=1}^{\min(k, |Rel_u|)} 1 / \log_2(p + 1)`.

    Parameters
    ----------
    recommendations
        Columns ``["user", "item", "rank"]``: lists are ordered by ascending ``rank``,
        and two items of a user cannot have the same rank. Or columns ``["user",
        "item", "score"]``: lists are ordered by descending ``score``, and items of a
        user can have the same score (see the notes); an infinite score is ordered like
        any other. With both, ``rank`` is used and ``score`` is not read. With neither,
        the order of the rows is the ranking.
    ground_truth
        Held-out interactions. Columns ``["user", "item"]`` for implicit feedback
        (every pair is relevant) or ``["user", "item", "rating"]`` for explicit
        feedback, where ``rating`` is the graded relevance of the pair.
    k
        Cutoff; ``None`` evaluates the whole lists.
    gain
        ``"linear"`` uses :math:`g(r) = r` (Järvelin & Kekäläinen, 2002),
        ``"exponential"`` uses :math:`g(r) = 2^r - 1` (Burges et al., 2005). They
        coincide for implicit feedback.
    per_user
        Return the score of every user instead of their mean.

    Returns
    -------
    float or pandas.Series
        The mean nDCG\@k over the users with at least one relevant item in the ground
        truth, or their scores indexed by user. Users without relevant items are left
        out (the metric is undefined for them); users with relevant items but no
        recommendations score 0 (their DCG is an empty sum).

    Notes
    -----
    Choices where the sources are silent, with their reasons in :doc:`/methodology`:

    * positions missing from a list shorter than ``k`` add no gain, and the ideal DCG
      does not change, so that a shorter list cannot raise the score;
    * the ideal ranking holds all the relevant items of the user, also when they are
      more than the list is long: it is the recall base of Järvelin & Kekäläinen
      (2002), and relevant items that are never recommended lower the score;
    * a pair with a relevance of 0 is not relevant, since both gains are 0 there; a
      negative relevance is refused, since a negative gain has no ideal ranking.

    When items of a user have the same ``score``, their order is unknown. The DCG is
    then its mean over all the orders of the tied items, as in McSherry & Najork
    (2008): every item of a tie receives the mean discount of the positions the tie
    spans, counting as zero those after the cutoff. The ideal DCG does not change.

    Raises
    ------
    TypeError
        If a table is not a DataFrame.
    MissingColumnsError
        If a table lacks a column it needs.
    InvalidInputError
        If a table or ``k`` is invalid in one of the ways listed in :ref:`input-errors`;
        if ``gain`` is not one of the two options; if a relevance is negative, not
        finite, or too large for the exponential gain (:math:`2^r - 1` must be a finite
        number, i.e. :math:`r < 1024`); if the gains of a user are too large to be added
        up; or if no user has a relevant item.

    References
    ----------
    * K. Järvelin and J. Kekäläinen. *Cumulated gain-based evaluation of IR
      techniques*. ACM TOIS 20(4), 2002. https://doi.org/10.1145/582415.582418
    * C. Burges et al. *Learning to rank using gradient descent*. ICML 2005.
      https://doi.org/10.1145/1102351.1102363
    * W. Krichene and S. Rendle. *On sampled metrics for item recommendation*
      (Eq. 8). KDD 2020. https://doi.org/10.1145/3394486.3403226
    * F. McSherry and M. Najork. *Computing information retrieval performance measures
      efficiently in the presence of tied scores* (Section 2.6). ECIR 2008.
      https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/ecir2008.pdf
    """
    k = check_k(k)
    check_choice("gain", gain, ("linear", "exponential"))
    per_user = check_flag("per_user", per_user)
    # Asked here: for `Recommendations` a ground truth of None is one that is not needed.
    check_frame(ground_truth, "ground_truth", [USER, ITEM])
    data = Recommendations(recommendations, ground_truth)

    scores = _core.ndcg(data.lists, data.truth, k, gain)
    mean = _core.mean_over_users(scores)
    if mean is None:
        raise InvalidInputError("ground_truth contains no relevant item: nDCG is undefined")
    if per_user:
        evaluated = ~np.isnan(scores)
        return pd.Series(scores[evaluated], index=data.users[evaluated], name="ndcg")
    return mean


def map(
    recommendations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    k: int | None = None,
    *,
    normalization: Literal["truncated", "relevant"] = "truncated",
    per_user: bool = False,
) -> float | pd.Series:
    r"""Mean average precision at ``k``.

    For a user :math:`u` with recommendation list :math:`L_u` and relevant items
    :math:`Rel_u` in the ground truth,

    .. math::

        P@p(u) = \frac{|L_u[1..p] \cap Rel_u|}{p},
        \qquad
        \mathrm{AP@}k(u) = \frac{1}{x_u} \sum_{p=1}^{\min(k, |L_u|)}
            P@p(u) \cdot \mathbb{1}[L_u[p] \in Rel_u]

    and :math:`\mathrm{MAP@}k` is the mean of :math:`\mathrm{AP@}k(u)` over the users
    with at least one relevant item. Unlike the precision at ``k``, it rewards lists
    that put the relevant items near the top.

    Parameters
    ----------
    recommendations
        Columns ``["user", "item", "rank"]``: lists are ordered by ascending ``rank``,
        and two items of a user cannot have the same rank. Or columns ``["user",
        "item", "score"]``: lists are ordered by descending ``score``, and items of a
        user can have the same score (see the notes); an infinite score is ordered like
        any other. With both, ``rank`` is used and ``score`` is not read. With neither,
        the order of the rows is the ranking.
    ground_truth
        Held-out interactions. Columns ``["user", "item"]`` for implicit feedback
        (every pair is relevant) or ``["user", "item", "rating"]``, where a pair is
        relevant when its ``rating`` is positive: average precision is defined for
        binary relevance.
    k
        Cutoff; ``None`` evaluates the whole lists.
    normalization
        What the sum is divided by. ``"truncated"`` uses :math:`x_u = \min(k, |Rel_u|)`,
        so that a perfect list scores 1 at every cutoff, as with :func:`ndcg`.
        ``"relevant"`` uses :math:`x_u = |Rel_u|`, the definition of McSherry & Najork
        (2008), which Tamm et al. (2021) call the original one. They coincide when
        ``k`` is ``None``. The default differs from that of :func:`recall`, which is
        ``"relevant"``: MAP has no definition that the libraries share, and its
        default follows :func:`ndcg`, while recall has one, which its default follows.
    per_user
        Return the score of every user instead of their mean.

    Returns
    -------
    float or pandas.Series
        The mean AP\@k over the users with at least one relevant item in the ground
        truth, or their scores indexed by user. Users without relevant items are left
        out (the metric is 0/0 for them); users with relevant items but no
        recommendations score 0. :math:`|Rel_u|` counts every relevant item of the
        ground truth, recommended or not, so that relevant items that are never
        recommended lower the score.

    Notes
    -----
    Positions missing from a list shorter than ``k`` add nothing, and the denominator
    does not change: with ``"truncated"`` it stays :math:`\min(k, |Rel_u|)`, not
    :math:`\min(|L_u|, |Rel_u|)`. The denominator measures what the user could have
    received at ``k``, and a shorter list must not raise the score.

    When items of a user have the same ``score``, their order is unknown. The result is
    then the mean of AP\@k over all the orders of the tied items, computed exactly with
    the formula of McSherry & Najork (2008, Section 2.4).

    Libraries also divide by :math:`k` (Tamm et al., 2021, Section 4.4); that
    normalization penalizes users with fewer than ``k`` relevant items, no paper
    defines it as the average precision, and it is not offered.

    Raises
    ------
    TypeError
        If a table is not a DataFrame.
    MissingColumnsError
        If a table lacks a column it needs.
    InvalidInputError
        If a table or ``k`` is invalid in one of the ways listed in :ref:`input-errors`;
        if ``normalization`` is not one of the two options; if a relevance is negative
        or not finite; or if no user has a relevant item.

    References
    ----------
    * F. McSherry and M. Najork. *Computing information retrieval performance measures
      efficiently in the presence of tied scores* (Section 2.4). ECIR 2008.
      https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/ecir2008.pdf
    * Y.-M. Tamm, R. Damdinov, A. Vasilev. *Quality metrics in recommender systems: do
      we calculate metrics consistently?* (Section 4.4). RecSys 2021.
      https://doi.org/10.1145/3460231.3478848
    """
    k = check_k(k)
    check_choice("normalization", normalization, ("truncated", "relevant"))
    per_user = check_flag("per_user", per_user)
    # Asked here: for `Recommendations` a ground truth of None is one that is not needed.
    check_frame(ground_truth, "ground_truth", [USER, ITEM])
    data = Recommendations(recommendations, ground_truth)

    scores = _core.average_precision(data.lists, data.truth, k, normalization)
    mean = _core.mean_over_users(scores)
    if mean is None:
        raise InvalidInputError("ground_truth contains no relevant item: MAP is undefined")
    if per_user:
        evaluated = ~np.isnan(scores)
        return pd.Series(scores[evaluated], index=data.users[evaluated], name="map")
    return mean


def precision(
    recommendations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    k: int | None = None,
    *,
    per_user: bool = False,
) -> float | pd.Series:
    r"""Precision at ``k``.

    For a user :math:`u` with recommendation list :math:`L_u` and relevant items
    :math:`Rel_u` in the ground truth,

    .. math::

        P@k(u) = \frac{|L_u[1..\min(k, |L_u|)] \cap Rel_u|}{k}

    and :math:`P@k` is the mean of :math:`P@k(u)` over the users with at least one
    relevant item. It is the fraction of the first ``k`` recommendations that are
    relevant, whatever their order within the first ``k``.

    Parameters
    ----------
    recommendations
        Columns ``["user", "item", "rank"]``: lists are ordered by ascending ``rank``,
        and two items of a user cannot have the same rank. Or columns ``["user",
        "item", "score"]``: lists are ordered by descending ``score``, and items of a
        user can have the same score (see the notes). With neither, the order of the
        rows is the ranking.
    ground_truth
        Held-out interactions. Columns ``["user", "item"]`` for implicit feedback
        (every pair is relevant) or ``["user", "item", "rating"]``, where a pair is
        relevant when its ``rating`` is positive: precision is defined for binary
        relevance.
    k
        Cutoff; ``None`` evaluates the whole lists, and the denominator is then the
        length of the list of each user.
    per_user
        Return the score of every user instead of their mean.

    Returns
    -------
    float or pandas.Series
        The mean P\@k over the users with at least one relevant item in the ground
        truth, or their scores indexed by user. Users without relevant items are left
        out, as in :func:`ndcg` and :func:`map`, although their P\@k would be 0: every
        accuracy metric is then averaged over the same users. Users with relevant items
        but no recommendations score 0, also without a cutoff, where the formula is
        0/0.

    Notes
    -----
    A list shorter than ``k`` keeps ``k`` in the denominator: its missing positions are
    not relevant, so a list of 2 items with one hit has P\@5 = 1/5. Dividing by
    :math:`\min(k, |L_u|)` instead would reward a recommender for returning fewer
    items; no published source defines it, and it is not offered.

    When items of a user have the same ``score``, their order is unknown. The result is
    then the mean of P\@k over all the orders of the tied items, as in McSherry &
    Najork (2008, Section 2.1): the tie that the cutoff falls in contributes the
    expected number of its relevant items within the cutoff. Their formula assumes that
    the cutoff falls inside the list; in a list shorter than ``k`` every tie lies within
    the cutoff and contributes all its relevant items, as the missing positions above
    are treated.

    Raises
    ------
    TypeError
        If a table is not a DataFrame.
    MissingColumnsError
        If a table lacks a column it needs.
    InvalidInputError
        If a table or ``k`` is invalid in one of the ways listed in :ref:`input-errors`;
        if a relevance is negative or not finite; or if no user has a relevant item.

    References
    ----------
    * F. McSherry and M. Najork. *Computing information retrieval performance measures
      efficiently in the presence of tied scores* (Section 2.1). ECIR 2008.
      https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/ecir2008.pdf
    * Y.-M. Tamm, R. Damdinov, A. Vasilev. *Quality metrics in recommender systems: do
      we calculate metrics consistently?* (Section 4.1). RecSys 2021.
      https://doi.org/10.1145/3460231.3478848
    """
    k = check_k(k)
    per_user = check_flag("per_user", per_user)
    # Asked here: for `Recommendations` a ground truth of None is one that is not needed.
    check_frame(ground_truth, "ground_truth", [USER, ITEM])
    data = Recommendations(recommendations, ground_truth)

    scores = _core.precision(data.lists, data.truth, k)
    mean = _core.mean_over_users(scores)
    if mean is None:
        raise InvalidInputError("ground_truth contains no relevant item: precision is undefined")
    if per_user:
        evaluated = ~np.isnan(scores)
        return pd.Series(scores[evaluated], index=data.users[evaluated], name="precision")
    return mean


def recall(
    recommendations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    k: int | None = None,
    *,
    normalization: Literal["relevant", "truncated"] = "relevant",
    per_user: bool = False,
) -> float | pd.Series:
    r"""Recall at ``k``.

    For a user :math:`u` with recommendation list :math:`L_u` and relevant items
    :math:`Rel_u` in the ground truth,

    .. math::

        R@k(u) = \frac{|L_u[1..\min(k, |L_u|)] \cap Rel_u|}{x_u}

    and :math:`R@k` is the mean of :math:`R@k(u)` over the users with at least one
    relevant item. It is the fraction of the relevant items of a user that the first
    ``k`` recommendations contain.

    Parameters
    ----------
    recommendations
        Columns ``["user", "item", "rank"]``: lists are ordered by ascending ``rank``,
        and two items of a user cannot have the same rank. Or columns ``["user",
        "item", "score"]``: lists are ordered by descending ``score``, and items of a
        user can have the same score (see the notes). With neither, the order of the
        rows is the ranking.
    ground_truth
        Held-out interactions. Columns ``["user", "item"]`` for implicit feedback
        (every pair is relevant) or ``["user", "item", "rating"]``, where a pair is
        relevant when its ``rating`` is positive: recall is defined for binary
        relevance.
    k
        Cutoff; ``None`` evaluates the whole lists.
    normalization
        What the number of hits is divided by. ``"relevant"`` uses
        :math:`x_u = |Rel_u|`, the definition of McSherry & Najork (2008), on which every
        library examined by Tamm et al. (2021) agrees. ``"truncated"`` uses
        :math:`x_u = \min(k, |Rel_u|)`, the definition of Liang et al. (2018), so that
        a perfect list scores 1 at every cutoff. They coincide when ``k`` is ``None``.
        The default differs from that of :func:`map`, which is ``"truncated"``: recall
        has a definition that the libraries share, and its default follows it.
    per_user
        Return the score of every user instead of their mean.

    Returns
    -------
    float or pandas.Series
        The mean R\@k over the users with at least one relevant item in the ground
        truth, or their scores indexed by user. Users without relevant items are left
        out (the metric is 0/0 for them); users with relevant items but no
        recommendations score 0. :math:`|Rel_u|` counts every relevant item of the
        ground truth, recommended or not.

    Notes
    -----
    A list shorter than ``k`` does not change the denominator: with ``"truncated"`` it
    stays :math:`\min(k, |Rel_u|)`, not :math:`\min(|L_u|, |Rel_u|)`, so a shorter list
    cannot raise the score.

    When items of a user have the same ``score``, their order is unknown. The result is
    then the mean of R\@k over all the orders of the tied items, as in McSherry &
    Najork (2008, Section 2.2): the tie that the cutoff falls in contributes the
    expected number of its relevant items within the cutoff. Their formula assumes that
    the cutoff falls inside the list; in a list shorter than ``k`` every tie lies within
    the cutoff, as for :func:`precision`.

    Raises
    ------
    TypeError
        If a table is not a DataFrame.
    MissingColumnsError
        If a table lacks a column it needs.
    InvalidInputError
        If a table or ``k`` is invalid in one of the ways listed in :ref:`input-errors`;
        if ``normalization`` is not one of the two options; if a relevance is negative
        or not finite; or if no user has a relevant item.

    References
    ----------
    * F. McSherry and M. Najork. *Computing information retrieval performance measures
      efficiently in the presence of tied scores* (Section 2.2). ECIR 2008.
      https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/ecir2008.pdf
    * Y.-M. Tamm, R. Damdinov, A. Vasilev. *Quality metrics in recommender systems: do
      we calculate metrics consistently?* (Section 4.1). RecSys 2021.
      https://doi.org/10.1145/3460231.3478848
    * D. Liang, R. G. Krishnan, M. D. Hoffman, T. Jebara. *Variational autoencoders for
      collaborative filtering* (Section 4.2). WWW 2018.
      https://doi.org/10.1145/3178876.3186150
    """
    k = check_k(k)
    check_choice("normalization", normalization, ("relevant", "truncated"))
    per_user = check_flag("per_user", per_user)
    # Asked here: for `Recommendations` a ground truth of None is one that is not needed.
    check_frame(ground_truth, "ground_truth", [USER, ITEM])
    data = Recommendations(recommendations, ground_truth)

    scores = _core.recall(data.lists, data.truth, k, normalization)
    mean = _core.mean_over_users(scores)
    if mean is None:
        raise InvalidInputError("ground_truth contains no relevant item: recall is undefined")
    if per_user:
        evaluated = ~np.isnan(scores)
        return pd.Series(scores[evaluated], index=data.users[evaluated], name="recall")
    return mean
