Methodology
===========

recsyslearn is developed with a fixed procedure, so that every number it returns can be
traced to a published definition:

1. the formula of a metric, or the procedure of a segmentation, is taken from the paper
   that introduced it (or from the paper that states it most precisely);
2. unit tests are written from the formula: values worked out by hand on small examples,
   and a comparison against a naive, loop-based transcription of the formula on random
   data;
3. only then the function is implemented in the Rust core;
4. where a paper publishes the data behind the numbers it prints, a test reproduces those
   numbers from those data (see `Validation against published results`_).

This page lists, for each function, the definition, its source, and the choices that
had to be made where the sources are silent. Each choice is one item of the "Choices"
list of its function: what the source says about the case (*Source*), what recsyslearn
does (*Choice*) and the reason (*Why*). The docstring of the function states the same
choices, and a test named after each one fixes it.

Notation: :math:`U` and :math:`I` are the users and the items, :math:`L_u` is the
recommendation list of user :math:`u` cut at :math:`k`, and :math:`pos_u(i)` the
position (1 = best) of item :math:`i` in it. Logarithms are in base 2.

Accuracy
--------

:func:`recsyslearn.accuracy.ndcg`

.. math::

    \mathrm{DCG@}k(u) = \sum_{p=1}^{\min(k, |L_u|)} \frac{g(rel_u(L_u[p]))}{\log_2(p + 1)}
    \qquad
    \mathrm{nDCG@}k(u) = \frac{\mathrm{DCG@}k(u)}{\mathrm{IDCG@}k(u)}

* Cumulated gain normalized by the ideal ranking: [Jarvelin2002]_. The ideal ranking
  is built from all the relevant items of the user (their "recall base"), not from the
  recommended ones.
* Discount :math:`1 / \log_2(p + 1)`: [Burges2005]_. [Wang2013]_ calls the logarithmic
  discount :math:`1 / \log(p + 1)` the standard one; the base of the logarithm cancels
  in the ratio, so it does not change the metric. The original formulation of [Jarvelin2002]_ divides by :math:`\log_b p`
  and does not discount the positions before :math:`b`; it is not implemented.
* Gain: linear, :math:`g(r) = r` [Jarvelin2002]_, or exponential, :math:`g(r) = 2^r - 1`
  [Burges2005]_.
* Implicit feedback: :math:`\mathrm{IDCG@}k(u) = \sum_{p=1}^{\min(k, |Rel_u|)} 1 / \log_2(p + 1)`,
  Eq. 8 of [Krichene2020]_.

Choices:

* **Users without relevant items.** *Source:* nDCG\@k is 0/0 for them, and the
  definitions above do not say how to average over them. *Choice:* they are left out of
  the mean; if no user has a relevant item, the input is refused. *Why:* an undefined
  score cannot be averaged; it is the convention of ``trec_eval``.
* **Users with relevant items but no recommendations.** *Source:* not discussed.
  *Choice:* they score 0. *Why:* their DCG is an empty sum and their ideal DCG is
  positive, so the formula gives 0; leaving them out would reward a recommender for
  serving nobody.
* **Lists shorter than** :math:`k`. *Source:* not discussed; the sum runs over the first
  :math:`k` positions. *Choice:* the missing positions add no gain, and the ideal DCG
  does not change. *Why:* a missing position holds no item; padding the list, or cutting
  the ideal ranking at :math:`|L_u|`, would let a recommender raise its score by
  returning fewer items.
* **The ideal ranking.** *Source:* [Jarvelin2002]_ (Section 2.2) build the ideal vector
  from the recall base of the search topic, not from the result of a technique. *Choice:* it holds all the relevant items of the user, also when they are more
  than the list is long. *Why:* it is the recall base of [Jarvelin2002]_; relevant items
  that are never recommended must lower the score.
* **Relevance 0 and negative relevance.** *Source:* [Jarvelin2002]_ (Section 2.1) use
  relevance scores from 0, "no value", to 3, and [Burges2005]_ (Section 6.1) give
  unlabeled documents a rating of 0, whose gain :math:`2^r - 1` is 0; neither uses a
  negative relevance. *Choice:* a pair listed with a
  relevance of 0 is not relevant; a negative relevance is refused. *Why:* both gains are
  0 at :math:`r = 0`; a negative gain has no ideal ranking.
* **Gains that are not finite.** *Source:* not discussed. *Choice:* a relevance whose
  exponential gain is not a finite number (:math:`r \geq 1024`) is refused, and so are
  gains so large that their sum is not one. *Why:* the score would be
  :math:`\infty / \infty`.

:func:`recsyslearn.accuracy.map`

.. math::

    P@p(u) = \frac{|L_u[1..p] \cap Rel_u|}{p}
    \qquad
    \mathrm{AP@}k(u) = \frac{1}{x_u} \sum_{p=1}^{\min(k, |L_u|)} P@p(u) \cdot
        \mathbb{1}[L_u[p] \in Rel_u]

and :math:`\mathrm{MAP@}k` is the mean of :math:`\mathrm{AP@}k(u)` over the users with
at least one relevant item.

* Average precision, normalized by the number of relevant items: Section 2.4 of
  [McSherry2008]_.
* Normalization at a cutoff: [Tamm2021]_ (Section 4.4) find three in libraries,
  :math:`x_u = k`, :math:`|Rel_u|` and :math:`\min(k, |Rel_u|)`, and show that the
  choice changes MAP\@20 by up to 1.7 times on the same lists. The default,
  ``normalization="truncated"``, is :math:`\min(k, |Rel_u|)`: a perfect list then scores
  1 at every cutoff, as nDCG\@k does here. ``"relevant"`` is :math:`|Rel_u|`, the
  definition of [McSherry2008]_, which [Tamm2021]_ call the original one. :math:`x_u = k`
  is not offered: it penalizes users with fewer than :math:`k` relevant items, and no
  paper defines it as the average precision. Without a cutoff the two options coincide.

Choices:

* **Graded relevance.** *Source:* [McSherry2008]_ (Section 2) define the average
  precision for binary relevance, :math:`rel(v) \in \{0, 1\}`. *Choice:* a pair whose ``rating`` is
  positive is relevant, a rating of 0 is not, and a negative or non-finite rating is
  refused. *Why:* it keeps the definition of the source; the refusals are those of nDCG.
* **The relevant items in the denominator.** *Source:* the result vector of
  [McSherry2008]_ (Section 2) holds the judged results of a query; the lists here hold only the recommended
  ones. *Choice:* :math:`|Rel_u|` counts every relevant item of the ground truth,
  recommended or not. *Why:* otherwise a list that contains all of its own relevant
  items would score 1 whatever it misses; relevant items that are never recommended
  lower the score, as in [Tamm2021]_.
* **Users without relevant items.** *Source:* AP\@k is 0/0 for them. *Choice:* they are
  left out of the mean; if no user has a relevant item, the input is refused. *Why:* an
  undefined score cannot be averaged; the rule is the same as for nDCG, so the two
  metrics are averaged over the same users.
* **Users with relevant items but no recommendations.** *Source:* not discussed.
  *Choice:* they score 0. *Why:* none of their relevant items is retrieved; the rule is
  the same as for nDCG.
* **Lists shorter than** :math:`k`. *Source:* [McSherry2008]_ (Section 2) assume that
  the list has at least :math:`k` positions. *Choice:* the missing positions add
  nothing, and the denominator does not change: with ``"truncated"`` it stays
  :math:`\min(k, |Rel_u|)`, not :math:`\min(|L_u|, |Rel_u|)`. *Why:* the denominator
  measures what the user could have received at :math:`k`, not what the recommender
  returned; a shorter list must not raise the score.

:func:`recsyslearn.accuracy.precision`

.. math::

    P@k(u) = \frac{|L_u[1..\min(k, |L_u|)] \cap Rel_u|}{k}

and :math:`P@k` is the mean of :math:`P@k(u)` over the users with at least one relevant
item.

* Precision at a cutoff: Section 2.1 of [McSherry2008]_ and Section 4.1 of [Tamm2021]_,
  who find that it is the only metric that papers and libraries all understand in the
  same way (abstract and Section 6), and that every library they tested returns the
  same value for it (Section 4 and Table 1).

Choices:

* **Lists shorter than** :math:`k`. *Source:* [McSherry2008]_ (Section 2) assume that
  the list has at least :math:`k` positions. *Choice:* the denominator stays :math:`k`,
  and the missing positions are not relevant. *Why:* it is the printed formula,
  :math:`\frac{1}{k} \sum_{i=1}^{k} rel(v_i)`, with the missing positions holding no
  relevant item; dividing by :math:`\min(k, |L_u|)` would reward a recommender for
  returning fewer items, and no published source defines it, so it is not offered.
* **No cutoff.** *Source:* [McSherry2008]_ (Section 2.1) and [Tamm2021]_ (Section 4.1)
  define precision only at a cutoff :math:`k`. *Choice:* with ``k=None`` the denominator
  is :math:`|L_u|`. *Why:* without a cutoff the list is the retrieved set, and this is
  its precision; ``k=None`` evaluates the whole list, as for nDCG and MAP.
* **Users without relevant items.** *Source:* [Tamm2021]_ (Section 4) average "across
  all the users" without saying which; their value is reproduced only over the users of
  the test set, i.e. those with a relevant item (see `Validation against published
  results`_). For these users the precision is defined, and is 0. *Choice:* they are
  left out of the mean; if no user has a relevant item, the input is refused. *Why:*
  every accuracy metric is then averaged over the same users, and the published value
  is reproduced.
* **Users with relevant items but no recommendations.** *Source:* not discussed.
  *Choice:* they score 0, also without a cutoff, where the formula is 0/0. *Why:* an
  empty list holds no relevant item; the rule is the same as for nDCG and MAP.
* **Graded relevance.** *Source:* [McSherry2008]_ (Section 2) define precision for
  binary relevance, :math:`rel(v) \in \{0, 1\}`. *Choice:* a pair whose ``rating`` is
  positive is relevant, a rating of 0 is not, and a negative or non-finite rating is
  refused. *Why:* it keeps the definition of the source; the rule is the same as for
  MAP.
* **Tied scores in a list shorter than** :math:`k`. *Source:* the tie-aware formula of
  [McSherry2008]_ (Section 2.1) assumes that :math:`k` falls inside the list. *Choice:*
  every tie lies within the cutoff and contributes all its relevant items. *Why:* it is
  the formula with the missing positions treated as in the first choice; it is checked
  against the mean over every order of the ties.

:func:`recsyslearn.accuracy.recall`

.. math::

    R@k(u) = \frac{|L_u[1..\min(k, |L_u|)] \cap Rel_u|}{x_u}

and :math:`R@k` is the mean of :math:`R@k(u)` over the users with at least one relevant
item.

* Recall at a cutoff, normalized by the number of relevant items: Section 2.2 of
  [McSherry2008]_ and Section 4.1 of [Tamm2021]_, on which every library they tested
  agrees.
* Normalization: ``normalization="relevant"`` is :math:`x_u = |Rel_u|`.
  ``"truncated"`` is :math:`x_u = \min(k, |Rel_u|)`, the definition of [Liang2018]_
  (Section 4.2), "to have a maximum of 1"; [Tamm2021]_ (Section 5) note that it appears
  in none of the other papers and libraries they examined. On the data of [Tamm2021]_
  the choice changes Recall\@20 from 0.096 to 0.112, because 570 of the 2,733 users
  have more than 20 relevant items (computed by us from the published files). Without a
  cutoff the two options coincide.

Choices:

* **The default normalization.** *Source:* every library examined by [Tamm2021]_
  (Section 4.1) divides by :math:`|Rel_u|`, and so does [McSherry2008]_ (Section 2.2);
  only [Liang2018]_ (Section 4.2) divides by :math:`\min(k, |Rel_u|)`. *Choice:* the
  default is ``"relevant"``. *Why:* recall, unlike MAP, has a definition that the
  libraries share, and the default follows it. The default of MAP is ``"truncated"``,
  because MAP has none (see above); both docstrings state the difference.
* **The relevant items in the denominator.** *Source:* the result vector of
  [McSherry2008]_ (Section 2) holds the judged results of a query; the lists here hold
  only the recommended ones. *Choice:* :math:`|Rel_u|` counts every relevant item of
  the ground truth, recommended or not. *Why:* otherwise a list that contains all of
  its own relevant items would score 1 whatever it misses; the rule is the same as for
  MAP, and it reproduces the value of [Tamm2021]_.
* **Users without relevant items.** *Source:* R\@k is 0/0 for them. *Choice:* they are
  left out of the mean; if no user has a relevant item, the input is refused. *Why:* an
  undefined score cannot be averaged; the rule is the same as for nDCG, MAP and
  precision.
* **Users with relevant items but no recommendations.** *Source:* not discussed.
  *Choice:* they score 0. *Why:* none of their relevant items is retrieved; the rule is
  the same as for the other accuracy metrics.
* **Lists shorter than** :math:`k`. *Source:* [McSherry2008]_ (Section 2) assume that
  the list has at least :math:`k` positions. *Choice:* the missing positions add
  nothing, and the denominator does not change: with ``"truncated"`` it stays
  :math:`\min(k, |Rel_u|)`, not :math:`\min(|L_u|, |Rel_u|)`. *Why:* the denominator
  measures what the user could have received at :math:`k`; a shorter list must not
  raise the score.
* **Graded relevance.** *Source:* [McSherry2008]_ (Section 2) define recall for binary
  relevance. *Choice:* a pair whose ``rating`` is positive is relevant, a rating of 0 is
  not, and a negative or non-finite rating is refused. *Why:* the rule is the same as
  for MAP and precision.
* **Tied scores in a list shorter than** :math:`k`. *Source:* the tie-aware formula of
  [McSherry2008]_ (Section 2.2) assumes that :math:`k` falls inside the list. *Choice:*
  every tie lies within the cutoff, as for precision. *Why:* the normalization does not
  depend on the order of the ties; only the number of hits does, and it is checked
  against the mean over every order of the ties.

Order of the lists and tied scores
----------------------------------

The list of a user is ordered by ascending ``rank`` or by descending ``score``. A rank
is a position: two recommendations of a user with the same ``rank`` are refused. Scores
can be equal, and the relative order of the tied items is then unknown. ``trec_eval``
sorts by score and breaks ties by document identifier; that makes the result depend on
how the items happen to be named, so recsyslearn does not choose an order at all.

Following [McSherry2008]_, a quantity that adds up a term per position has, on a list
with ties, the value of its mean over all the orders of the tied items, each equally
likely, obtained analytically. With the
list split into groups :math:`V_1, V_2, \dots` of tied items, :math:`V_i` spanning the
positions :math:`t_i + 1, \dots, t_{i+1}`, Section 2.6 of the paper gives, for a gain
:math:`G` and a discount :math:`D`,

.. math::

    \mathrm{DCG@}k = \sum_i \left[ \frac{1}{|V_i|} \sum_{v \in V_i} G(v) \right]
    \left[ \sum_{j = t_i + 1}^{\min(t_{i+1}, k)} D(j) \right]

i.e. every item of a tie receives the mean discount of the positions the tie spans,
counting as zero those after the cutoff. Without ties it is the usual sum.

* :func:`recsyslearn.accuracy.ndcg`: the formula above; the ideal DCG is unchanged
  ("the normalization step is independent of ties", [McSherry2008]_). For one relevant
  item it reduces to Eq. 2 of [Guo2026]_.
* :func:`recsyslearn.accuracy.map`: the average precision is not a sum of independent
  terms per position, since the precision at a position depends on the items before it,
  so the formula above does not apply. Section 2.4 of [McSherry2008]_ gives the mean of
  AP\@k over the orders: with :math:`n_i` items in :math:`V_i`, :math:`r_i` of them
  relevant and :math:`R_i` relevant items before it,

  .. math::

      \mathrm{AP@}k = \frac{1}{x_u} \sum_{j=1}^{k} \frac{r_i}{n_i} \cdot
          \frac{R_i + (j - t_i - 1) \frac{r_i - 1}{n_i - 1} + 1}{j}

  where :math:`V_i` is the group that holds position :math:`j`. For a group of one item
  :math:`\frac{r_i - 1}{n_i - 1}` is 0/0, but it multiplies :math:`j - t_i - 1 = 0`, and
  it is taken as 0. The result is checked against the mean over every order of the ties,
  enumerated.
* :func:`recsyslearn.accuracy.precision` and :func:`recsyslearn.accuracy.recall`: the
  number of relevant items within the cutoff is a sum over positions with a weight of 1
  at every position up to :math:`k`, so the formula above applies: the tie that the
  cutoff falls in, :math:`V_c`, with :math:`n_c` items of which :math:`r_c` are
  relevant, contributes :math:`(k - t_c) \, r_c / n_c`. This is the tie-aware precision
  and recall of Sections 2.1 and 2.2 of [McSherry2008]_; the denominators do not depend
  on the order. When the list is shorter than :math:`k`, every tie lies within the
  cutoff. The result is checked against the mean over every order of the ties,
  enumerated.
* Fairness: the exposure of an item becomes its *expected* exposure over the orders,
  which is how [Diaz2020]_ (Eq. 4) define the exposure of an item under a distribution
  over rankings; here the distribution is uniform over the orders of the ties and the
  exposure of a position is :math:`\phi`. The benefit is that expected exposure, times
  the relevance for effectiveness.
* :func:`recsyslearn.beyond_accuracy.novelty`: no source treats ties for novelty. It is
  a sum over positions like the DCG, with the self-information as gain and
  :math:`1 / |L_u|` as the weight of every position within the cutoff, so the formula
  above applies as it is: an item tied across the cutoff counts for the probability
  that it is within it.
* :func:`recsyslearn.beyond_accuracy.coverage`: no source treats ties, and the number of
  distinct items is not a sum over positions, so the formula does not apply. Lists in
  which items with the same score straddle the cutoff are refused; ties that the cutoff
  does not split do not change the set of recommended items.

Choices:

* **Probability of an order.** *Source:* [McSherry2008]_ (Section 2) average over all
  the consistent orders of the tied items. *Choice:* every order of a tie is equally likely, independently for
  each user. *Why:* the input carries no information that favors one order.
* **Groups in the fairness metrics.** *Source:* [Diaz2020]_ (Eq. 4) define the expected
  exposure of an item. *Choice:* the probability of a group is the ratio of the expected
  benefits, not the expectation of the ratio. *Why:* it is the distribution of the
  expected exposure; the two coincide for the exposure, whose total does not depend on
  the order.
* **Entropy, divergence and mutual information.** *Source:* no source treats ties for
  them. *Choice:* they are computed on that distribution of expected benefits, and are
  not the mean of the metric over the orders (two tied items of two groups with a cutoff
  of 1 give an entropy of 1 bit, every single order gives 0). *Why:* they then measure
  the expected exposure in the sense of [Diaz2020]_.
* **Both** ``rank`` **and** ``score``. *Source:* not applicable. *Choice:* ``rank`` is
  used, and the ``score`` is then neither read nor checked. *Why:* a rank is an explicit
  position and leaves nothing to decide; a column that is not read is not checked, like
  any other.
* **Missing and infinite scores.** *Source:* not applicable. *Choice:* a missing score
  is refused; an infinite one is ordered like any other. *Why:* a missing score has no
  place in the order; an infinite one has.

Beyond accuracy
---------------

:func:`recsyslearn.beyond_accuracy.coverage`

.. math::

    \mathrm{coverage@}k = \frac{\left| \bigcup_{u \in U} L_u \right|}{|I|}

Catalog coverage of [Ge2010]_: :math:`I` is the set of all the available items.

Choices:

* **The catalog.** *Source:* not discussed: the definition needs the set :math:`I` of
  the available items. *Choice:* the catalog is passed explicitly. *Why:* the items that could be
  recommended cannot be deduced from the recommendations.
* **Repeated identifiers in the catalog.** *Source:* :math:`I` is a set. *Choice:* an
  identifier repeated in the catalog counts once. *Why:* it is one item.
* **Recommended items outside the catalog.** *Source:* not discussed. *Choice:* they are
  refused. *Why:* the result could otherwise exceed 1, and such an item is a sign of a
  catalog that does not match the recommendations.

:func:`recsyslearn.beyond_accuracy.novelty`

.. math::

    \mathrm{novelty@}k = \frac{1}{|U_L|} \sum_{u \in U_L} \frac{1}{|L_u|} \sum_{i \in L_u} \log_2 \frac{|U|}{|U_i|}

The mean self-information of the recommended items [Zhou2010]_, where :math:`U_i` are
the users who interacted with item :math:`i`; the same formula is Eq. 12 of
[Schedl2018]_, with popularity defined as the fraction of users who rated the item, and
it is the "inverse user frequency" of [Vargas2011]_.

Choices:

* **Items nobody interacted with.** *Source:* their self-information diverges, and no
  source says how to treat it. *Choice:* it is set to :math:`\log_2 |U|`, the value of
  an item with one user. *Why:* it is the largest finite value the formula can take, so
  such an item counts as the most novel; RankSys and Elliot similarly fall back to the
  largest observed novelty.
* **The users** :math:`U`. *Source:* not discussed. *Choice:* :math:`U` are the users of
  the ``interactions`` passed; a recommended user who is not among them does not change
  :math:`|U|`. *Why:* the popularity is measured on those interactions, typically the
  training set, and must not depend on who is evaluated.
* **Repeated interactions.** *Source:* :math:`U_i` is a set of users. *Choice:* a user
  who interacted with an item several times counts once, and a ``rating`` is ignored.
  *Why:* it is the definition, the fraction of users who know the item.
* **Users in the mean.** *Source:* not discussed. *Choice:* the mean is over the users
  who received recommendations. *Why:* novelty describes the recommended items, and a
  user without a list has none.
* **Lists shorter than** :math:`k`. *Source:* Eq. 12 of [Schedl2018]_ divides by the
  number of recommendations requested. *Choice:* a list is averaged over its own length
  :math:`|L_u|`. *Why:* it is the mean self-information of the items actually
  recommended; the two coincide when every list is complete.

Fairness
--------

The metrics implement the framework of [Amigo2023]_, which is the reference used by
[Moscati2023]_. A recommended pair carries a benefit :math:`\theta(u, i)`:

* exposure, :math:`\phi(u, i) = 1 / \log_2(1 + pos_u(i))`, the rank discount used by
  [Singh2018]_ and by the reference implementation of [Amigo2023]_ (the text of that
  paper prints :math:`1 / (\log(pos) + 1)`; its tables, reproduced below, follow from
  the expression of the implementation), or the flat :math:`\phi(u, i) = 1` within the
  cutoff;
* effectiveness, :math:`\phi(u, i) \cdot \psi(u, i)`, where the utility :math:`\psi` is
  the relevance of the pair in the ground truth.

:func:`recsyslearn.fairness.group_distribution`

.. math::

    P(u, i) = \frac{\theta(u, i)}{\sum_{u', i'} \theta(u', i')}
    \qquad
    P(g) = \sum_{(u, i) \in g} P(u, i)

The benefit is normalized over all the recommended pairs, and the probability of a
group of users (or of items) is the sum over the pairs of its members [Amigo2023]_.
The three metrics below describe this distribution.

:func:`recsyslearn.fairness.kl_divergence` — inequity, Eq. 1 of [Amigo2023]_:

.. math::

    D_{KL}(P \,\|\, Q) = \sum_{g} P(g) \log_2 \frac{P(g)}{Q(g)}

It is the divergence of the observed distribution :math:`P` from the target :math:`Q`,
as in [Amigo2023]_ and [Moscati2023]_; [Steck2018]_ uses the opposite direction.

:func:`recsyslearn.fairness.mutual_information` — dependence, Eq. 2 of [Amigo2023]_:

.. math::

    I(X; Y) = \sum_{x, y} P(x, y) \log_2 \frac{P(x, y)}{P(x) P(y)}

between a partition of the users and a partition of the items; either can be the
partition into individuals.

:func:`recsyslearn.fairness.entropy`

.. math::

    H = -\sum_{g} P(g) \log_2 P(g)

[Amigo2023]_ gives no formula for an entropy-based metric; this is the entropy of
[Shannon1948]_ applied to the same distribution :math:`P`, as described in the appendix
of [Moscati2023]_. The normalized variant divides by :math:`\log_2 n` as in [Patro2020]_.

Choices:

* :math:`0 \log 0`. *Source:* the formulas leave it undefined. *Choice:* it is 0. *Why:*
  it is the limit of :math:`p \log p` as :math:`p \to 0`, the usual convention of
  information theory.
* **Base of the logarithm.** *Source:* [Amigo2023]_ leave it unspecified. *Choice:* 2.
  *Why:* it is the base of their reference implementation, whose tables are reproduced
  below, and the results are in bits.
* **A target that excludes a group with benefit.** *Source:* :math:`D_{KL}` is infinite
  when :math:`Q(g) = 0 < P(g)`. *Choice:* the divergence is infinite, and no smoothing
  is applied. *Why:* any smoothing constant would be arbitrary and would change every
  result; an infinite divergence says what happened.
* **No target.** *Source:* the divergence needs a target, and the sources fix no
  default. *Choice:* without a target the divergence is measured from parity,
  :math:`Q(g) = 1/n`, with :math:`n` the groups of ``groups``. *Why:* parity is the
  target that needs no other data; with it the divergence equals :math:`\log_2 n - H`.
* **Groups of the target that are not in** ``groups``. *Source:* not applicable.
  *Choice:* they are accepted and receive no benefit, :math:`P(g) = 0`; their
  probability counts in the sum of the target. *Why:* a target computed on a larger
  population (for example the whole catalog) can be passed as it is, and a group without
  benefit adds nothing to the divergence.
* **A target that does not sum to 1.** *Source:* :math:`Q` is a distribution. *Choice:*
  it must sum to 1 within :math:`10^{-6}`. *Why:* the tolerance admits shares rounded to
  six decimals.
* **The number of groups of the normalized entropy.** *Source:* [Patro2020]_ (Section
  8.0.1, Eq. 4) take the logarithm in base :math:`n`, which divides the entropy by
  :math:`\log n`, with :math:`n` the producers, all of them in the sum. *Choice:* :math:`n` counts every group of ``groups``, also those
  that receive no benefit; at least two are required. *Why:* the groups are the
  population whose fairness is measured, as the producers of [Patro2020]_, and a group
  that receives nothing is the least fair outcome, not one to drop; :math:`\log_2 1 = 0`
  cannot divide.

Segmentation
------------

:func:`recsyslearn.segmentation.by_cumulative_interactions`

Items are sorted by decreasing number of interactions and cut where the cumulative
share of interactions reaches the given proportions. Short head = 80% of the ratings:
[Abdollahpouri2019a]_. Head / mid / tail = 20% / 60% / 20% of the ratings:
[Abdollahpouri2021]_. Cutting the popularity curve on cumulative volume goes back to
[Celma2008]_.

Choices:

* **The item that crosses a threshold.** *Source:* the papers give the shares, but do
  not say to which group the item on the boundary belongs. *Choice:* it belongs to the
  more popular group: the head is the smallest set of items that *reaches* its share.
  *Why:* it is consistent with the examples of [Abdollahpouri2021]_ and with the
  :math:`N_{50}` of [Celma2008]_.

:func:`recsyslearn.segmentation.by_interaction_count`

Items or users are sorted by decreasing number of interactions and cut at the given
shares of the population: the 5% most active users of [Li2021]_, the 20% most popular
items of [Abdollahpouri2019b]_.

Choices:

* **Rounding.** *Source:* the papers give shares of the population, but do not say how
  they are rounded to a number of entities. *Choice:* the *cumulative* boundaries are
  rounded up, so that the first :math:`g` groups together hold the top
  :math:`\lceil (p_1 + \dots + p_g) \cdot n \rceil` entities. The size of a single group
  is the difference of two boundaries, not :math:`\lceil p_g \cdot n \rceil`: with
  proportions (0.3, 0.3, 0.4) and 5 items the boundaries are 2 and 3 and the sizes 2, 1
  and 2; with few entities a group after the first can be empty. *Why:* the first group
  is never empty, and the groups always add up to the :math:`n` entities, which rounding
  each size would not guarantee.

Choices common to both segmentations by number of interactions:

* **Ties.** *Source:* no source specifies the order of entities with the same number of
  interactions. *Choice:* they are ordered by ascending identifier. *Why:* the result is
  then independent of the order of the rows.
* **Repeated interactions.** *Source:* the papers do not say how a repeated
  ``(user, item)`` pair counts. *Choice:* every row is an interaction, so a repeated
  pair counts each time; a ``rating`` is ignored. *Why:* with implicit feedback (plays,
  clicks) a repetition is more activity; to count a pair once, drop the duplicates
  before passing the table.
* **Proportions in floating point.** *Source:* not applicable. *Choice:* every
  proportion is read as the decimal number it is written as (``0.1`` is one tenth), and
  the thresholds are computed on integers, exactly, whatever the number of interactions.
  Two tolerances remain: the proportions must sum to 1 within :math:`10^{-9}`; and a
  proportion with more than 19 decimal places is handled in floating point, where a
  threshold within rounding error of an integer (a few units in the last place for every
  proportion summed) is taken to be that integer. *Why:* in floating point ``0.1 + 0.2``
  is 0.30000000000000004: taken literally, 30% of 10 items would be 3.0000000000000004
  and round up to 4.

:func:`recsyslearn.segmentation.popularity`

The share of interactions, :math:`n_i / N` [Vargas2011]_, or the fraction of users,
:math:`|U_i| / |U|` [Zhou2010]_ [Abdollahpouri2019b]_.

Choices:

* **Repeated interactions.** *Source:* the papers do not say how a repeated
  ``(user, item)`` pair counts. *Choice:* for the share of interactions every row
  counts, as in the segmentations; for the fraction of users a user counts once, since
  :math:`U_i` is a set. *Why:* the share of interactions then matches the segmentations
  built on it.

:func:`recsyslearn.segmentation.by_feature`

Groups are the values of a categorical attribute, e.g. gender or age bracket
[Ekstrand2018]_, or item category [Deldjoo2021]_. Missing values form their own group,
as in [Ekstrand2018]_.

Choices:

* **The label of the missing values.** *Source:* [Ekstrand2018]_ (Figures 3 and 6)
  keep the users without a gender as a group of their own, labeled "NA" or "Unknown". *Choice:* it is ``"unknown"`` unless another is
  given, and a label that is already a value of the attribute is refused while some
  values are missing. *Why:* two groups must not be merged under one label by accident.

Validation against published results
------------------------------------

Besides the unit tests, the integration tests in ``tests/integration`` start from the
data published with a paper and check that recsyslearn returns the numbers printed in
it. They download the data on first use and are run with ``pytest -m integration``.

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - Functions
     - Published result
     - Outcome
   * - :func:`~recsyslearn.fairness.kl_divergence`,
       :func:`~recsyslearn.fairness.mutual_information`,
       :func:`~recsyslearn.fairness.group_distribution`
     - Tables 5 and 6 of [Amigo2023]_: 15 fairness measures of 8 recommenders on
       CiteULike and Netflix, from the recommendation lists, test ratings and groups
       published by the authors. The tables also print an Oracle, left out because the
       authors' script builds it in the iteration order of a Perl hash, which cannot be
       reproduced.
     - All the 240 printed values are reproduced, as are the 360 values of the output of
       the authors' implementation stored in their repository. The published ranks
       passed as scores give identical results.
   * - :func:`~recsyslearn.fairness.group_distribution`
     - The toy example of [Deldjoo2019]_ (Tables 1 and 2).
     - The 9 printed values of the generalized cross entropy follow from the group
       distributions computed by recsyslearn.
   * - :func:`~recsyslearn.beyond_accuracy.coverage`
     - Item coverage of the most-popular baseline on MovieLens 1M and Epinions, Tables 9
       and 11 of [Anelli2022]_, from the 5 published folds.
     - The 4 printed values are reproduced, assuming ascending identifiers among equally
       popular items. One (MovieLens 1M at 20) depends on that order: 92.2 with the
       opposite one. With the popularity passed as ``score`` and no order assumed, the
       input is refused at 10 and at 20, because ties straddle the cutoff; lists already
       cut to 20 with the assumed order give the same values at 20 as their ranks.
   * - :func:`~recsyslearn.accuracy.ndcg` with tied scores
     - The toy example of Section 3.2 of [Guo2026]_: one relevant item among 31 tied
       candidates, expected nDCG\@10 = 0.1466.
     - The printed value is reproduced, and so is the closed form of the paper's Eq. 2
       for other sizes of the tie. The values of the paper's Table 3 (Amazon Beauty) are
       not: its repository holds only the aggregated results, and the release that
       should carry the candidates and their scores has no file attached (checked on
       2026-11-20).
   * - :func:`~recsyslearn.accuracy.ndcg`
     - nDCG\@1, 5 and 10 of the most-popular baseline on MovieLens 1M and Pinterest,
       Tables 7 and 8 of [FerrariDacrema2021]_, from the data published with [He2017]_.
     - The 6 printed values lie between the results of the two extreme orders of equally
       popular candidates, which differ by less than 0.001. The fourth decimal depends
       on that order, which the papers do not document. With the popularity passed as
       ``score``, the expected nDCG over the orders lies between the same two extremes.

   * - :func:`~recsyslearn.accuracy.map`
     - MAP\@20 of EASE on MovieLens-20m, Table 1 of [Tamm2021]_, from the top 20 with
       scores and the test set published by the authors.
     - The printed values of the two normalizations offered are reproduced, 0.032 with
       ``"relevant"`` and 0.039 with ``"truncated"``, and so are the unrounded values the
       authors stored for the libraries (0.031690 and 0.039272). The lists hold one tie,
       between two items that are not relevant, so the score and the order of the rows
       give the same value.

   * - :func:`~recsyslearn.accuracy.precision`,
       :func:`~recsyslearn.accuracy.recall`
     - Precision\@20 and Recall\@20 of EASE on MovieLens-20m, Table 1 of [Tamm2021]_,
       from the same files.
     - The printed values, 0.058 and 0.096 (``"relevant"``), are reproduced, and so are
       the unrounded values stored for the libraries, which all agree (0.057519 and
       0.096321). The tie, within the cutoff, does not change them.
   * - :func:`~recsyslearn.accuracy.precision`,
       :func:`~recsyslearn.accuracy.recall`
     - Precision and recall of the most-popular baseline on MovieLens 1M and Epinions
       at 10 and 20, Tables 4 and 6 of [Anelli2022]_, from the 5 published folds.
     - The 8 printed values are reproduced, with the order of equally popular items
       assumed for the coverage above; the opposite order gives the same values. In the
       block at 10 of Table 6 (Epinions) the columns "Pre" and "Rec" appear swapped: the
       computed precision is 0.029 and the recall 0.036, printed the other way round.
       The table supports the swap: for every algorithm but Random, the printed
       precisions say that the hits grow from 10 to 20 by 0.9 to 1.4 times, the printed
       recalls that they double; with the two columns at 10 swapped, both say 1.4 to
       1.7 times. Random is left out because its values (0.001 and 0.002) are at the
       limit of the rounding and support neither reading.

No published result could be reproduced for the following functions.

* :func:`~recsyslearn.beyond_accuracy.novelty`: [Zhou2010]_ prints values of exactly this
  metric, but the subsets of the data and the random split it used are not public; the
  other sources found either use a different definition (weighted by relevance and
  rank, or normalized differently) or print no value.
* :func:`~recsyslearn.segmentation.by_cumulative_interactions`: the thresholds printed in
  [Abdollahpouri2019a]_ and [Abdollahpouri2021]_ for MovieLens 1M do not follow from the
  public dataset under any boundary convention (the items with more than 506 ratings
  account for 59% of the ratings, not 80%; the 111 most rated items for 19.8%, not more
  than 20%).
* :func:`~recsyslearn.segmentation.by_interaction_count`: the papers found either print
  no group sizes, or do not publish the training set the groups are computed on, or rank
  users by the sum of their ratings rather than by their number of interactions.
* :func:`~recsyslearn.segmentation.popularity`: it is a count divided by a total, the
  quantity the two segmentations above are built on; no paper found publishes a table
  of it with the data to recompute it. Its two definitions are checked against exact
  fractions.
* :func:`~recsyslearn.segmentation.by_feature`: it computes nothing, it relabels a
  column, so there is no number a paper could print.
* Novelty and the fairness metrics *with tied scores*: no paper found prints a value
  for them. Novelty is checked against its mean over every order of the ties,
  enumerated, on small random data; the group distributions against the expected
  benefits obtained from the same enumeration.
* :func:`~recsyslearn.accuracy.map` on other data: [Anelli2022]_ (Tables 4 and 6) print
  the MAP of the most-popular baseline on MovieLens 1M and Epinions, but their values
  (0.159 and 0.141 at 10 and 20 on MovieLens 1M) follow from the published folds only as
  the mean of P\@1 to P\@k *without* the relevance indicator, the implementation of Elliot
  that [Tamm2021]_ (Section 4.4) show differs from the average precision; the definition
  above gives 0.039 (``"relevant"``) and 0.081 (``"truncated"``) on MovieLens 1M at 10.
  [FerrariDacrema2021]_ print no MAP for the baselines whose data are public.
* :func:`~recsyslearn.accuracy.recall` with ``normalization="truncated"``: [Liang2018]_
  print Recall\@20 and Recall\@50 of Mult-VAE, but neither the trained model nor its
  rankings are published, and no other source found publishes both data and a value of
  this variant. It is checked against hand-worked values and the reference
  implementation.
* :func:`~recsyslearn.fairness.entropy`: no paper with public data prints it. It is
  covered indirectly: with a uniform target, the divergence reproduced above equals
  :math:`\log_2 n - H`.

References
----------

.. [Anelli2022] V. W. Anelli, A. Bellogín, T. Di Noia, D. Jannach, C. Pomo. *Top-N
   recommendation algorithms: a quest for the state-of-the-art*. UMAP 2022.
   https://arxiv.org/abs/2203.01155
.. [Deldjoo2019] Y. Deldjoo, V. W. Anelli, H. Zamani, A. Bellogín, T. Di Noia.
   *Recommender systems fairness evaluation via generalized cross entropy*. RMSE
   workshop @ RecSys 2019. https://arxiv.org/abs/1908.06708
.. [Diaz2020] F. Diaz, B. Mitra, M. D. Ekstrand, A. J. Biega, B. Carterette. *Evaluating
   stochastic rankings with expected exposure*. CIKM 2020.
   https://arxiv.org/abs/2004.13157
.. [FerrariDacrema2021] M. Ferrari Dacrema, S. Boglio, P. Cremonesi, D. Jannach. *A
   troubling analysis of reproducibility and progress in recommender systems research*.
   ACM Transactions on Information Systems 39(2), 2021. https://arxiv.org/abs/1911.07698
.. [Guo2026] C. Guo, H. Chen, Y. Zhu, Y. Li. *Tie handling is part of the evaluation
   protocol: an order-invariance audit for tie-heavy recommender scores*. FRAME workshop
   @ RecSys 2026. https://arxiv.org/abs/2609.26977
.. [He2017] X. He, L. Liao, H. Zhang, L. Nie, X. Hu, T.-S. Chua. *Neural collaborative
   filtering*. WWW 2017. https://arxiv.org/abs/1708.05031

.. [Abdollahpouri2019a] H. Abdollahpouri, R. Burke, B. Mobasher. *Managing popularity
   bias in recommender systems with personalized re-ranking*. FLAIRS 2019.
   https://arxiv.org/abs/1901.07555
.. [Abdollahpouri2019b] H. Abdollahpouri, M. Mansoury, R. Burke, B. Mobasher. *The
   unfairness of popularity bias in recommendation*. RMSE workshop @ RecSys 2019.
   https://arxiv.org/abs/1907.13286
.. [Abdollahpouri2021] H. Abdollahpouri, M. Mansoury, R. Burke, B. Mobasher, E.
   Malthouse. *User-centered evaluation of popularity bias in recommender systems*.
   UMAP 2021. https://arxiv.org/abs/2103.06364
.. [Amigo2023] E. Amigó, Y. Deldjoo, S. Mizzaro, A. Bellogín. *A unifying and general
   account of fairness measurement in recommender systems*. Information Processing &
   Management 60(1), 2023. https://doi.org/10.1016/j.ipm.2022.103115
.. [Burges2005] C. Burges, T. Shaked, E. Renshaw, A. Lazier, M. Deeds, N. Hamilton, G.
   Hullender. *Learning to rank using gradient descent*. ICML 2005.
   https://doi.org/10.1145/1102351.1102363
.. [Celma2008] Ò. Celma, P. Cano. *From hits to niches? Or how popular artists can bias
   music recommendation and discovery*. Netflix Prize workshop @ KDD 2008.
   https://mtg.upf.edu/files/publications/Celma-ACM-Netflix-KDD2008.pdf
.. [Deldjoo2021] Y. Deldjoo, V. W. Anelli, H. Zamani, A. Bellogín, T. Di Noia. *A
   flexible framework for evaluating user and item fairness in recommender systems*.
   User Modeling and User-Adapted Interaction 31, 2021.
   https://doi.org/10.1007/s11257-020-09285-1
.. [Ekstrand2018] M. D. Ekstrand, M. Tian, I. Madrazo Azpiazu, J. D. Ekstrand, O. Anuyah,
   D. McNeill, M. S. Pera. *All the cool kids, how do they fit in?: popularity and
   demographic biases in recommender evaluation and effectiveness*. FAT* 2018. https://proceedings.mlr.press/v81/ekstrand18b.html
.. [Ge2010] M. Ge, C. Delgado-Battenfeld, D. Jannach. *Beyond accuracy: evaluating
   recommender systems by coverage and serendipity*. RecSys 2010.
   https://doi.org/10.1145/1864708.1864761
.. [Jarvelin2002] K. Järvelin, J. Kekäläinen. *Cumulated gain-based evaluation of IR
   techniques*. ACM Transactions on Information Systems 20(4), 2002.
   https://doi.org/10.1145/582415.582418
.. [Krichene2020] W. Krichene, S. Rendle. *On sampled metrics for item recommendation*.
   KDD 2020. https://doi.org/10.1145/3394486.3403226
.. [Li2021] Y. Li, H. Chen, Z. Fu, Y. Ge, Y. Zhang. *User-oriented fairness in
   recommendation*. WWW 2021. https://arxiv.org/abs/2104.10671
.. [Liang2018] D. Liang, R. G. Krishnan, M. D. Hoffman, T. Jebara. *Variational
   autoencoders for collaborative filtering*. WWW 2018.
   https://doi.org/10.1145/3178876.3186150
.. [McSherry2008] F. McSherry, M. Najork. *Computing information retrieval performance
   measures efficiently in the presence of tied scores*. ECIR 2008.
   https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/ecir2008.pdf
.. [Moscati2023] M. Moscati, Y. Deldjoo, G. D. Carparelli, M. Schedl. *Multiobjective
   hyperparameter optimization of recommender systems*. PERSPECTIVES workshop @ RecSys
   2023. https://ceur-ws.org/Vol-3476/paper3.pdf
.. [Patro2020] G. K. Patro, A. Biswas, N. Ganguly, K. P. Gummadi, A. Chakraborty.
   *FairRec: two-sided fairness for personalized recommendations in two-sided
   platforms*. WWW 2020. https://arxiv.org/abs/2002.10764
.. [Schedl2018] M. Schedl, H. Zamani, C.-W. Chen, Y. Deldjoo, M. Elahi. *Current
   challenges and visions in music recommender systems research*. International Journal
   of Multimedia Information Retrieval 7, 2018.
   https://doi.org/10.1007/s13735-018-0154-2
.. [Shannon1948] C. E. Shannon. *A mathematical theory of communication*. Bell System
   Technical Journal 27, 1948.
.. [Singh2018] A. Singh, T. Joachims. *Fairness of exposure in rankings*. KDD 2018.
   https://arxiv.org/abs/1802.07281
.. [Steck2018] H. Steck. *Calibrated recommendations*. RecSys 2018.
.. [Tamm2021] Y.-M. Tamm, R. Damdinov, A. Vasilev. *Quality metrics in recommender
   systems: do we calculate metrics consistently?* RecSys 2021.
   https://doi.org/10.1145/3460231.3478848
.. [Vargas2011] S. Vargas, P. Castells. *Rank and relevance in novelty and diversity
   metrics for recommender systems*. RecSys 2011.
   https://doi.org/10.1145/2043932.2043955
.. [Wang2013] Y. Wang, L. Wang, Y. Li, D. He, T.-Y. Liu, W. Chen. *A theoretical
   analysis of NDCG type ranking measures*. COLT 2013. https://arxiv.org/abs/1304.6480
.. [Zhou2010] T. Zhou, Z. Kuscsik, J.-G. Liu, M. Medo, J. R. Wakeling, Y.-C. Zhang.
   *Solving the apparent diversity-accuracy dilemma of recommender systems*. PNAS
   107(10), 2010. https://doi.org/10.1073/pnas.1000488107
